"""Phones as helpers (experimental): pairing, status and the phone link process.

A paired phone becomes one worker in its own pool (``Phone · <name>``). Evaluation runs queued
on that pool are executed by the phone link process on this computer, which hands each case to
the phone (see ``phone_eval``) and scores the answer here.

Off unless ``MODELANVIL_EXPERIMENTAL_PHONE_HELPER=1``.
"""
from __future__ import annotations

import contextlib
import datetime
import hashlib
import json
import logging
import secrets
import threading
import time
from pathlib import Path

from django.conf import settings
from django.db import transaction
from django.utils import timezone

from modelanvil.compute import home_protocol
from modelanvil.compute.models import PhoneHelper, PhonePairing
from modelanvil.jobs.models import Worker, WorkerPool

log = logging.getLogger(__name__)
POOL_PREFIX = 'Phone · '
DEFAULT_PORT = 47872
CODE_GROUPS = 3  # XXXX-XXXX-XXXX: 60 random bits
CODE_SECONDS = 600
# A phone that has not checked in for this long is shown offline and its worker is set offline.
OFFLINE_AFTER_SECONDS = 90
MIN_BATTERY_PERCENT = 30
_link_process = None
_link_lock = threading.Lock()


def enabled():
    return bool(getattr(settings, 'MODELANVIL_EXPERIMENTAL_PHONE_HELPER', False))


def require_enabled():
    if not enabled():
        raise ValueError('Phone helpers are experimental. Set MODELANVIL_EXPERIMENTAL_PHONE_HELPER=1 to turn them on.')


UNKNOWN_MEMORY_BYTES = 2 * 1024 ** 3


def is_phone_pool(pool) -> bool:
    return bool(pool and PhoneHelper.all_objects.filter(tenant_id=pool.tenant_id, worker__pool_id=pool.pk).exists())


def normalize_code(code: str) -> str:
    """Accept lower case, spaces and dashes, and the letters people mix up (O for 0, I/L for 1)."""
    table = str.maketrans({'O': '0', 'I': '1', 'L': '1', 'U': 'V'})
    cleaned = ''.join(ch for ch in str(code).upper() if ch.isalnum()).translate(table)
    if len(cleaned) != 4 * CODE_GROUPS or any(ch not in home_protocol.ALPHABET for ch in cleaned):
        raise ValueError(f'Enter the {4 * CODE_GROUPS}-character code shown on your computer.')
    return cleaned


def code_hash(code: str) -> str:
    return hashlib.sha256(normalize_code(code).encode()).hexdigest()


def token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def new_pairing(*, tenant) -> dict:
    """A one-time code for a phone to type, valid for ten minutes."""
    require_enabled()
    raw = ''.join(secrets.choice(home_protocol.ALPHABET) for _ in range(4 * CODE_GROUPS))
    code = '-'.join(raw[i:i + 4] for i in range(0, len(raw), 4))
    expires = timezone.now() + datetime.timedelta(seconds=CODE_SECONDS)
    PhonePairing.all_objects.filter(tenant_id=tenant, used_at__isnull=True, expires_at__lt=timezone.now()).delete()
    PhonePairing.all_objects.create(tenant_id=tenant, code_hash=code_hash(code), expires_at=expires)
    return {'code': code, 'expires_at': expires.isoformat()}


def redeem(code: str, name: str, user_agent: str = '') -> tuple[PhoneHelper, str]:
    """Pair the phone that typed ``code``. Returns the phone and its bearer token (shown once)."""
    try:
        digest = code_hash(code)
    except ValueError:
        raise PermissionError('That code is not right. Check it on your computer and try again.') from None
    name = ' '.join(str(name or '').split())[:60] or 'Phone'
    with transaction.atomic():
        pairing = PhonePairing.all_objects.select_for_update().filter(code_hash=digest).first()
        if pairing is None or pairing.used_at or pairing.expires_at <= timezone.now():
            raise PermissionError('That code is not right or has expired. Make a new one on your computer.')
        pairing.used_at = timezone.now()
        pairing.save(update_fields=['used_at', 'updated_at'])
        tenant = pairing.tenant_id
        taken = set(PhoneHelper.all_objects.filter(tenant_id=tenant).values_list('name', flat=True))
        unique, n = name, 2
        while unique in taken:
            unique, n = f'{name} {n}', n + 1
        pool, _ = WorkerPool.all_objects.get_or_create(tenant_id=tenant, name=(POOL_PREFIX + unique)[:100])
        if pool.status != 'active':
            pool.status = 'active'
            pool.save(update_fields=['status', 'updated_at'])
        # A phone removed earlier under this name left its worker behind (its job history points at it): reuse it.
        worker = Worker.all_objects.filter(tenant_id=tenant, name=(POOL_PREFIX + unique)[:200]).first()
        if worker is None:
            worker = Worker.all_objects.create(tenant_id=tenant, name=(POOL_PREFIX + unique)[:200], pool=pool, slots=1,
                                               status=Worker.Status.OFFLINE, capabilities={})
        else:
            Worker.all_objects.filter(pk=worker.pk).update(pool=pool, slots=1, status=Worker.Status.OFFLINE, capabilities={})
        token = secrets.token_urlsafe(32)
        phone = PhoneHelper.all_objects.create(tenant_id=tenant, name=unique, token_hash=token_hash(token), worker=worker,
                                               last_state={'user_agent': str(user_agent)[:300]})
        Worker.all_objects.filter(pk=worker.pk).update(capabilities={'phone': str(phone.phone_id)})
    return phone, token


def phone_for_token(header: str | None) -> PhoneHelper | None:
    if not header or not header.startswith('Bearer '):
        return None
    return PhoneHelper.all_objects.select_related('worker').filter(token_hash=token_hash(header[7:].strip())).first()


NUMBER = (int, float, type(None))
STATE_FIELDS = {'charging': (bool, type(None)), 'battery_percent': NUMBER, 'battery_supported': (bool,), 'working': (bool,),
                'reason': (str,), 'tokens_per_second': NUMBER, 'cases_done': (int,), 'memory_bytes': (int, type(None)),
                'runtime_ok': (bool,), 'wake_lock': (bool,), 'plugged_in_confirmed': (bool,), 'model': (str, type(None)),
                'cooling_until': NUMBER}


def clean_state(raw) -> dict:
    """Only known fields of the right types (exact types, so true is not a number); strings cut short."""
    if not isinstance(raw, dict):
        return {}
    state = {}
    for key, kinds in STATE_FIELDS.items():
        if key in raw and type(raw[key]) in kinds:
            value = raw[key]
            state[key] = value[:120] if isinstance(value, str) else value
    return state


def capabilities(phone: PhoneHelper, state: dict) -> dict:
    """Worker capabilities: a phone takes evaluation work only while its page says it can."""
    from modelanvil.compute import phone_eval
    # Only Chromium reports navigator.deviceMemory. Safari and Firefox phones send none: assume a modest
    # phone rather than zero, which would keep them from ever taking an evaluation.
    caps = {'phone': str(phone.phone_id), 'memory_bytes': int(state.get('memory_bytes') or UNKNOWN_MEMORY_BYTES)}
    if state.get('runtime_ok'):
        caps.update(evaluation_runtime=phone_eval.CONTRACT_DIGEST, evaluation_build=phone_eval.BUILD_DIGEST)
    return caps


def heartbeat(phone: PhoneHelper, raw_state) -> PhoneHelper:
    state = {**{k: phone.last_state.get(k) for k in ('user_agent',) if k in phone.last_state}, **clean_state(raw_state)}
    phone.last_state = state
    phone.last_seen_at = timezone.now()
    phone.save(update_fields=['last_state', 'last_seen_at', 'updated_at'])
    values = {'capabilities': capabilities(phone, state), 'last_heartbeat_at': timezone.now()}
    worker = Worker.all_objects.get(pk=phone.worker_id)
    if worker.status == Worker.Status.OFFLINE:
        values['status'] = Worker.Status.AVAILABLE
    Worker.all_objects.filter(pk=worker.pk).update(**values)
    return phone


def mark_stale():
    """Phones that stopped checking in go offline (a phone running a case keeps its worker until the case gives up)."""
    cutoff = timezone.now() - datetime.timedelta(seconds=OFFLINE_AFTER_SECONDS)
    stale = PhoneHelper.all_objects.filter(last_seen_at__lt=cutoff).values_list('worker_id', flat=True)
    Worker.all_objects.filter(pk__in=list(stale)).exclude(claimed_jobs__status='running').update(status=Worker.Status.OFFLINE)


def state_of(phone: PhoneHelper) -> str:
    fresh = bool(phone.last_seen_at and (timezone.now() - phone.last_seen_at).total_seconds() <= OFFLINE_AFTER_SECONDS)
    state = phone.last_state or {}
    if not fresh:
        return 'offline'
    if not state.get('runtime_ok', True):
        return 'needs_attention'
    if state.get('working'):
        return 'working'
    return 'waiting'


def serialize(phone: PhoneHelper) -> dict:
    state = phone.last_state or {}
    worker = Worker.all_objects.filter(pk=phone.worker_id).values('pool_id', 'name').first() or {}
    return {'id': str(phone.phone_id), 'name': phone.name, 'state': state_of(phone), 'reason': state.get('reason') or '',
            'charging': state.get('charging'), 'battery_percent': state.get('battery_percent'),
            'battery_supported': bool(state.get('battery_supported')), 'tokens_per_second': state.get('tokens_per_second'),
            'cases_done': state.get('cases_done') or 0, 'model': state.get('model'),
            'last_seen_at': phone.last_seen_at.isoformat() if phone.last_seen_at else None,
            'pool_id': worker.get('pool_id'), 'pool_name': worker.get('name')}


def remove(phone: PhoneHelper):
    with transaction.atomic():
        Worker.all_objects.filter(pk=phone.worker_id).update(status=Worker.Status.OFFLINE, capabilities={})
        worker = Worker.all_objects.get(pk=phone.worker_id)
        WorkerPool.all_objects.filter(pk=worker.pool_id).update(status='draining')
        phone.delete()


# ----------------------------------------------------------------------------- the phone link process

def link_dir() -> Path:
    return Path(settings.MODELANVIL_HOME) / 'phone-link'


def _flag() -> Path:
    return link_dir() / 'enabled'


def read_link_state() -> dict | None:
    with contextlib.suppress(OSError, ValueError):
        return json.loads((link_dir() / 'state.json').read_text())
    return None


def link_command():
    import sys
    root = Path(__file__).resolve().parent.parent.parent
    if getattr(settings, 'MODELANVIL_DESKTOP', False):
        return [sys.executable, '-s', '-m', 'modelanvil.desktop', '--data-dir', str(settings.MODELANVIL_HOME), '--service', 'phone-link']
    return [sys.executable, str(root / 'manage.py'), 'run_phone_link']


def link_state() -> dict:
    from modelanvil.compute.home_service import _pid_alive
    state = read_link_state() or {}
    running = bool(state.get('running') and _pid_alive(state.get('pid')))
    if _link_process is not None and _link_process.poll() is not None:
        running = False
    value = {'enabled': _flag().exists(), 'running': running}
    if running:
        value.update(port=state.get('port'), addresses=state.get('addresses') or [], fingerprint=(state.get('fingerprint') or '')[:16])
    return value


def start_link():
    """Turn the phone link on (and remember it, so the desktop app starts it again next time)."""
    import os
    import subprocess
    global _link_process
    require_enabled()
    _flag().parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    _flag().write_text('1')
    with _link_lock:
        # Already on, or a start a moment ago hasn't written its state yet: wait for that one, never start a second.
        already = link_state()['running'] or (_link_process is not None and _link_process.poll() is None)
        if not already:
            log_path = Path(settings.MODELANVIL_HOME) / 'logs' / 'phone-link.log'
            log_path.parent.mkdir(parents=True, exist_ok=True)
            env = {**os.environ, 'MODELANVIL_EXPERIMENTAL_PHONE_HELPER': '1'}
            with log_path.open('a', encoding='utf-8') as stream:
                _link_process = subprocess.Popen(link_command(), stdin=subprocess.PIPE, stdout=stream, stderr=subprocess.STDOUT,
                                                 env=env, cwd=str(Path(__file__).resolve().parent.parent.parent),
                                                 creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        process = _link_process
    if process is None:  # running, started by another process (the desktop app)
        return link_state()
    for _ in range(150):
        if link_state()['running'] or process.poll() is not None:
            break
        time.sleep(0.1)
    if process.poll() is not None and not link_state()['running']:
        raise ValueError('The phone link stopped right away. See logs/phone-link.log in the data folder.')
    return link_state()


def stop_link():
    import os
    import signal
    global _link_process
    from modelanvil.compute.home_service import _pid_alive
    with contextlib.suppress(FileNotFoundError):
        _flag().unlink()
    with _link_lock:
        if _link_process is not None and _link_process.poll() is None:
            _link_process.terminate()
            with contextlib.suppress(Exception):
                _link_process.wait(15)
        _link_process = None
        state = read_link_state() or {}
        if state.get('running') and _pid_alive(state.get('pid')) and state.get('pid') != os.getpid():
            with contextlib.suppress(OSError):
                os.kill(state['pid'], signal.SIGTERM)
    for _ in range(50):
        if not link_state()['running']:
            break
        time.sleep(0.1)
    return link_state()
