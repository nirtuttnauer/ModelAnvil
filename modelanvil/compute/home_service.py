"""Train on another computer at home (experimental): pairing, status and the remote trainer.

A paired helper computer becomes one worker in its own pool (``Home computer · <name>``).
The training run is still owned, checkpointed and published by this installation: only the
trainer process runs on the helper. ``RemoteChild`` stands in for the local trainer process
in ``scale_runtime``, so preflight, memory planning, checkpoints, early stopping, resume and
export all follow the same code path as a run on this computer.

Off unless ``MODELANVIL_EXPERIMENTAL_HOME_TRAINING=1``.
"""
from __future__ import annotations

import contextlib
import logging
import platform
import queue
import shutil
import threading
import time
from pathlib import Path

from django.conf import settings
from django.db import transaction
from django.utils import timezone

from modelanvil import experiments
from modelanvil.compute import home_client, home_protocol
from modelanvil.compute.models import HomeComputer
from modelanvil.jobs.models import Worker, WorkerPool

log = logging.getLogger(__name__)
POOL_PREFIX = 'Home computer · '
OFFLINE_AFTER_SECONDS = 45
EVENT_RETRY_SECONDS = 120


def enabled():
    return experiments.enabled('HOME_TRAINING')


def require_enabled():
    if not enabled():
        raise ValueError('Training on another computer is experimental. Set MODELANVIL_EXPERIMENTAL_HOME_TRAINING=1 to turn it on.')


def client_for(computer: HomeComputer, timeout=60.0) -> home_client.HelperClient:
    from modelanvil.agent_access.secret_box import unseal
    return home_client.HelperClient(computer.address, computer.port, computer.fingerprint, unseal(computer.sealed_token)['token'],
                                    timeout=timeout)


def computer_for_worker(worker) -> HomeComputer | None:
    caps = worker.capabilities if isinstance(worker.capabilities, dict) else {}
    if not caps.get('home_computer'):
        return None
    return HomeComputer.all_objects.filter(tenant_id=worker.tenant_id, worker_id=worker.pk).first()


def _runner(tenant):
    from modelanvil.jobs.setup import PROFILES
    from modelanvil.runners.models import RunnerManifest
    from modelanvil.runners.training import scale_runtime
    manifest = scale_runtime.runner_manifest()
    runner, _ = RunnerManifest.all_objects.get_or_create(tenant_id=tenant, name=f"Installed {PROFILES['any-model'][0]}", version='1',
        defaults={'manifest': manifest, 'digest': scale_runtime.digest(manifest),
                  'compatibility': {'contract_digest': scale_runtime.CONTRACT_DIGEST}})
    return runner


def capabilities(status: dict, computer_id) -> dict:
    """Worker capabilities from what the helper reports, in the scale runtime's terms."""
    from modelanvil.runners.training import scale_runtime
    observed = status.get('observed') or {}
    device = observed.get('device') or {}
    caps = {'home_computer': str(computer_id), 'accelerator': device.get('backend', 'cpu'),
            'memory_bytes': int(status.get('memory_bytes') or 0)}
    if observed and status.get('trainer_digest') == home_protocol.trainer_digest():
        caps.update(training_runtime=scale_runtime.CONTRACT_DIGEST, gpu_backend=device.get('backend'), gpu_device=device.get('id'),
                    gpu_count=observed.get('count', 1), gpu_packages=status.get('packages') or {},
                    gpu_memory_bytes=observed.get('capacity_bytes'))
    return caps


def problem(status: dict) -> str:
    """Why a reachable helper cannot take this installation's training, in plain words; '' when it can."""
    from modelanvil.runners.training import scale_runtime
    if not scale_runtime.enabled():
        return 'Turn on MODELANVIL_EXPERIMENTAL_SCALE_TRAINING on this computer too; home computers train imported models with it.'
    if status.get('error'):
        return status['error']
    if not status.get('observed'):
        return 'The other computer cannot see a training device.'
    if status.get('trainer_digest') != home_protocol.trainer_digest():
        return 'The other computer runs a different ModelAnvil version. Update both computers to the same version.'
    if (status.get('packages') or {}) != scale_runtime.PACKAGES:
        return 'Install the training runtime on the other computer first.'
    if int(status.get('memory_bytes') or 0) < scale_runtime.LIMITS['memory_bytes']:
        return 'The other computer has less than 8 GiB of memory, which training needs.'
    return ''


def pair(*, tenant, address, port, code) -> HomeComputer:
    from modelanvil.agent_access.secret_box import seal
    require_enabled()
    paired = home_client.pair(address, port or home_protocol.DEFAULT_PORT, code, client_name=platform.node() or 'ModelAnvil')
    with transaction.atomic():
        existing = HomeComputer.all_objects.select_for_update().filter(tenant_id=tenant, helper_id=paired['helper_id']).first()
        name = paired['name'] or paired['address']
        pool, _ = WorkerPool.all_objects.get_or_create(tenant_id=tenant, name=(POOL_PREFIX + name)[:100])
        if pool.status != 'active':
            pool.status = 'active'
            pool.save(update_fields=['status', 'updated_at'])
        _runner(tenant)
        if existing:
            worker = existing.worker
        else:
            worker, _ = Worker.all_objects.get_or_create(tenant_id=tenant, name=(POOL_PREFIX + name)[:200], pool=pool,
                                                         defaults={'slots': 1, 'status': Worker.Status.OFFLINE, 'capabilities': {}})
        values = {'name': name[:80], 'client_id': paired['client_id'], 'address': paired['address'], 'port': paired['port'],
                  'fingerprint': paired['fingerprint'], 'sealed_token': seal({'token': paired['token']}), 'last_error': ''}
        if existing:
            for key, value in values.items():
                setattr(existing, key, value)
            existing.save()
            computer = existing
        else:
            computer = HomeComputer.all_objects.create(tenant_id=tenant, helper_id=paired['helper_id'], worker=worker, **values)
        Worker.all_objects.filter(pk=worker.pk).update(capabilities={'home_computer': str(computer.computer_id), 'accelerator': 'cpu',
                                                                     'memory_bytes': 0}, slots=1)
    refresh(computer)
    return computer


def refresh(computer: HomeComputer, timeout=8.0) -> HomeComputer:
    """Ask the helper how it is doing and mirror that onto its worker."""
    try:
        status = client_for(computer, timeout=timeout).hello()
        if not status.get('paired'):
            raise home_client.HelperError('The other computer no longer knows this one. Pair it again.')
        error = problem(status)
        computer.last_status = {k: status.get(k) for k in ('observed', 'packages', 'memory_bytes', 'busy', 'platform', 'trainer_digest', 'error')}
        computer.last_seen_at = timezone.now()
        computer.last_error = error[:500]
        caps = capabilities(status, computer.computer_id)
        worker = Worker.all_objects.get(pk=computer.worker_id)
        values = {'capabilities': caps, 'last_heartbeat_at': timezone.now()}
        if worker.status == Worker.Status.OFFLINE:
            values['status'] = Worker.Status.AVAILABLE
        Worker.all_objects.filter(pk=worker.pk).update(**values)
    except (home_client.HelperError, ValueError) as exc:
        computer.last_error = str(exc)[:500]
        stale = not computer.last_seen_at or (timezone.now() - computer.last_seen_at).total_seconds() > OFFLINE_AFTER_SECONDS
        if stale:
            Worker.all_objects.filter(pk=computer.worker_id).exclude(claimed_jobs__status='running').update(status=Worker.Status.OFFLINE)
    computer.save(update_fields=['last_status', 'last_seen_at', 'last_error', 'updated_at'])
    return computer


def remove(computer: HomeComputer):
    with contextlib.suppress(Exception):
        client_for(computer, timeout=5).unpair()
    with transaction.atomic():
        worker = Worker.all_objects.get(pk=computer.worker_id)
        Worker.all_objects.filter(pk=worker.pk).update(status=Worker.Status.OFFLINE, capabilities={})
        WorkerPool.all_objects.filter(pk=worker.pool_id).update(status='draining')
        computer.delete()


def serialize(computer: HomeComputer) -> dict:
    status = computer.last_status or {}
    observed = status.get('observed') or {}
    device = observed.get('device') or {}
    fresh = bool(computer.last_seen_at and (timezone.now() - computer.last_seen_at).total_seconds() <= OFFLINE_AFTER_SECONDS)
    state = 'offline' if not fresh else 'needs_attention' if computer.last_error else 'busy' if status.get('busy') else 'ready'
    worker = Worker.all_objects.filter(pk=computer.worker_id).values('pool_id', 'name').first() or {}
    return {'id': str(computer.computer_id), 'name': computer.name, 'address': computer.address, 'port': computer.port,
            'state': state, 'message': computer.last_error, 'device': device.get('name') or device.get('id'),
            'backend': device.get('backend'), 'device_count': observed.get('count'),
            'memory_bytes': observed.get('capacity_bytes'), 'platform': status.get('platform'),
            'last_seen_at': computer.last_seen_at.isoformat() if computer.last_seen_at else None,
            'pool_id': worker.get('pool_id'), 'pool_name': (POOL_PREFIX + computer.name)[:100],
            'fingerprint': computer.fingerprint[:16]}


def live_observation(worker) -> dict:
    """At preflight and launch: ask the helper again, so placement uses what it reports right now."""
    computer = computer_for_worker(worker)
    if computer is None:
        raise ValueError('This worker is not a paired home computer.')
    require_enabled()
    try:
        status = client_for(computer, timeout=15).hello()
    except home_client.HelperError as exc:
        raise ValueError(f'{computer.name} is not reachable: {exc}') from None
    error = problem(status)
    if error:
        raise ValueError(f'{computer.name}: {error}')
    return status


# ----------------------------------------------------------------------------- remote trainer

class _Process:
    """The bits of subprocess.Popen that scale_runtime uses."""

    def __init__(self):
        self.returncode = None
        self.finished = threading.Event()

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        if not self.finished.wait(timeout):
            import subprocess
            raise subprocess.TimeoutExpired('remote trainer', timeout)
        return self.returncode


def _inputs(spec: dict, work: Path):
    """Relative names of every input file the spec reads, and the spec with relative paths."""
    home_protocol.check_spec(spec)
    relative, names = dict(spec), []
    for field in home_protocol.PATH_FIELDS:
        value = spec.get(field)
        if value is None:
            continue
        path = Path(value)
        rel = path.relative_to(work).as_posix()
        relative[field] = rel
        if field == 'output_dir':
            continue
        if path.is_dir():
            names.extend(p.relative_to(work).as_posix() for p in sorted(path.rglob('*')) if p.is_file())
        elif path.is_file():
            names.append(rel)
    return relative, names


class RemoteChild:
    """Runs scale/trainer.py on a paired helper and looks like scale_runtime.Child to its caller.

    Checkpoint and export folders are downloaded into the local work folder before their
    event is handed on, so the caller stores them exactly as it stores local ones.
    """

    def __init__(self, computer: HomeComputer, spec: dict, work: Path, devices=1, log_path: Path | None = None):
        self.computer, self.work = computer, Path(work)
        self.client = client_for(computer, timeout=120)
        self.events = queue.Queue()
        self.process = _Process()
        self.log_path = log_path
        self.stopping = False
        self.stats = {'bytes_sent': 0, 'bytes_received': 0, 'upload_seconds': 0.0}
        self._tail = ''
        relative, names = _inputs(spec, self.work)
        started = time.monotonic()
        files, sent = self.client.upload_tree(self.work, names)
        self.stats.update(bytes_sent=sent, upload_seconds=round(time.monotonic() - started, 3))
        self.job_id = self.client.start(relative, files, devices)
        self.thread = threading.Thread(target=self._read, name=f'home-remote-{self.job_id[:8]}', daemon=True)
        self.thread.start()

    def _note(self, text):
        self._tail = (self._tail + text + '\n')[-4000:]
        if self.log_path:
            with contextlib.suppress(OSError), open(self.log_path, 'a', encoding='utf-8') as stream:
                stream.write(text + '\n')

    def _localize(self, event):
        path = event.get('path')
        if event.get('event') in ('checkpoint', 'exported') and isinstance(path, str):
            relative = home_protocol.relative_path(path)
            target = self.work / relative
            shutil.rmtree(target, ignore_errors=True)
            self.stats['bytes_received'] += self.client.download_dir(self.job_id, relative, target)
            event['path'] = str(target)
        return event

    def _read(self):
        cursor, failing_since = 0, None
        try:
            while True:
                try:
                    batch = self.client.events(self.job_id, cursor, wait=10)
                    for event in batch['events']:
                        self.events.put(self._localize(event))
                    cursor = batch['next']
                    failing_since = None
                    if batch['done']:
                        if batch.get('tail'):
                            self._note(batch['tail'])
                        self.process.returncode = batch['returncode'] if batch['returncode'] is not None else 1
                        return
                except home_client.HelperUnreachable as exc:
                    failing_since = failing_since or time.monotonic()
                    if self.stopping or time.monotonic() - failing_since > EVENT_RETRY_SECONDS:
                        raise
                    self._note(f'{exc}; retrying')
                    time.sleep(3)
        except Exception as exc:  # noqa: BLE001 - becomes the run's failure message
            message = f'Lost {self.computer.name} during training: {exc}'
            self._note(message)
            if not self.stopping:
                self.events.put({'event': 'failed', 'message': message})
            self.process.returncode = 1
        finally:
            self.events.put(None)
            self.process.finished.set()

    def stop(self):
        if self.process.returncode is None:
            self.stopping = True
            with contextlib.suppress(Exception):
                self.client.stop(self.job_id)
            self.process.finished.wait(60)

    def tail(self, limit=1500):
        return self._tail[-limit:]

    def close(self):
        self.stop()
        with contextlib.suppress(Exception):
            self.client.remove(self.job_id)


# ----------------------------------------------------------------------------- the loop that feeds helpers

def execute_for(computer_id, stop: threading.Event):
    """One helper's worker: claim training jobs from its pool while the helper is reachable."""
    from modelanvil.jobs.executor import execute_one
    from modelanvil.runners.training.executor import training_worker_executor
    while not stop.is_set():
        computer = HomeComputer.all_objects.filter(computer_id=computer_id).first()
        if computer is None:
            return
        worker = Worker.all_objects.get(pk=computer.worker_id)
        if worker.status != Worker.Status.OFFLINE and worker.capabilities.get('training_runtime') and not computer.last_error:
            try:
                outcome = execute_one(worker, training_worker_executor)
            except Exception:  # noqa: BLE001 - keep serving; the job records its own failure
                log.exception('Home computer worker %s failed', computer.name)
                outcome = {'claimed': False}
            if outcome.get('claimed'):
                continue
        stop.wait(3)


def serve(stop: threading.Event | None = None, interval=5.0):
    """Keep every paired helper's status fresh and run one claim loop per helper."""
    stop = stop or threading.Event()
    loops: dict[str, threading.Thread] = {}
    while not stop.is_set():
        if enabled():
            for computer in HomeComputer.all_objects.all():
                try:
                    refresh(computer)
                except Exception as exc:  # noqa: BLE001 - one unreadable computer must not stop the others
                    log.exception('home computer %s could not be refreshed', computer.computer_id)
                    HomeComputer.all_objects.filter(pk=computer.pk).update(last_error=f'Could not check this computer: {exc}'[:500])
                    continue
                key = str(computer.computer_id)
                if key not in loops or not loops[key].is_alive():
                    loops[key] = threading.Thread(target=execute_for, args=(computer.computer_id, stop), daemon=True,
                                                  name=f'home-computer-{key[:8]}')
                    loops[key].start()
        stop.wait(interval)


# ----------------------------------------------------------------------------- helper mode on this computer

_helper_process = None
_helper_lock = threading.Lock()


def _helper_flag():
    return Path(settings.MODELANVIL_HOME) / 'home-helper' / 'enabled'


def helper_command():
    import sys
    root = Path(__file__).resolve().parent.parent.parent
    if getattr(settings, 'MODELANVIL_DESKTOP', False):
        return [sys.executable, '-s', '-m', 'modelanvil.desktop', '--data-dir', str(settings.MODELANVIL_HOME), '--service', 'home-helper']
    return [sys.executable, str(root / 'manage.py'), 'run_home_helper']


def _pid_alive(pid):
    import os
    if type(pid) is not int or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def helper_state():
    """Helper mode on this computer: on or off, the pairing code and the addresses to type elsewhere."""
    from modelanvil.compute.home_helper import read_state
    state = read_state(settings.MODELANVIL_HOME) or {}
    running = bool(state.get('running') and _pid_alive(state.get('pid')))
    if _helper_process is not None and _helper_process.poll() is not None:
        running = False
    value = {'enabled': _helper_flag().exists(), 'running': running}
    if running:
        expires = state.get('code_expires_at') or 0
        value.update(name=state.get('name'), port=state.get('port'), addresses=state.get('addresses') or [],
                     code=state.get('code') if expires > time.time() else None, code_expires_at=expires,
                     fingerprint=(state.get('fingerprint') or '')[:16], paired=state.get('paired') or [], busy=bool(state.get('busy')))
    return value


def start_helper():
    """Turn helper mode on (and remember it, so the desktop app starts it again next time)."""
    import os
    import subprocess
    global _helper_process
    require_enabled()
    flag = _helper_flag()
    flag.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    flag.write_text('1')
    with _helper_lock:
        if helper_state()['running']:
            return helper_state()
        log_path = Path(settings.MODELANVIL_HOME) / 'logs' / 'home-helper.log'
        log_path.parent.mkdir(parents=True, exist_ok=True)
        env = {**os.environ, experiments.variable('HOME_TRAINING'): '1'}
        with log_path.open('a', encoding='utf-8') as stream:
            _helper_process = subprocess.Popen(helper_command(), stdin=subprocess.PIPE, stdout=stream, stderr=subprocess.STDOUT, env=env,
                                               cwd=str(Path(__file__).resolve().parent.parent.parent),
                                               creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    for _ in range(100):
        state = helper_state()
        if state['running'] or _helper_process.poll() is not None:
            break
        time.sleep(0.1)
    if _helper_process.poll() is not None:
        raise ValueError('Helper mode stopped right away. See logs/home-helper.log in the data folder.')
    return helper_state()


def stop_helper():
    import os
    import signal
    global _helper_process
    from modelanvil.compute.home_helper import read_state
    with contextlib.suppress(FileNotFoundError):
        _helper_flag().unlink()
    with _helper_lock:
        if _helper_process is not None and _helper_process.poll() is None:
            _helper_process.terminate()
            with contextlib.suppress(Exception):
                _helper_process.wait(15)
        _helper_process = None
        state = read_state(settings.MODELANVIL_HOME) or {}
        if state.get('running') and _pid_alive(state.get('pid')) and state.get('pid') != os.getpid():
            with contextlib.suppress(OSError):
                os.kill(state['pid'], signal.SIGTERM)
    for _ in range(50):
        if not helper_state()['running']:
            break
        time.sleep(0.1)
    return helper_state()


def new_code():
    """Show a fresh pairing code (the helper rotates it on request through a touch file)."""
    marker = Path(settings.MODELANVIL_HOME) / 'home-helper' / 'rotate'
    marker.write_text(str(time.time()))
    for _ in range(80):
        time.sleep(0.1)
        if not marker.exists():
            break
    return helper_state()


def read_own_helper_id():
    path = Path(settings.MODELANVIL_HOME) / 'home-helper' / 'helper-id'
    with contextlib.suppress(OSError):
        return path.read_text().strip()
    return None
