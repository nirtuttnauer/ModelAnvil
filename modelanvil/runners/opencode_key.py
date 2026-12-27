"""A project's own OpenCode API key: checked once, kept encrypted, and used to ask OpenCode's hosted models directly.

The key goes to one address, ``BASE``, never through a redirect, and no part of the API returns it. It needs no OpenCode
program, so it also works on a shared server. The free models refuse every client but OpenCode itself; those still come
from the installed program (``opencode.py``).
"""
import base64
import hashlib
import json
import logging
import os
import secrets
import time
import urllib.error
import urllib.request

from django.conf import settings
from django.utils import timezone

from modelanvil.core.checks import INSECURE_DEFAULT_SECRET_KEY
from modelanvil.runners import opencode

log = logging.getLogger(__name__)
BASE = 'https://opencode.ai/inference'
#: How each plan's models are called and where they live under BASE. The names match the OpenCode program's.
PLANS = {'opencode': ('', 'OpenCode'), 'opencode-go': ('/go', 'OpenCode Go')}
#: OpenCode asks clients to name themselves.
AGENT = 'ModelAnvil'
MOST_MODELS = 64
MOST_BYTES = 8 * 1024 * 1024
#: Thinking counts towards a model's output limit, so short answers need this much more room.
THINKING_TOKENS = 4096
#: Each thought token arrives as its own event of a few hundred bytes.
MOST_STREAMED = 8 * 1024 * 1024


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def _open(path, key=None, *, body=None, headers=None, timeout=30):
    sent = {'User-Agent': AGENT, **({'Authorization': f'Bearer {key}'} if key else {}), **(headers or {})}
    request = urllib.request.Request(BASE + path, data=body, headers=sent)
    # No environment proxy, netrc, cookies or redirects: the key goes to this address and nowhere else.
    return urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect()).open(request, timeout=timeout)


# -- Keeping the key ----------------------------------------------------------


def _material():
    if settings.MODELANVIL_SECRETS_KEY or settings.SECRET_KEY != INSECURE_DEFAULT_SECRET_KEY:
        return settings.MODELANVIL_SECRETS_KEY or settings.SECRET_KEY
    # A development install shares its default secret with everyone who has the source, so it gets a random one of its own.
    path = settings.MODELANVIL_HOME / 'storage' / 'opencode-sealing-key'
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), 'w') as file:
            file.write(secrets.token_urlsafe(50))
    except FileExistsError:
        pass
    for _ in range(40):  # another process may be writing it at this moment
        value = path.read_text().strip()
        if value:
            return value
        time.sleep(0.05)
    log.error('The file that protects saved OpenCode keys is empty: %s', path)
    raise ValueError('ModelAnvil could not read the file that protects saved keys. The server log says where it is.')


def _box(tenant, project):
    from cryptography.fernet import Fernet
    # The project is part of the key, so one project's sealed text opens for no other.
    return Fernet(base64.urlsafe_b64encode(hashlib.sha256(f'modelanvil.opencode-key.v1:{tenant}:{project}:{_material()}'.encode()).digest()))


def _unseal(credential):
    """The saved key, or None when this installation's secret changed since it was saved."""
    from cryptography.fernet import InvalidToken
    try:
        return _box(credential.tenant_id, credential.project_id).decrypt(credential.key_ciphertext.encode()).decode()
    except (InvalidToken, ValueError, OSError):
        return None


def _credential(tenant, project):
    from modelanvil.runners.models import OpenCodeCredential
    return OpenCodeCredential.all_objects.filter(tenant_id=tenant, project_id=project).first() if tenant and project else None


def _error(refusal):
    """Whether a refusal is OpenCode's own, not one from something in between such as a firewall."""
    with refusal:
        try:
            said = json.loads(refusal.read(65536))
        except (OSError, ValueError):
            return False
    return isinstance(said, dict) and bool(said.get('error'))


def check(key):
    """Ask OpenCode about a key. Returns whether its Go plan covers it; raises ValueError when it is not a working key."""
    try:
        with _open('/go/v1/usage', key, timeout=15):
            return True
    except urllib.error.HTTPError as exc:
        said = _error(exc)
        if exc.code == 403 and said:  # OpenCode's own refusal: a working key without the Go plan
            return False
        if exc.code == 401:
            raise ValueError('OpenCode did not accept this key. Check it is copied in full and has not been removed.') from None
        raise ValueError(f'OpenCode could not check the key now (HTTP {exc.code}). Try again in a moment.') from None
    except OSError:
        raise ValueError('OpenCode could not be reached. Check the internet connection and try again.') from None


def save(tenant, project, key, *, covers_go, actor):
    from modelanvil.runners.models import OpenCodeCredential
    return OpenCodeCredential.all_objects.update_or_create(tenant_id=tenant, project_id=project, defaults={
        'key_ciphertext': _box(tenant, project).encrypt(key.encode()).decode(), 'key_hint': key[-4:], 'covers_go': covers_go,
        'connected_by': str(actor or '')[:200], 'verified_at': timezone.now()})[0]


def remove(tenant, project):
    from modelanvil.runners.models import OpenCodeCredential
    return OpenCodeCredential.all_objects.filter(tenant_id=tenant, project_id=project).delete()[0] > 0


def status(tenant, project):
    """What the page may show: that a key is saved and its last four characters, never the key."""
    credential = _credential(tenant, project)
    if credential is None:
        return {'allowed': settings.MODELANVIL_OPENCODE_KEYS, 'saved': False, 'needs_key_again': False, 'key_hint': None, 'covers_go': False, 'verified_at': None}
    return {'allowed': settings.MODELANVIL_OPENCODE_KEYS, 'saved': True, 'needs_key_again': _unseal(credential) is None, 'key_hint': credential.key_hint, 'covers_go': credential.covers_go,
            'verified_at': credential.verified_at.isoformat() if credential.verified_at else None}


# -- Models -------------------------------------------------------------------


def parse(provider, listed):
    """The open chat models in OpenCode's public list that a key can use."""
    found = []
    for row in listed.get('data') or [] if isinstance(listed, dict) else []:
        if not isinstance(row, dict) or not isinstance(row.get('id'), str) or not 1 <= len(row['id']) <= 80:
            continue
        name, api, cost = row['id'], row.get('api') or {}, (row.get('cost') or {}).get('text') or {}
        prices = [(cost.get(side) or {}).get('price') for side in ('input', 'output')]
        open_weights = row['open_weights'] if isinstance(row.get('open_weights'), bool) else opencode.is_open(name)
        if row.get('type') != 'chat' or 'chat-completions' not in api or not open_weights or name.endswith('-free') or not any(prices):
            continue
        reasoning = (row.get('capabilities') or {}).get('reasoning') or {}
        efforts = reasoning.get('effort') if isinstance(reasoning.get('effort'), list) else []
        found.append({'id': f'{provider}/{name}', 'name': f"{str(row.get('name') or name)[:120]} ({PLANS[provider][1]})", 'free': False,
                      'thinks': bool(reasoning.get('supported')),
                      # Thinking costs time and money that short answers don't need.
                      'effort': next((e for e in ('none', 'minimal', 'low') if e in efforts), '')})
    return sorted(found, key=lambda m: m['name'].lower())[:MOST_MODELS]


def _read(provider):
    try:
        with _open(f'{PLANS[provider][0]}/v1/models', timeout=10) as response:  # anyone may read the list, so no key goes with it
            return parse(provider, json.loads(response.read(MOST_BYTES)))
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        log.warning('The %s model list could not be read (%s)', PLANS[provider][1], type(exc).__name__)
        return None


_listed = {provider: opencode.Listing(lambda provider=provider: _read(provider), f'{provider}-list') for provider in PLANS}


def models(tenant, project):
    """``(key, models)`` for a project with a saved key, else ``(None, [])``. An offline project asks nothing."""
    from modelanvil.core.models import ProjectPrivacyPolicy
    if settings.MODELANVIL_OFFLINE or not settings.MODELANVIL_OPENCODE_KEYS:
        return None, []
    credential = _credential(tenant, project)
    key = _unseal(credential) if credential else None
    if key is None or ProjectPrivacyPolicy.all_objects.filter(tenant_id=tenant, project_id=project, offline=True).exists():
        return None, []
    plans = [provider for provider in PLANS if provider == 'opencode' or credential.covers_go]
    return key, [model for provider in plans for model in _listed[provider].get()]


# -- Asking -------------------------------------------------------------------


REFUSALS = {401: 'OpenCode did not accept the saved key. Add it again under Privacy and data.',
            402: 'the OpenCode account has no balance left.',
            403: "OpenCode does not allow this model for the key. Its workspace's privacy settings may block the region the model runs in.",
            404: 'OpenCode does not offer this model any more.',
            429: 'the OpenCode limit is used up for now.'}


def ask(value, messages, *, max_tokens, temperature, seed):
    """The open response of one streamed question."""
    provider, name = value['model'].split('/', 1)
    model = next((m for m in _listed[provider].get() if m['id'] == value['model']), {})
    body = {'model': name, 'messages': messages, 'max_tokens': max_tokens + (THINKING_TOKENS if model.get('thinks') else 0),
            'temperature': temperature, 'stream': True, 'stream_options': {'include_usage': True},
            **({'seed': seed} if seed is not None else {}), **({'reasoning_effort': model['effort']} if model.get('effort') else {})}
    # The same for each turn of a conversation, which lets OpenCode reuse what it has read.
    start = json.dumps(messages[:2], sort_keys=True).encode()
    try:
        return _open(f'{PLANS[provider][0]}/openai/v1/chat/completions', value['api_key'], body=json.dumps(body, allow_nan=False).encode(),
                     headers={'Content-Type': 'application/json', 'Accept': 'text/event-stream', 'x-opencode-session': hashlib.sha256(start).hexdigest()[:32]})
    except urllib.error.HTTPError as exc:
        exc.close()
        # Only the status: the provider's own words may repeat what was sent.
        raise ValueError(f"External generation failed: {REFUSALS.get(exc.code, f'OpenCode answered with HTTP {exc.code}.')}") from None
    except OSError:
        raise ValueError('External generation failed: OpenCode could not be reached.') from None
