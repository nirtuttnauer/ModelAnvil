"""Explicit project-scoped compatible providers. Credentials stay on the API host."""
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from copy import deepcopy
from functools import lru_cache
import json
import math
import time
from urllib.parse import urlsplit
import urllib.request
import uuid

from django.conf import settings

from modelanvil.runners import opencode, opencode_key

NAMESPACE = uuid.UUID('264db0a6-845e-43b5-b71a-42f7c7618e05')
_ANY = object()
_only = ContextVar('external_only_target', default=_ANY)
_record = ContextVar('external_call_record', default=None)


@contextmanager
def only_target(target, record=None):
    """Refuse every connected model but ``target``, an ``(endpoint, model, credential id)``, or all of them when it is None.

    ``record(value)`` is a context manager entered around every call that is let through, before anything is sent. It
    yields a function that is called when the answer has arrived whole."""
    token, recording = _only.set(target), _record.set(record)
    try:
        yield
    finally:
        _only.reset(token)
        _record.reset(recording)


def configured(tenant, project):
    scope = f'{tenant}:{project}'
    values = settings.MODELANVIL_EXTERNAL_PROVIDERS.get(scope, {})
    keys = settings.MODELANVIL_EXTERNAL_PROVIDER_KEYS.get(scope, {})
    if not isinstance(values, dict) or len(values) > 16:
        raise ValueError('Invalid installed provider configuration.')
    result = {}
    for key, value in values.items():
        if (not isinstance(key, str) or not 1 <= len(key) <= 80 or not isinstance(value, dict)
                or set(value) != {'name', 'endpoint', 'model', 'credential_id'}
                or any(not isinstance(v, str) or not v.strip() or len(v) > 2048 for v in value.values())):
            raise ValueError('Invalid installed provider configuration.')
        endpoint = urlsplit(value['endpoint'])
        secret = keys.get(value['credential_id']) if isinstance(keys, dict) else None
        if not isinstance(secret, str) or not 1 <= len(secret) <= 2048 or '\r' in secret or '\n' in secret:
            raise ValueError('The installed provider credential is unavailable.')
        if (endpoint.username or endpoint.password or endpoint.query or endpoint.fragment or not endpoint.hostname
                or endpoint.scheme != 'https' and not (settings.DEBUG and endpoint.scheme == 'http' and endpoint.hostname in ('127.0.0.1', '::1'))
                or not endpoint.path.endswith('/chat/completions')):
            raise ValueError('Provider endpoints require HTTPS, no embedded secrets and the exact chat/completions path.')
        identifier = str(uuid.uuid5(NAMESPACE, f'{tenant}:{project}:{key}'))
        result[identifier] = {**deepcopy(value), 'api_key': secret}
    if tenant and project:
        key, keyed = opencode_key.models(tenant, project)
        # A model both ways offer stays one model with one id, so ticking it survives adding or removing the key.
        offered = {**{m['id']: (m, '') for m in opencode.models()}, **{m['id']: (m, key) for m in keyed}}
        for model, api_key in offered.values():
            identifier = str(uuid.uuid5(NAMESPACE, f'{tenant}:{project}:opencode:{model["id"]}'))
            result[identifier] = {'name': model['name'], 'endpoint': opencode.ENDPOINT, 'model': model['id'],
                                  'credential_id': 'opencode', 'free': model['free'], 'says_open': model.get('says_open'), 'api_key': api_key}
    return result


def public_target(identifier, value):
    return {'id': identifier, **{k: v for k, v in value.items() if k != 'api_key'}}


def installed_targets(tenant, project):
    return [public_target(identifier, value) for identifier, value in configured(tenant, project).items()]


def resolve(identifier, tenant, project):
    from modelanvil.core.privacy import project_policy
    policy = project_policy(tenant, project)
    value = configured(tenant, project).get(str(identifier))
    if policy['offline'] or str(identifier) not in policy['external_generation_targets'] or value is None:
        raise ValueError('This external provider is unavailable or disabled in project Privacy settings.')
    return value


def catalog(tenant, project):
    from modelanvil.core.privacy import project_policy
    policy = project_policy(tenant, project)
    return [{**value, 'object': 'model', 'format': 'external', 'owned_by': 'external-provider',
        'load_tested': False, 'chat_template': '', 'devices': ['external'], 'max_tokens': 256,
        'context_limit': None, 'tokenizer_kind': 'upstream', 'base_model_id': None, 'training_run_id': None}
        for value in installed_targets(tenant, project) if not policy['offline'] and value['id'] in policy['external_generation_targets']]


def accessible_request(record, tenant, project):
    if record.model_version_id is not None:
        from modelanvil.identity.models import check_resource_access
        return check_resource_access(record.model_version, project, tenant)
    try:
        value = resolve(record.provider_snapshot['id'], tenant, project)
        # OpenCode's program and its model list name the same model differently.
        ignored = {'reported_model', *(('name', 'free', 'says_open') if value['endpoint'] == opencode.ENDPOINT else ())}
        now = public_target(record.provider_snapshot['id'], value)
        return all(now.get(k) == record.provider_snapshot.get(k) for k in (set(now) | set(record.provider_snapshot)) - ignored)
    except (ValueError, KeyError):
        return False


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


@lru_cache(maxsize=1)
def _opener():
    """No environment proxy, netrc, cookies, redirects or browser credential transport.

    Kept, because making one reads every certificate this computer trusts, and a build asks hundreds of questions."""
    return urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())


@contextmanager
def session(value, messages, *, max_tokens, temperature, seed, prompt_format, device):
    if device != 'external' or prompt_format != 'model' or not math.isfinite(temperature):
        raise ValueError('External providers require their native chat formatting and external device.')
    only = _only.get()
    if only is not _ANY and only != (value['endpoint'], value['model'], value['credential_id']):
        raise ValueError(f'Nothing was sent to {value["name"]}: it is not the teacher chosen for this build.')
    record = _record.get()
    with record(value) if record else nullcontext(lambda: None) as answered:
        with _send(value, messages, max_tokens=max_tokens, temperature=temperature, seed=seed) as stream:
            yield _until_complete(stream, answered)


def _until_complete(stream, answered):
    """The same parts, saying so when the answer is whole."""
    for part in stream:
        if 'finish_reason' in part:
            answered()
        yield part


@contextmanager
def _send(value, messages, *, max_tokens, temperature, seed):
    if value['endpoint'] == opencode.ENDPOINT and value.get('api_key'):
        with opencode_key.ask(value, messages, max_tokens=max_tokens, temperature=temperature, seed=seed) as response:
            try:
                if response.headers.get_content_type() != 'text/event-stream':
                    raise ValueError
                yield parts(response, seconds=opencode.ANSWER_SECONDS, most=opencode_key.MOST_STREAMED, exact_usage=False)
            except Exception:
                raise ValueError('External generation failed: OpenCode stopped before the answer was complete.') from None
        return
    if value['endpoint'] == opencode.ENDPOINT:
        with opencode.session(value, messages, temperature=temperature) as stream:
            yield stream
        return
    body = json.dumps({'model': value['model'], 'messages': messages, 'max_tokens': max_tokens,
        'temperature': temperature, 'seed': seed, 'stream': True, 'stream_options': {'include_usage': True}}, allow_nan=False).encode()
    request = urllib.request.Request(value['endpoint'], data=body,
        headers={'Authorization': 'Bearer ' + value['api_key'], 'Content-Type': 'application/json', 'Accept': 'text/event-stream, application/json',
                 # Hosted gateways commonly refuse urllib's default agent.
                 'User-Agent': 'ModelAnvil'}, method='POST')
    try:
        with _opener().open(request, timeout=30) as response:
            if response.headers.get_content_type() != 'text/event-stream':
                raise ValueError('Expected a compatible event stream.')
            yield parts(response)
    except Exception:
        # Upstream URLs, response bodies and authentication errors may contain secrets.
        raise ValueError('External generation failed; check the selected endpoint, credential and provider limits.') from None


def parts(response, seconds=60, most=256 * 1024, exact_usage=True):
    started = time.monotonic()
    pending, total, output_size = b'', 0, 0
    usage, finish, reported_model = None, None, None
    while True:
        if time.monotonic() - started > seconds:
            raise ValueError('External generation exceeded its time limit.')
        raw = response.read1(4096)
        if not raw:
            raise ValueError('External stream ended without completion.')
        total += len(raw); pending += raw
        pending = pending.replace(b'\r\n', b'\n')
        if total > most or len(pending) > 65536:
            raise ValueError('External stream exceeded its size limit.')
        while b'\n\n' in pending:
            event, pending = pending.split(b'\n\n', 1)
            data = b'\n'.join(line[5:].lstrip() for line in event.split(b'\n') if line.startswith(b'data:'))
            if not data:
                continue
            if data == b'[DONE]':
                if finish is None:
                    raise ValueError('External stream omitted its finish reason.')
                yield {'finish_reason': finish, 'usage': usage, 'elapsed_seconds': time.monotonic() - started, 'provider_model': reported_model}
                return
            item = json.loads(data)
            if not isinstance(item, dict) or 'error' in item:
                raise ValueError('External provider returned an error.')
            if item.get('model') is not None:
                name = item['model']
                if not isinstance(name, str) or not 1 <= len(name) <= 200 or reported_model is not None and name != reported_model:
                    raise ValueError('External stream changed its reported model identity.')
                reported_model = name
            if item.get('usage') is not None:
                supplied = item['usage']
                keys = ('prompt_tokens', 'completion_tokens', 'total_tokens')
                if (not isinstance(supplied, dict) or any(type(supplied.get(k)) is not int or not 0 <= supplied[k] <= 10000000 for k in keys)
                        or exact_usage and supplied['prompt_tokens'] + supplied['completion_tokens'] != supplied['total_tokens']):
                    raise ValueError('Invalid provider token usage.')
                usage = {**{k: supplied[k] for k in keys}, 'total_tokens': supplied['prompt_tokens'] + supplied['completion_tokens']}
            choices = item.get('choices') or []  # usage and keep-alive events may leave it out
            if not isinstance(choices, list) or len(choices) > 1:
                raise ValueError('Expected one external completion.')
            if choices:
                choice = choices[0]
                delta = choice.get('delta') or {}
                # Providers add their own fields (refusal, reasoning, annotations): only the answer's text is used.
                if not isinstance(delta, dict) or delta.get('tool_calls') or delta.get('function_call'):
                    raise ValueError('Only text completions are supported.')
                text = delta.get('content')
                if text is not None:
                    if not isinstance(text, str) or text and finish is not None:
                        raise ValueError('Invalid external text output.')
                    output_size += len(text)
                    if output_size > 32000:
                        raise ValueError('External output exceeds the text limit.')
                    if text:
                        yield {'text': text}
                reason = choice.get('finish_reason')
                if reason is not None:
                    if finish is not None or reason not in ('stop', 'length'):
                        raise ValueError('Unsupported external finish reason.')
                    finish = reason
