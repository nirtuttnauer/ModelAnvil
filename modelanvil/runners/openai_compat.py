"""Accept the request shapes that common OpenAI-compatible apps send.

Editors and chat apps (Continue, Aider, OpenCode, Open WebUI, the OpenAI SDKs)
send fields that ModelAnvil's local runtimes do not implement. A field is
accepted only when its value cannot change the result (for example ``n: 1`` or
``top_p: 1``); any other value is still refused, so a client never gets an
answer produced under settings it did not ask for. Every adjustment is listed
so the API can report it in a response header.
"""
from __future__ import annotations

from typing import Any

MAX_TOKENS = 256

# Field -> values that leave the result unchanged.
NEUTRAL = {
    'n': (1,),
    'top_p': (1, 1.0),
    'presence_penalty': (0, 0.0),
    'frequency_penalty': (0, 0.0),
    'logprobs': (False,),
    'parallel_tool_calls': (True, False),
}
IGNORED = ('user', 'metadata', 'store')


def _text_content(content: Any) -> Any:
    """Join OpenAI text parts; anything else is left for normal validation to refuse."""
    if not isinstance(content, list):
        return content
    texts = []
    for part in content:
        if not isinstance(part, dict) or part.get('type') != 'text' or not isinstance(part.get('text'), str):
            raise ValueError('Only text content parts are supported here; send images through the vision chat.')
        texts.append(part['text'])
    return '\n'.join(texts)


def normalize(data: Any) -> tuple[Any, list[str]]:
    """Return a request body the strict completion serializer accepts, plus the notes to report."""
    if not isinstance(data, dict):
        return data, []
    body = dict(data)
    notes: list[str] = []
    for field in IGNORED:
        if field in body:
            body.pop(field)
            notes.append(f'{field} ignored')
    for field, neutral in NEUTRAL.items():
        if field not in body:
            continue
        value = body.pop(field)
        if value is not None and (type(value) is bool) != (type(neutral[0]) is bool) or value is not None and value not in neutral:
            raise ValueError(f'{field}={value!r} is not supported by local runtimes; omit it or use {neutral[0]!r}.')
    if 'stop' in body:
        stop = body.pop('stop')
        if stop not in (None, [], ''):
            raise ValueError('Stop sequences are not supported by local runtimes; omit stop.')
    if 'response_format' in body:
        value = body.pop('response_format')
        if value not in (None, {'type': 'text'}):
            raise ValueError('Only text responses are supported; omit response_format.')
    if 'max_completion_tokens' in body:
        alias = body.pop('max_completion_tokens')
        if 'max_tokens' in body and body['max_tokens'] != alias:
            raise ValueError('Send max_tokens or max_completion_tokens, not two different limits.')
        body['max_tokens'] = alias
    if body.get('max_tokens') is None:
        body.pop('max_tokens', None)
    elif type(body['max_tokens']) is int and body['max_tokens'] > MAX_TOKENS:
        notes.append(f'max_tokens {body["max_tokens"]} lowered to {MAX_TOKENS}')
        body['max_tokens'] = MAX_TOKENS
    messages = body.get('messages')
    if isinstance(messages, list):
        cleaned = []
        for message in messages:
            if isinstance(message, dict):
                message = dict(message)
                if message.get('role') == 'developer':
                    message['role'] = 'system'
                if message.get('name') is not None or 'name' in message:
                    message.pop('name')
                message['content'] = _text_content(message.get('content'))
            cleaned.append(message)
        body['messages'] = cleaned
    return body, notes
