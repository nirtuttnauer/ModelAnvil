"""Bounded CPU llama.cpp inference without Python object or disk caches."""
from __future__ import annotations

import gc
import json
import os
import secrets
import time
from pathlib import Path
from urllib.parse import urlsplit

MAX_WEIGHT_BYTES = 1024**3


_SCALARS = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}
_MAX_STRING = 16 * 1024**2


def _header_fields(path, wanted):
    """Values of the wanted GGUF metadata keys, read without loading tensors or vocabularies.

    The pinned gguf.GGUFReader maps every tensor and decodes every vocabulary string in Python, which took
    about 1.2 s of each 1.5 s model load for a 49k-token vocabulary. This reader walks the key/value section
    and seeks past values it does not need. The file was structurally validated at import and is hash-checked
    before every load; the bounds below still refuse a malformed header instead of reading past it.
    """
    import struct
    found = {}
    with open(path, 'rb') as stream:
        size = os.fstat(stream.fileno()).st_size

        def read(count):
            data = stream.read(count)
            if len(data) != count:
                raise ValueError('truncated')
            return data

        def string():
            length = struct.unpack(endian + 'Q', read(8))[0]
            if length > _MAX_STRING or stream.tell() + length > size:
                raise ValueError('string bound')
            return read(length)

        def skip(kind, count=1):
            if kind in _SCALARS:
                width = struct.calcsize(_SCALARS[kind]) * count
                if stream.tell() + width > size:
                    raise ValueError('value bound')
                stream.seek(width, 1)
            elif kind == 8:
                for _ in range(count):
                    length = struct.unpack(endian + 'Q', read(8))[0]
                    if stream.tell() + length > size:
                        raise ValueError('string bound')
                    stream.seek(length, 1)
            elif kind == 9 and count == 1:
                inner, length = struct.unpack(endian + 'IQ', read(12))
                if inner == 9 or length > size:
                    raise ValueError('array bound')
                skip(inner, length)
            else:
                raise ValueError('value type')

        if read(4) != b'GGUF':
            raise ValueError('magic')
        endian = '<' if int.from_bytes(read(4), 'little') in (2, 3) else '>'
        stream.seek(8)
        _tensors, fields = struct.unpack(endian + 'QQ', read(16))
        if not 1 <= fields <= 100000:
            raise ValueError('field count')
        for _ in range(fields):
            key = string().decode('utf-8')
            kind = struct.unpack(endian + 'I', read(4))[0]
            if key in wanted and kind in _SCALARS:
                found[key] = struct.unpack(endian + _SCALARS[kind], read(struct.calcsize(_SCALARS[kind])))[0]
            elif key in wanted and kind == 8:
                found[key] = string().decode('utf-8')
            else:
                skip(kind)
            if len(found) == len(wanted):
                break
    return found


def read_metadata(path):
    """Bounded GGUF header facts shared by the CPU and Vulkan sessions."""
    try:
        fields = _header_fields(path, {'general.architecture'})
        architecture = fields['general.architecture']
        fields = _header_fields(path, {f'{architecture}.context_length', 'general.file_type', 'tokenizer.chat_template'}
                                | {'general.architecture'})
        context = fields.get(f'{architecture}.context_length', 2048)
        file_type = fields.get('general.file_type')
        has_chat_template = bool(fields.get('tokenizer.chat_template'))
    except (KeyError, TypeError, ValueError, OverflowError, UnicodeDecodeError, OSError):
        raise ValueError('GGUF model metadata is invalid or unsupported.') from None
    if type(context) is not int or context < 1:
        raise ValueError('GGUF model has an invalid context limit.')
    return {'architecture': architecture, 'context_limit': min(context, 2048), 'file_type': file_type,
            'has_chat_template': has_chat_template}


class GGUFSession:
    def __init__(self, path):
        path = Path(path)
        if not 0 < path.stat().st_size <= MAX_WEIGHT_BYTES:
            raise ValueError('CPU GGUF weights must fit within the verified 1 GiB limit.')
        try:
            import gguf  # noqa: F401
            import requests
            import xllamacpp
        except ImportError:
            raise ValueError('Install requirements.inference.txt for CPU GGUF inference.') from None
        metadata = read_metadata(path)
        self.has_chat_template, self.context_limit = metadata['has_chat_template'], metadata['context_limit']
        params = xllamacpp.CommonParams()
        params.model.path = str(path)
        params.n_ctx = self.context_limit
        params.n_parallel = 1
        params.n_predict = 256
        params.n_gpu_layers = 0
        params.no_op_offload = True
        params.no_kv_offload = True
        params.cpuparams.n_threads = 1
        params.cpuparams_batch.n_threads = 1
        params.ctx_shift = False
        params.warmup = False
        params.cache_prompt = False
        params.cache_idle_slots = False
        params.cache_ram_mib = 0
        params.path_prompt_cache = ''
        params.slot_save_path = ''
        params.hostnames = ['127.0.0.1']
        params.port = 0
        params.endpoint_props = False
        params.endpoint_slots = True
        params.endpoint_metrics = True
        params.api_keys = [secrets.token_urlsafe(32)]
        try:
            self.server = xllamacpp.Server(params)
        except RuntimeError:
            raise ValueError('GGUF runtime could not load the verified model.') from None
        self.base_url = self.server.listening_address
        address = urlsplit(self.base_url)
        if address.scheme != 'http' or address.hostname != '127.0.0.1' or not address.port:
            self.close()
            raise ValueError('GGUF runtime did not bind to a private loopback port.')
        self.http = requests.Session()
        self.http.trust_env = False
        self.http.headers['Authorization'] = 'Bearer ' + params.api_keys[0]

    def close(self):
        if getattr(self, 'http', None) is not None:
            self.http.close()
            self.http = None
        self.server = None
        gc.collect()

    def _request(self, path, body=None, *, stream=False):
        import requests
        try:
            response = self.http.request('GET' if body is None else 'POST', self.base_url + path,
                                         json=body, stream=stream, timeout=(5, 30), allow_redirects=False)
            if response.status_code != 200:
                response.close()
                raise ValueError('GGUF runtime rejected the request; check model inputs and context.')
            return response
        except requests.RequestException:
            raise ValueError('GGUF runtime is unavailable or exceeded its bounded response time.') from None

    def _json(self, path, body=None):
        with self._request(path, body) as response:
            return response.json()

    def _generated_tokens(self):
        with self._request('/metrics') as response:
            for line in response.text.splitlines():
                if line.startswith('llamacpp:tokens_predicted_total '):
                    value = float(line.split()[1])
                    if value >= 0 and value.is_integer():
                        return int(value)
        raise ValueError('GGUF runtime did not report measured token usage.')

    def _wait_idle(self):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if not any(slot['is_processing'] for slot in self._json('/slots')):
                return
            time.sleep(0.01)
        raise ValueError('GGUF generation did not stop within its cancellation limit.')

    def generate(self, messages, *, max_tokens, temperature, seed, prompt_format, cancelled, started, measurement=None):
        from modelanvil.runners.inference import rendered_prompt
        chat = prompt_format == 'model' and self.has_chat_template
        prompt = (self._json('/apply-template', {'messages': messages})['prompt'] if chat
                  else rendered_prompt(None, messages, 'plain' if prompt_format == 'model' else prompt_format))
        tokens = self._json('/tokenize', {'content': prompt, 'add_special': True, 'parse_special': True})['tokens']
        if not tokens or len(tokens) + max_tokens > self.context_limit:
            raise ValueError(f'GGUF prompt and output must fit within {self.context_limit} tokens; shorten the conversation.')
        before = self._generated_tokens()
        def observe():
            count = self._generated_tokens() - before
            if count < 0 or count > max_tokens:
                raise ValueError('GGUF runtime returned inconsistent measured usage.')
            if measurement is not None:
                measurement.update(usage={'prompt_tokens': len(tokens), 'completion_tokens': count,
                    'total_tokens': len(tokens) + count}, elapsed_seconds=time.monotonic() - started)
            return count
        finish, count = 'length', None
        if cancelled():
            finish = 'cancelled'
        else:
            body = {'messages': messages} if chat else {'prompt': prompt}
            body.update(max_tokens=max_tokens, temperature=temperature, seed=seed, stream=True,
                        stream_options={'include_usage': True}, cache_prompt=False)
            path = '/v1/chat/completions' if chat else '/v1/completions'
            try:
                with self._request(path, body, stream=True) as response:
                    for line in response.iter_lines(chunk_size=1):
                        if cancelled():
                            finish = 'cancelled'
                            break
                        if not line.startswith(b'data: ') or line == b'data: [DONE]':
                            continue
                        part = json.loads(line[6:])
                        if part.get('error'):
                            raise ValueError('GGUF generation failed in the native runtime.')
                        for choice in part.get('choices', []):
                            text = choice.get('delta', {}).get('content') if chat else choice.get('text')
                            finish = choice.get('finish_reason') or finish
                            if text:
                                yield {'text': text}
            finally:
                # Closing the HTTP stream cancels native work; account for tokens already computed.
                self._wait_idle()
                if measurement is not None:
                    count = observe()
        if count is None:
            count = observe()
        yield {'finish_reason': finish, 'elapsed_seconds': time.monotonic() - started,
               'usage': {'prompt_tokens': len(tokens), 'completion_tokens': count,
                         'total_tokens': len(tokens) + count}}
