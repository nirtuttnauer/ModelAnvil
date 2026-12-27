"""Bounded in-process llama.cpp inference (CPU, Apple GPU) without Python object or disk caches."""
from __future__ import annotations

import gc
import json
import os
import secrets
import time
from pathlib import Path
from urllib.parse import urlsplit

from modelanvil import experiments

MAX_WEIGHT_BYTES = 1024**3
# Engine knobs the inference benchmark (scripts/inference_bench) may vary. Defaults are the shipped settings.
# 'auto' threads let llama.cpp use every physical (performance) core: about 3x the decode speed of one thread
# on the benchmark (docs/engineering/inference-benchmark). The CPU device lease keeps it to one job at a time.
DEFAULT_TUNING = {'threads': 'auto', 'threads_batch': 'auto', 'cache_prompt': False, 'flash_attn': 'auto',
                  'n_batch': 2048, 'n_ubatch': 512, 'n_parallel': 1, 'cache_ram_mib': 0}
_FLASH = {'auto': -1, 'off': 0, 'on': 1}


def resolve_tuning(tuning=None):
    """Validated engine settings; unknown knobs or out-of-range values are refused, never ignored."""
    value = {**DEFAULT_TUNING, **(tuning or {})}
    if set(value) != set(DEFAULT_TUNING):
        raise ValueError('Unknown GGUF tuning option.')
    for name in ('threads', 'threads_batch'):
        # 'auto' leaves llama.cpp's own choice: physical (performance) cores, not hyperthreads.
        if value[name] != 'auto' and (type(value[name]) is not int or not 1 <= value[name] <= 256):
            raise ValueError("GGUF thread counts must be 1-256 or 'auto'.")
    if type(value['n_parallel']) is not int or not 1 <= value['n_parallel'] <= 8:
        raise ValueError('GGUF parallel slots must be 1-8.')
    for name in ('n_batch', 'n_ubatch'):
        if type(value[name]) is not int or not 1 <= value[name] <= 8192:
            raise ValueError('GGUF batch sizes must be 1-8192.')
    if type(value['cache_ram_mib']) is not int or not 0 <= value['cache_ram_mib'] <= 4096:
        raise ValueError('GGUF prompt cache RAM must be 0-4096 MiB.')
    if type(value['cache_prompt']) is not bool or value['flash_attn'] not in _FLASH:
        raise ValueError('Invalid GGUF cache or flash-attention option.')
    return value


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


# ggml backend device types (ggml_backend_dev_type) that are GPUs.
_GPU_TYPES = {1, 2}
EXPERIMENTAL_GPU_FLAG = experiments.variable('GGUF_GPU')


def gpu_backends(device_info=None, environ=None):
    """App device selector -> llama.cpp backend name for each GPU the in-process engine can use.

    Apple GPUs (Metal) are qualified and on by default: offloading every layer is about 9x faster on prompts
    than the CPU on an M5 Pro (docs/engineering/inference-benchmark). CUDA builds (`make engine-native` with
    XLLAMACPP_BUILD_CUDA=1) stay behind MODELANVIL_EXPERIMENTAL_GGUF_GPU=1 until benchmarked on real hardware.
    Vulkan keeps its own pinned, qualified server (vulkan_runtime), so the engine's Vulkan devices are skipped.
    """
    if device_info is None:
        try:
            import xllamacpp
            device_info = xllamacpp.get_device_info()
        except (ImportError, AttributeError, RuntimeError):
            return {}
    experimental = experiments.enabled('GGUF_GPU', os.environ if environ is None else environ)
    found = {}
    for device in device_info or []:
        name = str(device.get('name', ''))
        if device.get('type') not in _GPU_TYPES:
            continue
        if name.startswith('MTL') and 'mps:0' not in found:
            found['mps:0'] = 'metal'
        elif experimental and name.startswith('CUDA') and name[4:].isdigit():
            found[f'cuda:{int(name[4:])}'] = 'cuda'
    return found


class GGUFSession:
    def __init__(self, path, *, tuning=None, device='cpu'):
        path = Path(path)
        self.tuning = resolve_tuning(tuning)
        self.device = device
        backend = None
        if device != 'cpu':
            backend = gpu_backends().get(device)
            if backend is None:
                raise ValueError(f'GGUF runtime has no usable GPU for {device}.')
        if not 0 < path.stat().st_size <= MAX_WEIGHT_BYTES:
            raise ValueError('GGUF weights must fit within the verified 1 GiB limit.')
        try:
            import gguf  # noqa: F401
            import requests
            import xllamacpp
        except ImportError:
            raise ValueError('Install requirements.inference.txt for CPU GGUF inference.') from None
        from modelanvil.runners import gguf_engine_build
        gguf_engine_build.warn_once()
        metadata = read_metadata(path)
        self.has_chat_template, self.context_limit = metadata['has_chat_template'], metadata['context_limit']
        params = xllamacpp.CommonParams()
        params.model.path = str(path)
        # Each slot gets the full context; slots decode together in one batch (continuous batching).
        params.n_parallel = self.tuning['n_parallel']
        params.n_ctx = self.context_limit * params.n_parallel
        params.kv_unified = False
        params.n_predict = 256
        if backend is None:
            params.n_gpu_layers = 0
            params.no_op_offload = True
            params.no_kv_offload = True
            self.evidence = {'backend': 'llama.cpp-cpu', 'gpu_execution': False, 'gpu_layers': 0}
        else:
            # Every layer, the KV cache and the batch ops run on the GPU; partial offload measured no faster
            # than the CPU on Apple silicon (experiments/fast-inference, idea 58).
            params.n_gpu_layers = 999
            params.no_op_offload = False
            params.no_kv_offload = False
            self.evidence = {'backend': f'llama.cpp-{backend}', 'gpu_execution': True, 'gpu_layers': 'all',
                             'kv_offload': True, 'experimental': backend != 'metal'}
        params.cpuparams.n_threads = -1 if self.tuning['threads'] == 'auto' else self.tuning['threads']
        params.cpuparams_batch.n_threads = -1 if self.tuning['threads_batch'] == 'auto' else self.tuning['threads_batch']
        params.n_batch, params.n_ubatch = self.tuning['n_batch'], self.tuning['n_ubatch']
        params.flash_attn_type = _FLASH[self.tuning['flash_attn']]
        params.ctx_shift = False
        params.warmup = False
        params.cache_prompt = self.tuning['cache_prompt']
        params.cache_idle_slots = False
        # Saved prompt states (KV) in RAM, so switching between chats on a warm model restores each chat's
        # history instead of re-reading it. The session is scoped to one tenant and project (keep-alive key).
        params.cache_ram_mib = self.tuning['cache_ram_mib']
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

    def _request(self, path, body=None, *, stream=False, timeout=(5, 30)):
        import requests
        method = 'GET' if body is None else 'POST'
        for attempt in (0, 1):
            try:
                response = self.http.request(method, self.base_url + path, json=body, stream=stream,
                                             timeout=timeout, allow_redirects=False)
                break
            except requests.ConnectionError:
                # The server may drop an idle keep-alive connection right after a stream ends; a read-only
                # GET (slots, metrics) is safe to send again on a fresh connection.
                if method != 'GET' or attempt:
                    raise ValueError('GGUF runtime is unavailable or exceeded its bounded response time.') from None
            except requests.RequestException:
                raise ValueError('GGUF runtime is unavailable or exceeded its bounded response time.') from None
        if response.status_code != 200:
            response.close()
            raise ValueError('GGUF runtime rejected the request; check model inputs and context.')
        return response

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

    def next_token_logprobs(self, messages, top=10):
        """Top next-token log-probabilities after the chat-templated prompt (benchmark fidelity checks)."""
        prompt = self._json('/apply-template', {'messages': messages})['prompt']
        body = {'prompt': prompt, 'n_predict': 1, 'n_probs': top, 'temperature': 0, 'cache_prompt': False}
        probs = self._json('/completion', body)['completion_probabilities'][0]['top_logprobs']
        return [[item['id'], item['logprob']] for item in probs]

    def complete_many(self, conversations, *, max_tokens, temperature, seed, prompt_format, cancelled):
        """Greedy-or-sampled replies for many independent conversations, decoded together across the engine's
        parallel slots: one pass over the weights serves every active slot. Returns texts in input order, or
        None once cancelled (requests already running finish within max_tokens)."""
        from concurrent.futures import ThreadPoolExecutor
        from modelanvil.runners.inference import rendered_prompt
        if type(max_tokens) is not int or not 1 <= max_tokens <= 256:
            raise ValueError('Generate 1-256 tokens.')
        chat = prompt_format == 'model' and self.has_chat_template

        def one(messages):
            if cancelled():
                return None
            prompt = (self._json('/apply-template', {'messages': messages})['prompt'] if chat
                      else rendered_prompt(None, messages, 'plain' if prompt_format == 'model' else prompt_format))
            tokens = self._json('/tokenize', {'content': prompt, 'add_special': True, 'parse_special': True})['tokens']
            if not tokens or len(tokens) + max_tokens > self.context_limit:
                raise ValueError(f'GGUF prompt and output must fit within {self.context_limit} tokens; shorten the conversation.')
            body = {'messages': messages} if chat else {'prompt': prompt}
            body.update(max_tokens=max_tokens, temperature=temperature, seed=seed, stream=False, cache_prompt=False)
            path = '/v1/chat/completions' if chat else '/v1/completions'
            with self._request(path, body, timeout=(5, 300)) as response:
                choice = response.json()['choices'][0]
            return (choice['message']['content'] if chat else choice['text']) or ''

        with ThreadPoolExecutor(max_workers=self.tuning['n_parallel']) as pool:
            outputs = list(pool.map(one, conversations))
        return None if any(output is None for output in outputs) else outputs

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
                        stream_options={'include_usage': True},
                        cache_prompt=getattr(self, 'tuning', DEFAULT_TUNING)['cache_prompt'])
            path = '/v1/chat/completions' if chat else '/v1/completions'
            try:
                with self._request(path, body, stream=True) as response:
                    # chunk_size=None reads each HTTP chunk as it arrives (one SSE event per token). The old
                    # chunk_size=1 read the stream a byte at a time: ~400 us of Python per token, on a core
                    # the decode threads need (13-20% slower decode on a 4-core CPU).
                    for line in response.iter_lines(chunk_size=None):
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
