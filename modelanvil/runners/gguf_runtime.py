"""Bounded CPU llama.cpp inference without Python object or disk caches."""
from __future__ import annotations

import gc
import json
import secrets
import time
from pathlib import Path
from urllib.parse import urlsplit

MAX_WEIGHT_BYTES = 1024**3
# Engine knobs the inference benchmark (scripts/inference_bench) may vary. Defaults are the shipped settings.
DEFAULT_TUNING = {'threads': 1, 'threads_batch': 1, 'cache_prompt': False, 'flash_attn': 'auto',
                  'n_batch': 2048, 'n_ubatch': 512, 'n_parallel': 1}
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
    if type(value['cache_prompt']) is not bool or value['flash_attn'] not in _FLASH:
        raise ValueError('Invalid GGUF cache or flash-attention option.')
    return value


def read_metadata(path):
    """Bounded GGUF header facts shared by the CPU and Vulkan sessions."""
    import gguf
    try:
        reader = gguf.GGUFReader(str(path))
        architecture = reader.fields['general.architecture'].contents()
        context = reader.fields.get(f'{architecture}.context_length')
        context = context.contents() if context else 2048
        file_type = reader.fields.get('general.file_type')
        file_type = file_type.contents() if file_type else None
        has_chat_template = bool(reader.fields.get('tokenizer.chat_template'))
    except (KeyError, TypeError, ValueError, OverflowError):
        raise ValueError('GGUF model metadata is invalid or unsupported.') from None
    if type(context) is not int or context < 1:
        raise ValueError('GGUF model has an invalid context limit.')
    del reader
    return {'architecture': architecture, 'context_limit': min(context, 2048), 'file_type': file_type,
            'has_chat_template': has_chat_template}


class GGUFSession:
    def __init__(self, path, *, tuning=None):
        path = Path(path)
        self.tuning = resolve_tuning(tuning)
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
        # Each slot gets the full context; slots decode together in one batch (continuous batching).
        params.n_parallel = self.tuning['n_parallel']
        params.n_ctx = self.context_limit * params.n_parallel
        params.kv_unified = False
        params.n_predict = 256
        params.n_gpu_layers = 0
        params.no_op_offload = True
        params.no_kv_offload = True
        params.cpuparams.n_threads = -1 if self.tuning['threads'] == 'auto' else self.tuning['threads']
        params.cpuparams_batch.n_threads = -1 if self.tuning['threads_batch'] == 'auto' else self.tuning['threads_batch']
        params.n_batch, params.n_ubatch = self.tuning['n_batch'], self.tuning['n_ubatch']
        params.flash_attn_type = _FLASH[self.tuning['flash_attn']]
        params.ctx_shift = False
        params.warmup = False
        params.cache_prompt = self.tuning['cache_prompt']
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
