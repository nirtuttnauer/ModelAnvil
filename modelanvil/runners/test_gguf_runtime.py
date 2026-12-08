"""GGUF admission and accounting regressions; native execution is a separate bounded check."""
import importlib.util
import os
import tempfile
from unittest import skipUnless, TestCase
from unittest.mock import Mock

from django.test import tag

from modelanvil.runners.gguf_runtime import DEFAULT_TUNING, GGUFSession, gpu_backends, resolve_tuning


class GGUFGuards(TestCase):
    def test_gpu_backends_map_metal_by_default_and_cuda_only_when_flagged(self):
        devices = [{'name': 'MTL0', 'type': 1}, {'name': 'BLAS', 'type': 3}, {'name': 'CPU', 'type': 0},
                   {'name': 'CUDA0', 'type': 1}, {'name': 'CUDA1', 'type': 1}, {'name': 'Vulkan0', 'type': 1}]
        self.assertEqual(gpu_backends(devices, environ={}), {'mps:0': 'metal'})
        self.assertEqual(gpu_backends(devices, environ={'MODELANVIL_EXPERIMENTAL_GGUF_GPU': '1'}),
                         {'mps:0': 'metal', 'cuda:0': 'cuda', 'cuda:1': 'cuda'})
        self.assertEqual(gpu_backends([{'name': 'CPU', 'type': 0}], environ={}), {})

    def test_unavailable_gpu_is_refused_before_loading(self):
        with tempfile.NamedTemporaryFile() as weights:
            weights.write(b'x')
            weights.flush()
            with self.assertRaisesRegex(ValueError, 'no usable GPU for cuda:0'):
                GGUFSession(weights.name, device='cuda:0')

    def test_oversize_weights_are_refused_before_optional_runtime_loading(self):
        with tempfile.NamedTemporaryFile() as weights:
            weights.truncate(1024**3 + 1)
            with self.assertRaisesRegex(ValueError, '1 GiB limit'):
                GGUFSession(weights.name)

    def test_tuning_defaults_and_validation(self):
        self.assertEqual(resolve_tuning(), DEFAULT_TUNING)
        self.assertEqual(resolve_tuning({'threads': 4})['threads'], 4)
        self.assertEqual(DEFAULT_TUNING['threads'], 'auto')
        for bad in ({'n_parallel': 9}, {'threads': 0}, {'threads': '4'}, {'n_batch': 10**6}, {'cache_prompt': 1},
                    {'flash_attn': 'maybe'}, {'surprise': True}, {'cache_ram_mib': -1}, {'cache_ram_mib': 10**5}):
            with self.assertRaises(ValueError):
                resolve_tuning(bad)

    @skipUnless(importlib.util.find_spec('requests'), 'requests ships with requirements.inference.txt')
    def test_read_only_requests_retry_once_after_a_dropped_keep_alive_connection(self):
        import requests
        session = self.session()
        session.base_url = 'http://127.0.0.1:1'
        ok = Mock(status_code=200)
        session.http = Mock()
        session.http.request.side_effect = [requests.ConnectionError('closed'), ok]
        self.assertIs(session._request('/slots'), ok)
        session.http.request.side_effect = [requests.ConnectionError('closed'), requests.ConnectionError('closed')]
        with self.assertRaisesRegex(ValueError, 'unavailable'):
            session._request('/slots')
        session.http.request.side_effect = [requests.ConnectionError('closed'), ok]
        with self.assertRaisesRegex(ValueError, 'unavailable'):
            session._request('/v1/completions', {'prompt': 'x'})  # generation is never sent twice

    def test_complete_many_returns_replies_in_input_order_across_slots(self):
        session = self.session()
        session.tuning = resolve_tuning({'n_parallel': 3})
        session._json = Mock(return_value={'tokens': [1, 2]})

        def request(path, body, timeout=None):
            response = Mock()
            response.__enter__ = Mock(return_value=response)
            response.__exit__ = Mock(return_value=False)
            response.json.return_value = {'choices': [{'text': body['prompt'].upper()}]}
            return response
        session._request = Mock(side_effect=request)
        conversations = [[{'role': 'user', 'content': f'case {i}'}] for i in range(5)]
        kwargs = dict(max_tokens=8, temperature=0, seed=42, prompt_format='plain')
        self.assertEqual(session.complete_many(conversations, cancelled=lambda: False, **kwargs),
                         [f'CASE {i}' for i in range(5)])
        self.assertIsNone(session.complete_many(conversations, cancelled=lambda: True, **kwargs))
        session._json = Mock(return_value={'tokens': list(range(2045))})
        with self.assertRaisesRegex(ValueError, 'prompt and output'):
            session.complete_many(conversations, cancelled=lambda: False, **kwargs)
        with self.assertRaises(ValueError):
            session.complete_many(conversations, cancelled=lambda: False, **{**kwargs, 'max_tokens': 999})

    def session(self):
        session = GGUFSession.__new__(GGUFSession)
        session.context_limit = 2048
        session.has_chat_template = False
        return session

    def generate(self, session, **kwargs):
        return session.generate([{'role': 'user', 'content': 'A question'}], max_tokens=8,
            temperature=0, seed=42, prompt_format='plain', started=0, **kwargs)

    def test_output_reservation_refuses_overflow_before_native_generation(self):
        session = self.session()
        session._json = Mock(return_value={'tokens': list(range(2045))})
        session._generated_tokens = Mock()
        session._request = Mock()
        with self.assertRaisesRegex(ValueError, 'prompt and output'):
            list(self.generate(session, cancelled=lambda: False))
        session._generated_tokens.assert_not_called()
        session._request.assert_not_called()

    def test_already_cancelled_request_does_not_start_native_generation(self):
        session = self.session()
        session._json = Mock(return_value={'tokens': [1, 2]})
        session._generated_tokens = Mock(side_effect=[12, 12])
        session._request = Mock()
        result = list(self.generate(session, cancelled=lambda: True))
        self.assertEqual(result[-1]['usage']['completion_tokens'], 0)
        self.assertEqual(result[-1]['finish_reason'], 'cancelled')
        session._request.assert_not_called()

    def test_cancellation_accounts_for_native_tokens_beyond_delivered_text(self):
        session = self.session()
        session._json = Mock(return_value={'tokens': [1, 2]})
        session._generated_tokens = Mock(side_effect=[10, 13])
        response = Mock()
        response.__enter__ = Mock(return_value=response)
        response.__exit__ = Mock(return_value=False)
        response.iter_lines.return_value = iter([
            b'data: {"choices":[{"text":"one"}]}',
            b'data: {"choices":[{"text":"not delivered"}]}',
        ])
        session._request = Mock(return_value=response)
        session._wait_idle = Mock()
        stopped = [False]
        iterator = self.generate(session, cancelled=lambda: stopped[0])
        self.assertEqual(next(iterator), {'text': 'one'})
        stopped[0] = True
        result = list(iterator)
        self.assertEqual(result[-1]['usage'], {'prompt_tokens': 2, 'completion_tokens': 3, 'total_tokens': 5})
        self.assertEqual(result[-1]['finish_reason'], 'cancelled')
        session._wait_idle.assert_called_once()
        response.__exit__.assert_called_once()
        # Whole HTTP chunks (one SSE event per token), never a byte-at-a-time read of the stream.
        response.iter_lines.assert_called_once_with(chunk_size=None)

    def test_generator_disconnect_closes_stream_and_waits_for_native_work(self):
        session = self.session()
        session._json = Mock(return_value={'tokens': [1, 2]})
        session._generated_tokens = Mock(return_value=0)
        response = Mock()
        response.__enter__ = Mock(return_value=response)
        response.__exit__ = Mock(return_value=False)
        response.iter_lines.return_value = iter([b'data: {"choices":[{"text":"first"}]}'])
        session._request = Mock(return_value=response)
        session._wait_idle = Mock()
        iterator = self.generate(session, cancelled=lambda: False)
        next(iterator)
        iterator.close()
        response.__exit__.assert_called_once()
        session._wait_idle.assert_called_once()

    def test_disconnect_retains_native_computed_usage_for_the_request_ledger(self):
        session = self.session()
        session._json = Mock(return_value={'tokens': [1, 2]})
        session._generated_tokens = Mock(side_effect=[10, 13])
        response = Mock()
        response.__enter__ = Mock(return_value=response); response.__exit__ = Mock(return_value=False)
        response.iter_lines.return_value = iter([b'data: {"choices":[{"text":"first"}]}'])
        session._request = Mock(return_value=response); session._wait_idle = Mock()
        measured = {}
        iterator = self.generate(session, cancelled=lambda: False, measurement=measured)
        next(iterator); iterator.close()
        self.assertEqual(measured['usage'], {'prompt_tokens': 2, 'completion_tokens': 3, 'total_tokens': 5})

    def test_unknown_or_invalid_native_usage_is_refused(self):
        for value in ('-1', 'nan', '1.5', 'inf', None):
            with self.subTest(value=value):
                session = self.session()
                response = Mock()
                response.__enter__ = Mock(return_value=response)
                response.__exit__ = Mock(return_value=False)
                response.text = '' if value is None else 'llamacpp:tokens_predicted_total ' + value
                session._request = Mock(return_value=response)
                with self.assertRaisesRegex(ValueError, 'measured token usage'):
                    session._generated_tokens()


# Collected only when the pinned local GGUF fixture is set. A missing fixture
# is not a runtime skip; the documented command runs this test with that path.
_GGUF_FIXTURE = os.environ.get('MODELANVIL_GGUF_TEST_MODEL')


@tag('gguf')
class GGUFNative(TestCase if _GGUF_FIXTURE else object):
    def test_actual_cpu_generation_cancellation_and_unload(self):
        import requests
        from modelanvil.runners.inference import generate
        model = GGUFSession(os.environ['MODELANVIL_GGUF_TEST_MODEL'])
        address = model.base_url
        session = {'format': 'gguf', 'model': model, 'device': 'cpu'}
        messages = [{'role': 'user', 'content': 'What is 2 + 2?'}]
        try:
            first = list(generate(session, messages, max_tokens=8))
            second = list(generate(session, messages, max_tokens=8))
            self.assertTrue(''.join(p.get('text', '') for p in first))
            self.assertEqual(''.join(p.get('text', '') for p in first),
                             ''.join(p.get('text', '') for p in second))
            self.assertGreater(first[-1]['usage']['completion_tokens'], 0)
            self.assertLessEqual(first[-1]['usage']['completion_tokens'], 8)
            stopped = [False]
            parts = []
            for part in generate(session, messages, max_tokens=64, cancelled=lambda: stopped[0]):
                parts.append(part)
                if 'text' in part:
                    stopped[0] = True
            self.assertEqual(parts[-1]['finish_reason'], 'cancelled')
            self.assertLess(parts[-1]['usage']['completion_tokens'], 64)
            with self.assertRaisesRegex(ValueError, 'prompt and output'):
                list(generate(session, [{'role': 'user', 'content': 'word ' * 2200}], max_tokens=8))
            iterator = generate(session, messages, max_tokens=64)
            next(iterator)
            iterator.close()
            self.assertFalse(model._json('/slots')[0]['is_processing'])
            response = requests.post(address + '/v1/completions',
                                     json={'prompt': 'hello', 'max_tokens': 8}, timeout=5)
            self.assertEqual(response.status_code, 401)
        finally:
            model.close()
        with self.assertRaises(requests.ConnectionError):
            requests.get(address + '/health', timeout=2)


@skipUnless(importlib.util.find_spec('gguf') and importlib.util.find_spec('numpy'), 'GGUF writer is not installed')
class GGUFMetadata(TestCase):
    def write(self, directory, *, template=None, context=4096, vocabulary=3000):
        import gguf
        import numpy as np
        path = os.path.join(directory, f'model-{template is not None}-{context}.gguf')
        writer = gguf.GGUFWriter(path, 'llama')
        writer.add_context_length(context)
        writer.add_file_type(7)
        writer.add_token_list([f't{i}' for i in range(vocabulary)])
        writer.add_token_scores([0.0] * vocabulary)
        if template is not None:
            writer.add_chat_template(template)
        writer.add_tensor('token_embd.weight', np.zeros((vocabulary, 4), dtype=np.float16))
        writer.write_header_to_file(); writer.write_kv_data_to_file(); writer.write_tensors_to_file(); writer.close()
        return path

    def test_matches_the_full_gguf_reader_without_loading_tensors(self):
        import gguf
        from modelanvil.runners.gguf_runtime import read_metadata
        with tempfile.TemporaryDirectory() as directory:
            for template, context in ((None, 4096), ('{{ messages }}', 512)):
                path = self.write(directory, template=template, context=context)
                reader = gguf.GGUFReader(path)
                self.assertEqual(read_metadata(path), {
                    'architecture': reader.fields['general.architecture'].contents(),
                    'context_limit': min(reader.fields['llama.context_length'].contents(), 2048),
                    'file_type': reader.fields['general.file_type'].contents(),
                    'has_chat_template': template is not None})

    def test_truncated_or_malformed_headers_are_refused(self):
        from modelanvil.runners.gguf_runtime import read_metadata
        with tempfile.TemporaryDirectory() as directory:
            path = self.write(directory, template='{{ messages }}')
            data = open(path, 'rb').read()
            broken = os.path.join(directory, 'broken.gguf')
            for content in (data[:200], b'GGUX' + data[4:], data[:24] + (2**62).to_bytes(8, 'little') + data[32:]):
                with open(broken, 'wb') as stream:
                    stream.write(content)
                with self.assertRaisesRegex(ValueError, 'metadata is invalid'):
                    read_metadata(broken)
