"""Phones as helpers (experimental): pairing, the phone link, the work bridge, the API and a real evaluation on a phone.

The end-to-end test uses scripts/phone_node_client.mjs as the phone: it pairs over HTTPS, downloads
the model and runs every case with the same runtime the phone page uses (compute/phone/llama.js).
"""
from __future__ import annotations

import datetime
import json
import os
import shutil
import ssl
import subprocess
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

from django.test import SimpleTestCase, TestCase, TransactionTestCase, override_settings
from django.utils import timezone

from modelanvil.compute import home_protocol, phone_eval, phone_link, phone_service
from modelanvil.compute.test_home_training import HomeTrainingSetup

REPO = Path(__file__).resolve().parent.parent.parent
FIXTURES = REPO / 'web' / 'tests' / 'fixtures' / 'phone-llama'
TORCH = all(find_spec(name) for name in ('torch', 'transformers', 'safetensors', 'tokenizers'))
NODE = shutil.which('node')


def insecure():
    context = ssl.create_default_context()
    context.check_hostname = False
    context.verify_mode = ssl.CERT_NONE
    return context


def call(base, method, path, body=None, token=None, timeout=40):
    request = urllib.request.Request(base + path, method=method, data=None if body is None else json.dumps(body).encode(),
                                     headers={'Content-Type': 'application/json', **({'Authorization': f'Bearer {token}'} if token else {})})
    try:
        with urllib.request.urlopen(request, context=insecure(), timeout=timeout) as response:
            raw = response.read()
            return response.status, dict(response.headers), raw
    except urllib.error.HTTPError as error:
        return error.code, dict(error.headers), error.read()


class Workspace(HomeTrainingSetup):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        home = override_settings(MODELANVIL_HOME=self.root / 'main')
        home.enable()
        self.addCleanup(home.disable)
        self.make_workspace()


@override_settings(MODELANVIL_EXPERIMENTAL_PHONE_HELPER=True)
class PairingTests(Workspace, TestCase):
    def test_a_code_pairs_one_phone_once_and_makes_its_own_pool(self):
        from modelanvil.compute.models import PhoneHelper, PhonePairing
        from modelanvil.jobs.models import Worker
        pairing = phone_service.new_pairing(tenant=self.tenant.pk)
        self.assertRegex(pairing['code'], r'^[0-9A-HJKMNP-TV-Z]{4}-[0-9A-HJKMNP-TV-Z]{4}-[0-9A-HJKMNP-TV-Z]{4}$')
        self.assertFalse(PhonePairing.objects.filter(code_hash__contains=pairing['code']).exists())
        phone, token = phone_service.redeem(pairing['code'].lower().replace('-', ' '), '  Pixel   8 ', 'Mozilla/5.0 (Linux; Android 15)')
        self.assertEqual(phone.name, 'Pixel 8')
        self.assertNotIn(token, json.dumps(PhoneHelper.objects.values()[0], default=str))
        worker = Worker.objects.get(pk=phone.worker_id)
        self.assertEqual((worker.pool.name, worker.status, worker.capabilities), ('Phone · Pixel 8', 'offline', {'phone': str(phone.phone_id)}))
        self.assertEqual(phone_service.phone_for_token(f'Bearer {token}'), phone)
        self.assertIsNone(phone_service.phone_for_token(f'Bearer {token}x'))
        self.assertIsNone(phone_service.phone_for_token(token))
        with self.assertRaisesMessage(PermissionError, 'expired'):
            phone_service.redeem(pairing['code'], 'Again')
        second, _ = phone_service.redeem(phone_service.new_pairing(tenant=self.tenant.pk)['code'], 'Pixel 8')
        self.assertEqual(second.name, 'Pixel 8 2')

    def test_a_removed_phone_can_pair_again_under_its_old_name(self):
        from modelanvil.jobs.models import Worker
        first, _ = phone_service.redeem(phone_service.new_pairing(tenant=self.tenant.pk)['code'], 'Pixel 8')
        old_worker = first.worker_id
        phone_service.remove(first)
        again, token = phone_service.redeem(phone_service.new_pairing(tenant=self.tenant.pk)['code'], 'Pixel 8')
        self.assertEqual(again.name, 'Pixel 8')
        self.assertEqual(again.worker_id, old_worker)  # its earlier job history stays with it
        worker = Worker.objects.get(pk=again.worker_id)
        self.assertEqual((worker.pool.name, worker.pool.status, worker.capabilities),
                         ('Phone · Pixel 8', 'active', {'phone': str(again.phone_id)}))
        self.assertEqual(phone_service.phone_for_token(f'Bearer {token}'), again)

    def test_wrong_and_expired_codes_are_refused(self):
        from modelanvil.compute.models import PhonePairing
        with self.assertRaisesMessage(PermissionError, 'not right'):
            phone_service.redeem('nope', 'x')
        with self.assertRaisesMessage(PermissionError, 'not right'):
            phone_service.redeem('0000-0000-0000', 'x')
        pairing = phone_service.new_pairing(tenant=self.tenant.pk)
        PhonePairing.objects.update(expires_at=timezone.now() - datetime.timedelta(seconds=1))
        with self.assertRaisesMessage(PermissionError, 'expired'):
            phone_service.redeem(pairing['code'], 'x')

    def test_reported_state_is_cleaned_and_decides_what_the_worker_can_take(self):
        from modelanvil.jobs.models import Worker
        phone, _ = phone_service.redeem(phone_service.new_pairing(tenant=self.tenant.pk)['code'], 'P')
        self.assertEqual(phone_service.clean_state({'charging': 1, 'battery_percent': True, 'reason': 'x' * 500, 'cases_done': 2.5,
                                                    'evil': 1, 'runtime_ok': 'yes', 'tokens_per_second': 3}),
                         {'reason': 'x' * 120, 'tokens_per_second': 3})
        phone_service.heartbeat(phone, {'runtime_ok': False, 'memory_bytes': 6 * 1024 ** 3})
        worker = Worker.objects.get(pk=phone.worker_id)
        self.assertEqual(worker.status, 'available')
        self.assertNotIn('evaluation_runtime', worker.capabilities)
        self.assertEqual(phone_service.state_of(phone), 'needs_attention')
        phone_service.heartbeat(phone, {'runtime_ok': True, 'working': True, 'memory_bytes': 6 * 1024 ** 3, 'charging': True})
        worker.refresh_from_db()
        self.assertEqual(worker.capabilities['evaluation_runtime'], phone_eval.CONTRACT_DIGEST)
        self.assertEqual(worker.capabilities['evaluation_build'], phone_eval.BUILD_DIGEST)
        self.assertEqual(phone_service.serialize(phone)['state'], 'working')
        phone.last_seen_at = timezone.now() - datetime.timedelta(seconds=phone_service.OFFLINE_AFTER_SECONDS + 1)
        phone.save()
        phone_service.mark_stale()
        worker.refresh_from_db()
        self.assertEqual(worker.status, 'offline')
        self.assertEqual(phone_service.serialize(phone)['state'], 'offline')
        # Safari and Firefox report no memory: the phone still counts as able to take an evaluation.
        phone_service.heartbeat(phone, {'runtime_ok': True, 'memory_bytes': None, 'charging': True})
        worker.refresh_from_db()
        self.assertEqual(worker.capabilities['memory_bytes'], phone_service.UNKNOWN_MEMORY_BYTES)


class BridgeTests(SimpleTestCase):
    def test_cases_wait_for_their_phone_come_back_when_released_and_finish_once(self):
        bridge = phone_eval.Bridge()
        files = {'model.safetensors': {'sha256': 'a' * 64, 'size': 3}}
        self.assertIsNone(bridge.next('p1', 0.05))
        unit = bridge.submit('p1', {'prompt_ids': [1]}, files)
        self.assertIsNone(bridge.next('p2', 0.05))
        self.assertIsNone(bridge.allowed_file('p2', 'a' * 64))
        self.assertEqual(bridge.allowed_file('p1', 'a' * 64), files['model.safetensors'])
        self.assertIs(bridge.next('p1', 0), unit)
        self.assertIsNone(bridge.next('p2', 0.05))  # leased to p1 only
        with self.assertRaises(LookupError):
            bridge.release('p2', unit.id)
        bridge.release('p1', unit.id)
        self.assertIs(bridge.next('p1', 0), unit)
        bridge.complete('p1', unit.id, {'tokens': [5]})
        bridge.complete('p1', unit.id, {'tokens': [6]}) if unit.id in bridge.units else None
        self.assertEqual(unit.result, {'tokens': [5]})
        self.assertTrue(unit.done.is_set())
        self.assertIsNone(bridge.allowed_file('p1', 'a' * 64))
        with self.assertRaises(LookupError):
            bridge.complete('p1', unit.id, {'tokens': [6]})

    def test_a_waiting_phone_wakes_as_soon_as_a_case_arrives(self):
        bridge = phone_eval.Bridge()
        got = []
        thread = threading.Thread(target=lambda: got.append(bridge.next('p1', 10)))
        thread.start()
        time.sleep(0.1)
        started = time.monotonic()
        unit = bridge.submit('p1', {}, {})
        thread.join(5)
        self.assertEqual(got, [unit])
        self.assertLess(time.monotonic() - started, 2)
        bridge.complete('p1', unit.id, {'tokens': []})
        cancelled = bridge.submit('p1', {}, {})
        bridge.cancel(cancelled)
        self.assertIsNone(bridge.next('p1', 0.05))

    def test_a_case_the_phone_lost_comes_back_and_repeated_trouble_fails_it(self):
        bridge = phone_eval.Bridge()
        # The page reloaded mid-case: asking again hands the same case back, a few times at most.
        lost = bridge.submit('p1', {}, {})
        for _ in range(phone_eval.MAX_CASE_LOSSES):
            self.assertIs(bridge.next('p1', 0), lost)
        self.assertIsNone(bridge.next('p1', 0))
        self.assertTrue(lost.done.is_set())
        self.assertIn('kept stopping', lost.result['error'])
        # Errors the phone reports: tried again, then failed with the phone's reason.
        broken = bridge.submit('p1', {}, {})
        for attempt in range(phone_eval.MAX_CASE_ERRORS):
            self.assertIs(bridge.next('p1', 0), broken)
            bridge.fail('p1', broken.id, 'Weight x is truncated')
        self.assertTrue(broken.done.is_set())
        self.assertEqual(broken.result, {'error': 'The phone could not run this case: Weight x is truncated'})
        self.assertIsNone(bridge.next('p1', 0))


class FrozenDeviceTests(SimpleTestCase):
    def test_a_launched_evaluation_keeps_its_device_after_the_phone_is_removed(self):
        from types import SimpleNamespace
        from modelanvil.runners.eval_worker import runs_on_phone
        with patch('modelanvil.compute.phone_service.is_phone_pool', return_value=False):
            self.assertTrue(runs_on_phone(SimpleNamespace(protocol_ref={'pins': {'device': 'phone'}}, job_id=1)))
            self.assertFalse(runs_on_phone(SimpleNamespace(protocol_ref={'pins': {'device': 'cpu'}}, job_id=1)))
            self.assertFalse(runs_on_phone(SimpleNamespace(protocol_ref={}, job_id=None)))


class ModelSupportTests(SimpleTestCase):
    def test_parameter_counts_match_the_reference_weights(self):
        for directory in sorted(FIXTURES.iterdir()):
            config = json.loads((directory / 'config.json').read_text())
            raw = (directory / 'model.safetensors').read_bytes()
            length = int.from_bytes(raw[:8], 'little')
            header = json.loads(raw[8:8 + length])
            total = 0
            for name, entry in header.items():
                if name != '__metadata__':
                    count = 1
                    for size in entry['shape']:
                        count *= size
                    total += count
            self.assertEqual(phone_eval.parameter_count(config), total, directory.name)
            self.assertIsNone(phone_eval.unsupported(config), directory.name)

    def test_refuses_mistral_windows_and_mlp_biases(self):
        base = {'architectures': ['MistralForCausalLM'], 'hidden_size': 64, 'num_attention_heads': 4, 'num_hidden_layers': 2,
                'intermediate_size': 128, 'vocab_size': 100}
        self.assertIsNone(phone_eval.unsupported(base))
        self.assertIsNone(phone_eval.unsupported({**base, 'sliding_window': 4096}))  # wider than any phone context
        self.assertIn('Sliding-window', phone_eval.unsupported({**base, 'sliding_window': 512}))
        self.assertIn('MLP biases', phone_eval.unsupported({**base, 'architectures': ['LlamaForCausalLM'], 'mlp_bias': True}))

    def test_refuses_what_the_phone_runtime_cannot_run(self):
        base = json.loads((FIXTURES / 'llama-gqa-f32' / 'config.json').read_text())
        self.assertIn('Phones run', phone_eval.unsupported({**base, 'architectures': ['GPT2LMHeadModel']}))
        self.assertIn('yarn', phone_eval.unsupported({**base, 'rope_parameters': {'rope_type': 'yarn', 'rope_theta': 1e4}}))
        self.assertIsNone(phone_eval.unsupported({**base, 'rope_scaling': {'rope_type': 'llama3', 'factor': 8}}))
        self.assertIn('Quantized', phone_eval.unsupported({**base, 'quantization_config': {'bits': 4}}))
        self.assertIn('gelu', phone_eval.unsupported({**base, 'hidden_act': 'gelu'}))
        self.assertIn('Partial', phone_eval.unsupported({**base, 'partial_rotary_factor': 0.5}))
        big = {**base, 'hidden_size': 2048, 'intermediate_size': 8192, 'num_hidden_layers': 24, 'num_attention_heads': 16,
               'num_key_value_heads': 16, 'vocab_size': 50000}
        self.assertIn('up to 400M', phone_eval.unsupported(big))
        with self.assertRaisesMessage(ValueError, 'merged'):
            phone_eval.weight_files({'format': 'safetensors', 'files': {'adapter_config.json': {}, 'config.json': {}}})
        with self.assertRaisesMessage(ValueError, 'Safetensors'):
            phone_eval.weight_files({'format': 'gguf', 'files': {}})
        self.assertEqual(set(phone_eval.weight_files({'format': 'safetensors', 'files': {
            'config.json': 1, 'model.safetensors': 2, 'tokenizer.json': 3}})), {'config.json', 'model.safetensors'})

    def test_decoding_matches_the_computer_runtime_for_split_characters(self):
        class Tokenizer:  # token 1 and 2 together make one character; 1 alone is half of it
            def decode(self, ids, **_):
                text = ''.join({1: '�', 3: 'a'}.get(i, '') for i in ids)
                return text.replace('�', 'é') if 2 in ids else text
        self.assertEqual(phone_eval.decoded_text(Tokenizer(), [3, 1]), 'a')
        self.assertEqual(phone_eval.decoded_text(Tokenizer(), [3, 1, 2]), 'aé')


@override_settings(MODELANVIL_EXPERIMENTAL_PHONE_HELPER=True)
class LinkTests(Workspace, TransactionTestCase):
    def setUp(self):
        super().setUp()
        context = phone_link.running(self.root / 'main')
        self.link = context.__enter__()
        self.addCleanup(context.__exit__, None, None, None)
        self.base = f'https://127.0.0.1:{self.link.port}'

    def test_serves_the_page_with_a_strict_policy(self):
        status, headers, body = call(self.base, 'GET', '/')
        self.assertEqual(status, 200)
        self.assertIn(b'/phone.js', body)
        self.assertIn("script-src 'self'", headers['Content-Security-Policy'])
        self.assertEqual(headers['X-Content-Type-Options'], 'nosniff')
        for path, kind in (('/phone.js', 'text/javascript'), ('/llama.js', 'text/javascript'), ('/policy.js', 'text/javascript'),
                           ('/worker.js', 'text/javascript'), ('/phone.css', 'text/css'), ('/manifest.webmanifest', 'application/manifest+json')):
            status, headers, _ = call(self.base, 'GET', path)
            self.assertEqual((status, headers['Content-Type'].split(';')[0]), (200, kind), path)
        self.assertEqual(call(self.base, 'GET', '/../settings.py')[0], 403)  # anything else needs a paired phone
        self.assertFalse(phone_link.LinkServer.verify_request(None, None, ('8.8.8.8', 1)))
        self.assertTrue(phone_link.LinkServer.verify_request(None, None, ('192.168.1.20', 1)))

    def test_pair_heartbeat_take_a_case_answer_it_and_unpair(self):
        from modelanvil.compute.models import PhoneHelper
        code = phone_service.new_pairing(tenant=self.tenant.pk)['code']
        status, _, body = call(self.base, 'POST', '/v1/pair', {'code': code, 'name': 'Pixel'})
        self.assertEqual(status, 200, body)
        token = json.loads(body)['token']
        self.assertEqual(call(self.base, 'POST', '/v1/heartbeat', {'state': {}})[0], 403)
        status, _, body = call(self.base, 'POST', '/v1/heartbeat', {'state': {'runtime_ok': True, 'charging': True}}, token)
        self.assertEqual((status, json.loads(body)['min_battery_percent']), (200, phone_service.MIN_BATTERY_PERCENT))
        phone = PhoneHelper.objects.get()
        self.assertTrue(phone.last_state['charging'])
        self.assertEqual(call(self.base, 'POST', '/v1/work/next?wait=0', {}, token)[0], 204)
        unit = self.link.bridge.submit(str(phone.phone_id), {'prompt_ids': [1, 2], 'max_new_tokens': 3}, {'w': {'sha256': 'b' * 64, 'size': 1}})
        status, _, body = call(self.base, 'POST', '/v1/work/next?wait=5', {}, token)
        self.assertEqual((status, json.loads(body)['unit_id'], json.loads(body)['prompt_ids']), (200, unit.id, [1, 2]))
        self.assertEqual(call(self.base, 'GET', '/v1/files/' + 'c' * 64, token=token)[0], 404)
        self.assertEqual(call(self.base, 'POST', f'/v1/work/{unit.id}/release', {}, token)[0], 200)
        self.assertIsNone(unit.leased_at)
        status, _, _ = call(self.base, 'POST', f'/v1/work/{unit.id}/result', {'tokens': [7, 8], 'finish': 'stop', 'seconds': 1.5}, token)
        self.assertEqual(status, 200)
        self.assertEqual(unit.result['tokens'], [7, 8])
        self.assertEqual(call(self.base, 'POST', f'/v1/work/{"f" * 32}/result', {'tokens': []}, token)[0], 404)
        # A weight file that is no longer available gets a clean error, not a 200 followed by an error body.
        gone = self.link.bridge.submit(str(phone.phone_id), {}, {'w': {'sha256': 'd' * 64, 'size': 1, 'ref': {'artifact_id': 'x'},
                                                                         'tenant': self.tenant.pk, 'project': None}})
        status, _, body = call(self.base, 'GET', '/v1/files/' + 'd' * 64, token=token)
        self.assertEqual((status, json.loads(body)['error']), (400, 'Model artifact is unavailable.'))
        # The phone reports errors on a case; after a few the case fails with its reason.
        for _ in range(phone_eval.MAX_CASE_ERRORS):
            self.assertEqual(json.loads(call(self.base, 'POST', '/v1/work/next?wait=5', {}, token)[2])['unit_id'], gone.id)
            self.assertEqual(call(self.base, 'POST', f'/v1/work/{gone.id}/error', {'message': 'Out of memory'}, token)[0], 200)
        self.assertEqual(gone.result, {'error': 'The phone could not run this case: Out of memory'})
        self.assertEqual(call(self.base, 'POST', '/v1/unpair', {}, token)[0], 200)
        self.assertFalse(PhoneHelper.objects.exists())
        self.assertEqual(call(self.base, 'POST', '/v1/heartbeat', {'state': {}}, token)[0], 403)

    def test_guessing_codes_is_slowed_down(self):
        for _ in range(phone_link.PAIR_FAILURES_PER_MINUTE):
            self.assertEqual(call(self.base, 'POST', '/v1/pair', {'code': '0000-0000-0000'})[0], 403)
        code = phone_service.new_pairing(tenant=self.tenant.pk)['code']
        self.assertEqual(call(self.base, 'POST', '/v1/pair', {'code': code})[0], 429)


@override_settings(MODELANVIL_EXPERIMENTAL_PHONE_HELPER=True, ALLOWED_HOSTS=['testserver'])
class PhoneApiTests(Workspace, TestCase):
    def test_off_by_default(self):
        with override_settings(MODELANVIL_EXPERIMENTAL_PHONE_HELPER=False):
            self.assertEqual(self.clients['admin'].get('/api/v1/home-computers/phones/').json(), {'enabled': False})
            self.assertEqual(self.clients['admin'].post('/api/v1/home-computers/phones/pairing/').status_code, 404)

    def test_admins_add_and_remove_phones_members_only_look(self):
        running = {'enabled': True, 'running': True, 'port': 47872, 'addresses': ['192.168.1.20'], 'fingerprint': 'ab' * 8}
        with patch.object(phone_service, 'link_state', return_value=running), patch.object(phone_service, 'start_link') as start:
            self.assertEqual(self.clients['member'].post('/api/v1/home-computers/phones/pairing/').status_code, 403)
            response = self.clients['admin'].post('/api/v1/home-computers/phones/pairing/')
            self.assertEqual(response.status_code, 201, response.content)
            start.assert_not_called()
            body = response.json()
            self.assertEqual(body['urls'], [f"https://192.168.1.20:47872/#code={body['code']}"])
            phone, _ = phone_service.redeem(body['code'], 'Pixel')
            listed = self.clients['member'].get('/api/v1/home-computers/phones/').json()
            self.assertEqual([p['name'] for p in listed['phones']], ['Pixel'])
            self.assertEqual((listed['can_manage'], listed['link']), (False, None))
            admin = self.clients['admin'].get('/api/v1/home-computers/phones/').json()
            self.assertEqual(admin['link']['urls'], ['https://192.168.1.20:47872/'])
        self.assertEqual(self.clients['member'].delete(f'/api/v1/home-computers/phones/{phone.phone_id}/').status_code, 403)
        self.assertEqual(self.clients['admin'].delete(f'/api/v1/home-computers/phones/{phone.phone_id}/').status_code, 204)
        self.assertEqual(self.clients['admin'].delete(f'/api/v1/home-computers/phones/{phone.phone_id}/').status_code, 404)

    def test_pairing_starts_the_link_when_it_is_off(self):
        states = iter([{'enabled': False, 'running': False}, {'enabled': True, 'running': True, 'port': 1, 'addresses': []}])
        with patch.object(phone_service, 'link_state', side_effect=lambda: next(states)), patch.object(phone_service, 'start_link') as start:
            self.assertEqual(self.clients['admin'].post('/api/v1/home-computers/phones/pairing/').status_code, 201)
        start.assert_called_once()

    def test_the_link_switch(self):
        with patch.object(phone_service, 'start_link', return_value={}) as start, \
                patch.object(phone_service, 'link_state', return_value={'enabled': True, 'running': False}):
            self.assertEqual(self.clients['admin'].post('/api/v1/home-computers/phones/link/', {'enabled': True}, format='json').status_code, 200)
            start.assert_called_once()
        with patch.object(phone_service, 'stop_link', return_value={}) as stop, \
                patch.object(phone_service, 'link_state', return_value={'enabled': False, 'running': False}):
            self.assertEqual(self.clients['admin'].post('/api/v1/home-computers/phones/link/', {'enabled': False}, format='json').status_code, 200)
            stop.assert_called_once()
        self.assertEqual(self.clients['member'].post('/api/v1/home-computers/phones/link/', {'enabled': True}, format='json').status_code, 403)


@unittest.skipUnless(TORCH and NODE and (os.environ.get('DATABASE_TEST_NAME') or os.environ.get('DATABASE_ENGINE', 'sqlite') != 'sqlite'),
                     'Needs torch, transformers, safetensors, tokenizers (requirements.gpu.txt), Node, and a file or server test '
                     'database (DATABASE_TEST_NAME): shared in-memory SQLite locks whole tables across threads.')
@override_settings(MODELANVIL_EXPERIMENTAL_PHONE_HELPER=True, MODELANVIL_EXPERIMENTAL_SCALE_TRAINING=True, ALLOWED_HOSTS=['testserver'])
class EvaluationOnAPhoneTests(TransactionTestCase):
    """A real evaluation of an imported model: once on this computer's CPU, once on a phone. Same answers."""

    def setUp(self):
        from modelanvil.runners.training.test_scale_runtime import DurableRunTests
        DurableRunTests.setUp(self)
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        home = override_settings(MODELANVIL_HOME=Path(temp.name))
        home.enable()
        self.addCleanup(home.disable)
        self.home = Path(temp.name)

    def store(self, *args, **kwargs):
        from modelanvil.runners.training.test_scale_runtime import DurableRunTests
        return DurableRunTests.store(self, *args, **kwargs)

    def conversation(self, i):
        from modelanvil.runners.training.test_scale_runtime import DurableRunTests
        return DurableRunTests.conversation(self, i)

    def suite_version(self):
        from modelanvil.runners.models import EvaluationSuite, EvaluationSuiteVersion
        suite = EvaluationSuite.objects.create(tenant_id=self.tenant.pk, project_id=self.project.pk, name='checks')
        cases = [{'case_id': f'c{i}', 'input_prompt': prompt, 'expected_output': 'fox dog', 'slice': 'all'}
                 for i, prompt in enumerate(['say fox', 'say the quick', 'brown lazy dog', 'the'])]
        return EvaluationSuiteVersion.objects.create(tenant_id=self.tenant.pk, project_id=self.project.pk, suite=suite, revision_no=1,
                                                     scorer_type='exact_match', cases=cases, protected_role='protected_eval')

    def run_on(self, pool, version):
        from modelanvil.budgets.models import BudgetPolicy
        from modelanvil.runners.eval_worker import queue_evaluation
        from modelanvil.runners.models import EvaluationRun
        run = EvaluationRun.objects.create(tenant_id=self.tenant.pk, project_id=self.project.pk, suite_version=version,
                                           candidate_model_version=self.base, status='pending')
        policy = BudgetPolicy.objects.create(tenant_id=self.tenant.pk, name=f'cases {pool.name}', period='lifetime',
                                             unit='evaluation_cases', limit_amount=100)
        queue_evaluation(run, pool=pool, policy=policy, max_tokens=6)
        return run

    def test_same_answers_as_this_computer(self):
        from modelanvil.jobs.executor import execute_one
        from modelanvil.jobs.models import Worker, WorkerPool
        from modelanvil.runners.eval_worker import CONTRACT_DIGEST, BUILD_DIGEST
        from modelanvil.runners.training.managed_executor import managed_executor
        version = self.suite_version()
        cpu_pool = WorkerPool.objects.create(tenant_id=self.tenant.pk, name='cpu-eval', queue_name='cpu-eval', status='active')
        cpu = Worker.objects.create(tenant_id=self.tenant.pk, name='cpu-eval', pool=cpu_pool, slots=1, status='available',
                                    last_heartbeat_at=timezone.now(),
                                    capabilities={'evaluation_runtime': CONTRACT_DIGEST, 'evaluation_build': BUILD_DIGEST, 'memory_bytes': 8 << 30})
        local = self.run_on(cpu_pool, version)
        self.assertTrue(execute_one(cpu, managed_executor)['claimed'])
        local.refresh_from_db()
        self.assertEqual(local.status, 'completed')

        with phone_link.running(self.home, workers=True) as link:
            code = phone_service.new_pairing(tenant=self.tenant.pk)['code']
            phone = subprocess.Popen([NODE, str(REPO / 'scripts' / 'phone_node_client.mjs'), f'https://127.0.0.1:{link.port}', code,
                                      '--cases', '4', '--idle-seconds', '90'],
                                     stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                     env={'PATH': '/usr/bin:/bin:/usr/local/bin', 'NODE_TLS_REJECT_UNAUTHORIZED': '0'})
            self.addCleanup(lambda: phone.poll() is None and phone.kill())
            from modelanvil.compute.models import PhoneHelper
            for _ in range(200):
                found = PhoneHelper.objects.first()
                if found and found.last_state.get('runtime_ok'):
                    break
                time.sleep(0.1)
            else:
                self.fail('The phone did not pair: ' + (phone.stderr.read() if phone.poll() is not None else ''))
            phone_pool = WorkerPool.objects.get(pk=Worker.objects.get(pk=found.worker_id).pool_id)
            remote = self.run_on(phone_pool, version)
            self.assertEqual(remote.protocol_ref['pins']['device'], 'phone')
            self.assertEqual(remote.protocol_ref['pins']['runtime'], phone_eval.RUNTIME_ID)
            out, err = phone.communicate(timeout=180)
            self.assertEqual(phone.returncode, 0, err)
            for _ in range(100):
                remote.refresh_from_db()
                if remote.status in ('completed', 'failed'):
                    break
                time.sleep(0.2)
        self.assertEqual(remote.status, 'completed', remote.job.attempts.last().error if remote.job_id else '')
        answers = {r.case_id: r.candidate_output for r in remote.case_results.all()}
        expected = {r.case_id: r.candidate_output for r in local.case_results.all()}
        self.assertEqual(len(answers), 4)
        self.assertEqual(answers, expected)
        self.assertTrue(any(expected.values()), 'the tiny model should say something')
        self.assertIn('phone-browser', remote.protocol_ref['execution_evidence']['source'])
        self.assertEqual(len([line for line in out.splitlines() if '"case"' in line]), 4)
