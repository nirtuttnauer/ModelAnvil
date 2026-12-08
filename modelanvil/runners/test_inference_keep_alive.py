"""Keeping a CPU GGUF model loaded between chat requests (Ollama-style keep-alive)."""
import time
from unittest import skipUnless
from unittest.mock import patch

from django.test import TransactionTestCase, override_settings

from modelanvil.device_admission import device_available
from modelanvil.runners import inference
from modelanvil.runners.test_vulkan_runtime import ChatFixture, FixtureSession, HAS_GGUF


class FailingSession(FixtureSession):
    fail = True


@skipUnless(HAS_GGUF, 'GGUF writer is not installed')
class KeepAliveTests(ChatFixture, TransactionTestCase):
    def setUp(self):
        super().setUp()
        self.body = {**self.body, 'device': 'cpu'}
        self.addCleanup(inference.unload_idle_models)

    def observation(self, response):
        self.assertEqual(response.status_code, 200, response.content)
        return response.data['modelanvil']['runtime']['observation']

    def test_second_turn_reuses_the_loaded_model_and_releases_the_device_between_turns(self):
        with patch('modelanvil.runners.gguf_runtime.GGUFSession', FixtureSession):
            first = self.observation(self.chat())
            self.assertTrue(device_available('cpu'))  # An idle model never blocks training on the device.
            second = self.observation(self.chat())
        self.assertEqual(len(FixtureSession.created), 1)
        self.assertEqual(FixtureSession.created[0].kwargs, {'tuning': {'cache_prompt': True}, 'device': 'cpu'})
        self.assertFalse(first['warm_start']['reused'])
        self.assertEqual((second['warm_start']['reused'], second['warm_start']['requests_served']), (True, 2))
        self.assertEqual(inference.warm_status()['requests_served'], 2)
        self.assertFalse(FixtureSession.created[0].closed)
        inference.unload_idle_models()
        self.assertTrue(FixtureSession.created[0].closed)
        self.assertFalse(inference.warm_status()['loaded'])

    def test_keep_alive_zero_restores_unload_after_every_request(self):
        with override_settings(MODELANVIL_INFERENCE_KEEP_ALIVE_SECONDS=0), \
                patch('modelanvil.runners.gguf_runtime.GGUFSession', FixtureSession):
            self.observation(self.chat())
            self.observation(self.chat())
        self.assertEqual([s.closed for s in FixtureSession.created], [True, True])
        self.assertFalse(inference.warm_status()['loaded'])

    def test_idle_model_unloads_when_keep_alive_expires(self):
        with override_settings(MODELANVIL_INFERENCE_KEEP_ALIVE_SECONDS=1), \
                patch('modelanvil.runners.gguf_runtime.GGUFSession', FixtureSession):
            self.observation(self.chat())
            self.assertTrue(inference.warm_status()['loaded'])
            deadline = time.monotonic() + 5
            while inference.warm_status()['loaded'] and time.monotonic() < deadline:
                time.sleep(0.05)
        self.assertTrue(FixtureSession.created[0].closed)

    def test_failed_generation_never_leaves_a_model_loaded(self):
        with patch('modelanvil.runners.gguf_runtime.GGUFSession', FailingSession):
            response = self.chat(stream=True)
            b''.join(response.streaming_content)
        self.assertTrue(FailingSession.created[0].closed)
        self.assertFalse(inference.warm_status()['loaded'])

    def test_revoked_access_is_checked_even_when_the_model_is_loaded(self):
        from modelanvil.artifacts.models import DeletionTombstone
        from modelanvil.runners.models import ModelVersion
        with patch('modelanvil.runners.gguf_runtime.GGUFSession', FixtureSession):
            self.observation(self.chat())
            version = ModelVersion.all_objects.get(model_version_id=self.model)
            plan = inference.snapshot(version, self.tenant.pk, self.project.pk)
            ref = next(iter(plan['files'].values()))
            DeletionTombstone.all_objects.create(tenant_id=self.tenant.pk, resource_id=str(ref['artifact_id']),
                                                 resource_type='artifact')
            self.assertEqual(self.chat().status_code, 400)
        self.assertEqual(len(FixtureSession.created), 1)

    def test_prompt_cache_is_scoped_to_one_project(self):
        plan = {'files': {'m.gguf': {'artifact_id': 'a', 'sha256': 'b', 'byte_size': 1}}}
        self.assertNotEqual(inference._warm_key(plan, 1, 'p1', 'cpu'), inference._warm_key(plan, 1, 'p2', 'cpu'))
        self.assertNotEqual(inference._warm_key(plan, 1, 'p1', 'cpu'), inference._warm_key(plan, 2, 'p1', 'cpu'))

    def test_a_different_model_or_project_evicts_the_loaded_one(self):
        with patch('modelanvil.runners.gguf_runtime.GGUFSession', FixtureSession):
            self.observation(self.chat())
        with inference._allocation:
            inference._evict('another-key')
        self.assertTrue(FixtureSession.created[0].closed)
        self.assertFalse(inference.warm_status()['loaded'])

    def test_apple_gpu_chat_holds_the_apple_lease_and_stays_loaded(self):
        with patch('modelanvil.runners.inference.gguf_gpu_devices', return_value={'mps:0': 'metal'}), \
                patch('modelanvil.runners.gguf_runtime.GGUFSession', FixtureSession):
            first = self.observation(self.chat(device='mps:0'))
            self.assertTrue(device_available('mps:0'))  # Released between turns, like the CPU lease.
            second = self.observation(self.chat(device='mps:0'))
        session = FixtureSession.created[0]
        self.assertEqual(len(FixtureSession.created), 1)
        self.assertEqual(session.kwargs['device'], 'mps:0')
        self.assertFalse(session.seen['gpu_free'])  # Generation ran under the Apple GPU lease.
        self.assertEqual(first['actual_device'], 'mps:0')
        self.assertTrue(second['warm_start']['reused'])

    def test_gpu_without_an_engine_backend_is_refused(self):
        with patch('modelanvil.runners.inference.gguf_gpu_devices', return_value={}), \
                patch('modelanvil.runners.gguf_runtime.GGUFSession', FixtureSession):
            response = self.chat(device='mps:0')
        self.assertEqual(response.status_code, 400)
        self.assertIn('mps:0', str(response.content))
        self.assertEqual(FixtureSession.created, [])
