"""Model builds against the real runtimes: Safetensors weights loaded by torch, and a provider answering over HTTP.

The stand-in chats in ``tests.py`` cannot see how often a model is loaded, which device a call asks for, or what a
busy computer answers. These do. The weights are random, so this checks execution and never quality.
"""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
from pathlib import Path
import tempfile
import threading
from unittest import skipUnless
from unittest.mock import patch

from django.conf import settings
from django.test import TransactionTestCase, override_settings
from rest_framework.test import APIClient

from modelanvil.builds import asking, needs, pipeline, progress
from modelanvil.builds.models import ModelBuild
from modelanvil.core.tenancy import reset_context, set_active_project, set_active_tenant
from modelanvil.device_admission import device_available, device_lease
from modelanvil.identity.models import ApiKey, Project, Role, Team, Tenant, generate_api_key
from modelanvil.runners import inference, model_spec

HAS_TORCH = bool(importlib.util.find_spec('torch') and importlib.util.find_spec('transformers'))
CHATML = ("{% for m in messages %}<|im_start|> {{ m['role'] }} {{ m['content'] }} <|im_end|> {% endfor %}"
          "{% if add_generation_prompt %}<|im_start|> assistant {% endif %}")


class BuildFixture(TransactionTestCase):
    teacher = 'this_computer'

    def setUp(self):
        reset_context(); self.addCleanup(reset_context)
        storage = tempfile.TemporaryDirectory(); self.addCleanup(storage.cleanup)
        override = override_settings(ALLOWED_HOSTS=['testserver'], DEBUG=True,
                                     MODELANVIL={**settings.MODELANVIL, 'artifact_backend': 'filesystem', 'artifact_root': storage.name})
        override.enable(); self.addCleanup(override.disable)
        # These models are tiny; the room a real build needs is not what a test computer must have.
        room = patch.object(needs, '_free', side_effect=lambda path: (1, 100 * needs.GB)); room.start(); self.addCleanup(room.stop)
        self.tenant = Tenant.objects.create(slug='real-builds', name='Real builds')
        set_active_tenant(self.tenant.pk)
        team = Team.objects.create(tenant_id=self.tenant.pk, name='team', slug='team')
        self.project = Project.objects.create(tenant_id=self.tenant.pk, team=team, name='one', slug='one')
        set_active_project(self.project.pk)
        secret, hashed = generate_api_key()
        ApiKey.objects.create(tenant=self.tenant, project=self.project, name='owner', role=Role.ADMIN, secret_hash=hashed)
        self.client = APIClient(); self.client.credentials(HTTP_AUTHORIZATION=f'Bearer {secret}')

    def start(self, **extra):
        spec = {**model_spec.draft('Sort support tickets into billing, bugs and other')['spec'], 'examples': 12}
        response = self.client.post('/api/v1/model-builds/', {'spec': spec, 'review': 'skip', 'teacher_model': self.teacher, **extra}, format='json')
        self.assertEqual(response.status_code, 201, response.content)
        return ModelBuild.all_objects.get(build_id=response.data['build_id'])


@skipUnless(HAS_TORCH, 'Optional transformer runtime is not installed')
class LocalModelTests(BuildFixture):
    shape = {'hidden_size': 16, 'intermediate_size': 32, 'num_hidden_layers': 1, 'num_attention_heads': 2, 'num_key_value_heads': 2}

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        import torch
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
        cls.fixture = tempfile.TemporaryDirectory(); cls.addClassCleanup(cls.fixture.cleanup)
        words = ['<unk>', '<bos>', '<eos>', 'billing', 'bugs', 'other', 'hello', 'world']
        raw = Tokenizer(WordLevel({word: i for i, word in enumerate(words)}, unk_token='<unk>'))
        raw.pre_tokenizer = Whitespace()
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token='<unk>', bos_token='<bos>', eos_token='<eos>')
        tokenizer.chat_template = CHATML
        tokenizer.save_pretrained(cls.fixture.name)
        with torch.random.fork_rng():
            torch.manual_seed(42)
            model = LlamaForCausalLM(LlamaConfig(vocab_size=len(words), max_position_embeddings=2048, bos_token_id=1, eos_token_id=2, **cls.shape))
        model.save_pretrained(cls.fixture.name, safe_serialization=True)

    def setUp(self):
        super().setUp()
        from modelanvil.runners.model_catalog import _store
        self.addCleanup(inference.unload_idle_models)
        self.models = []
        for name in ('base', 'trained'):
            files = {}
            for path in Path(self.fixture.name).iterdir():
                with path.open('rb') as stream:
                    files[path.name] = _store(stream, tenant=self.tenant.pk, project=self.project.pk, name=path.name)
            response = self.client.post('/api/v1/model-imports/', {'files': files, 'name': f'Tiny {name}', 'accepted_license': 'apache-2.0',
                                                                   'idempotency_key': name}, format='json')
            self.assertEqual(response.status_code, 201, response.content)
            self.models.append(response.data['candidate_id'])
        inference.unload_idle_models()
        self.loads = []
        original = inference.staged_snapshot
        counted = patch.object(inference, 'staged_snapshot', side_effect=lambda files, *scope: self.loads.append(files) or original(files, *scope))
        counted.start(); self.addCleanup(counted.stop)

    def ready_to_score(self, cases=6):
        build = self.start()
        base, trained = self.models
        build.step = 'evaluate'
        build.result = {'trained_model': trained, 'base_model': base}
        build.test_cases = [{'input': f'hello world {i}', 'expected': 'billing', 'target': 'billing'} for i in range(cases)]
        build.save()
        return build

    def test_scoring_loads_each_model_once_and_leaves_nothing_loaded(self):
        build = pipeline.advance(self.ready_to_score().pk)
        self.assertEqual((build.status, build.step), ('running', 'package'), build.error)
        self.assertEqual(len(build.result['cases']), 6)
        self.assertEqual(len(self.loads), 2)
        # Training runs in another process and checks free memory first, so a build must not sit on a model.
        self.assertFalse(inference.warm_status()['loaded'])

    def test_a_kept_model_answers_exactly_like_a_fresh_one(self):
        body = {'model': self.models[0], 'messages': [{'role': 'user', 'content': 'hello world'}], 'max_tokens': 16, 'temperature': 0.9, 'seed': 5}
        ask = lambda: self.client.post('/api/v1/inference/chat/completions', body, format='json').data['choices'][0]['message']['content']  # noqa: E731
        fresh = [ask(), ask()]
        self.assertEqual(len(self.loads), 2)  # Outside a build nothing changes: Safetensors chat unloads after every reply.
        with inference.keep_loaded():
            kept = [ask(), ask(), ask()]
            self.assertTrue(device_available('cpu'))  # The device is free between calls.
        self.assertEqual({*fresh, *kept}, {fresh[0]})
        self.assertEqual(len(self.loads), 3)
        self.assertFalse(inference.warm_status()['loaded'])

    def test_checkpoint_bytes_are_checked_once_while_a_model_is_kept(self):
        from modelanvil.artifacts.models import Artifact
        from modelanvil.runners.models import ModelVersion
        version = ModelVersion.all_objects.get(model_version_id=self.models[0])
        files = inference.snapshot(version, self.tenant.pk, self.project.pk)['files']
        read = patch.object(inference, 'copy_verified', wraps=inference.copy_verified).start(); self.addCleanup(patch.stopall)
        every_file = lambda *scope: [inference.copy_verified(ref, *scope[1:]) for ref in scope[0].values()]  # noqa: E731
        check = lambda: inference.verified_once(files, self.tenant.pk, self.project.pk, every_file)  # noqa: E731
        check(); check()
        self.assertEqual(read.call_count, 2 * len(files))
        with inference.keep_loaded():
            check(); check(); check()
            self.assertEqual(read.call_count, 3 * len(files))
            Artifact.all_objects.filter(artifact_id=files['model.safetensors']['artifact_id']).update(state='staging')
            with self.assertRaises(ValueError):  # access and state are still checked every time
                check()

    def test_both_models_start_over_on_the_cpu_when_the_gpu_refuses_the_second(self):
        from modelanvil.agent_access import tools
        build, asked, real = self.ready_to_score(cases=3), [], tools._chat

        def chat(ctx, model, *args, seed=None, device=None):
            asked.append((self.models.index(model), device))
            if device and model == self.models[1]:
                raise tools.ToolError('MPS process memory headroom is insufficient for this snapshot.')
            return real(ctx, model, *args, seed=seed)
        with patch.object(asking, 'gpu_for', return_value='mps:0'), patch.object(tools, '_chat', side_effect=chat):
            done = pipeline.advance(build.pk)
        self.assertEqual((done.step, len(done.result['cases'])), ('package', 3), done.error)
        self.assertEqual(asked, [(0, 'mps:0')] * 3 + [(1, 'mps:0'), (1, None)] + [(0, None)] * 3 + [(1, None)] * 3)
        self.assertNotIn('answers_on_cpu', done.result)

    def test_a_busy_computer_pauses_a_build_and_it_carries_on_where_it_was(self):
        build = self.ready_to_score()
        original, calls = inference.generate, []

        def two_then_busy(*args, **kwargs):
            calls.append(1)
            if len(calls) == 3:
                with device_lease('mps:0'), device_lease('mps:0'):  # says exactly what a taken device says
                    self.fail('the second lease must be refused')
            return original(*args, **kwargs)
        with patch('modelanvil.api.views.model_workspace.generate', side_effect=two_then_busy):
            self.assertIsNone(pipeline.advance(build.pk))  # no work done, so the runner waits its usual interval
            # Trying again and again leaves nothing that looks like a failure in the log.
            with self.assertNoLogs('modelanvil', 'WARNING'), device_lease('cpu'):  # another process holds the device
                for _ in range(20):
                    self.assertIsNone(pipeline.advance(build.pk))
        with patch('modelanvil.api.views.model_workspace.generate', side_effect=ValueError('weights are damaged')), \
             patch.object(asking, 'time'), self.assertLogs('modelanvil.events.inference', 'ERROR'):
            self.client.post('/api/v1/inference/chat/completions', {'model': self.models[0], 'messages': [{'role': 'user', 'content': 'hello'}]}, format='json')
        paused = ModelBuild.all_objects.get(pk=build.pk)
        self.assertEqual((paused.status, paused.step, paused.error), ('running', 'evaluate', ''))
        self.assertIn('busy', progress.step_of(paused, 'evaluate')['note'])
        self.assertIsNone(paused.claimed_until)
        with patch('modelanvil.api.views.model_workspace.generate', side_effect=original) as rest:
            done = pipeline.advance(build.pk)
        self.assertEqual((done.step, len(done.result['cases'])), ('package', 6), done.error)
        self.assertEqual(rest.call_count, 10)  # 12 answers, 2 were already saved.
        self.assertNotIn('answers', done.result)


class ConnectedTeacherTests(BuildFixture):
    """The strongest teacher is a connected provider, so a build has to be able to talk to one."""

    def setUp(self):
        super().setUp()
        owner, self.received, self.failures, self.cut = self, [], 0, 0

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                from modelanvil.builds.tests import fake_chat
                body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                owner.received.append(body)
                if owner.failures:
                    owner.failures -= 1
                    self.send_response(503); self.end_headers(); return
                text = fake_chat()(body['messages'], body['max_tokens'], body['temperature'])
                self.send_response(200); self.send_header('Content-Type', 'text/event-stream'); self.end_headers()
                for chunk in ({'choices': [{'delta': {'content': text}, 'finish_reason': None}]}, {'choices': [{'delta': {}, 'finish_reason': 'stop'}]},
                              {'choices': [], 'usage': {'prompt_tokens': 5, 'completion_tokens': 2, 'total_tokens': 7}}):
                    if owner.cut and chunk['choices'] and chunk['choices'][0]['finish_reason']:
                        owner.cut -= 1
                        return  # the answer began and the connection ends before it is complete
                    self.wfile.write(('data: ' + json.dumps({**chunk, 'model': 'big-teacher'}) + '\r\n\r\n').encode())
                self.wfile.write(b'data: [DONE]\r\n\r\n')
        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close); self.addCleanup(server.shutdown)
        scope = f'{self.tenant.pk}:{self.project.pk}'
        override = override_settings(
            MODELANVIL_EXTERNAL_PROVIDERS={scope: {'teacher': {'name': 'Connected teacher', 'model': 'big-teacher', 'credential_id': 'key',
                                                               'endpoint': f'http://127.0.0.1:{server.server_port}/v1/chat/completions'}}},
            MODELANVIL_EXTERNAL_PROVIDER_KEYS={scope: {'key': 'not-a-real-key'}})
        override.enable(); self.addCleanup(override.disable)
        from modelanvil.runners import external_inference
        self.target = self.teacher = external_inference.installed_targets(self.tenant.pk, self.project.pk)[0]['id']
        response = self.client.put('/api/v1/privacy/', {'offline': False, 'acquisition_origins': [], 'measurement_retention_days': 30,
                                                        'external_generation_targets': [self.target]}, format='json')
        self.assertEqual(response.status_code, 200, response.content)

    def test_a_connected_teacher_writes_the_examples(self):
        build = pipeline.advance(self.start().pk)
        self.assertEqual((build.status, build.step, build.error), ('running', 'approve', ''))
        self.assertEqual(build.teacher_model, self.target)
        self.assertEqual(sum(e['status'] == 'verified' for e in build.test_examples), 30)

    def test_chat_without_a_device_reaches_the_provider(self):
        body = {'model': self.target, 'messages': [{'role': 'user', 'content': 'hello'}]}
        self.assertEqual(self.client.post('/api/v1/inference/chat/completions', body, format='json').status_code, 200)
        self.assertEqual(self.client.post('/api/v1/inference/chat/completions', {**body, 'device': 'cpu'}, format='json').status_code, 400)

    def test_a_provider_hiccup_does_not_end_the_night(self):
        started = self.start()
        self.failures = 2
        with patch.object(asking, 'RETRY_SECONDS', (0, 0, 0)):
            build = pipeline.advance(started.pk)
        self.assertEqual((build.step, build.error), ('approve', ''))

    def test_a_provider_that_stays_down_fails_with_its_reason(self):
        started = self.start()
        self.failures, self.received = 1000, []
        with patch.object(asking, 'RETRY_SECONDS', (0, 0, 0)):
            build = pipeline.advance(started.pk)
        self.assertEqual(build.status, 'failed')
        self.assertIn('External generation failed', build.error)
        self.assertEqual(len(self.received), 4)

    def test_every_call_is_recorded_with_its_failures_and_retries_and_without_text(self):
        started = self.start()
        # The test message before the start left this computer too, so it is on record, with none of the build's text.
        (testing,) = started.sent['calls']
        self.assertEqual((testing['purpose'], testing['calls'], testing['kinds']), ('testing', len(self.received), []))
        self.assertNotIn('Sort support tickets', json.dumps(self.received))
        self.received.clear()
        self.failures = 2
        with patch.object(asking, 'RETRY_SECONDS', (0, 0, 0)):
            build = pipeline.advance(started.pk)
        self.assertEqual((build.step, build.error), ('approve', ''))
        shown = self.client.get(f'/api/v1/model-builds/{build.build_id}/').data['sent']
        _, writing, checking = shown['calls']
        self.assertEqual((shown['state'], writing['purpose'], checking['purpose']), ('sent', 'writing', 'checking'))
        # The provider's own count is the truth here: nothing it received is missing.
        checks = sum('careful reviewer' in body['messages'][0]['content'] for body in self.received)
        self.assertEqual((writing['calls'], checking['calls']), (len(self.received) - checks, checks))
        self.assertGreater(checks, 30)
        self.assertEqual((writing['failed'], writing['retries'], checking['failed'], checking['retries']), (2, 2, 0, 0))
        self.assertEqual((writing['host'], writing['model'], writing['upstream_model']), ('127.0.0.1', 'Connected teacher', 'big-teacher'))
        self.assertEqual(writing['kinds'], ['description', 'rules', 'labels', 'examples'])
        self.assertLessEqual(writing['first_at'], checking['last_at'])
        text = json.dumps(shown)
        for secret in (build.spec['description'], *build.spec['labels'], *(e['input'] for e in build.examples), 'not-a-real-key'):
            self.assertNotIn(secret, text)

    def test_an_answer_that_breaks_off_counts_as_failed(self):
        started = self.start()
        self.cut = 1
        build = pipeline.advance(started.pk)
        self.assertEqual((sum(row['calls'] for row in build.sent['calls']), sum(row['failed'] for row in build.sent['calls'])), (len(self.received), 1))

    def test_a_call_cut_short_by_a_stop_is_already_on_record(self):
        from modelanvil.runners import external_inference
        build = self.start()
        self.received.clear()
        with patch.object(external_inference, '_send', side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            pipeline.advance(build.pk)
        build.refresh_from_db()
        self.assertEqual([(row['calls'], row['failed']) for row in build.sent['calls'] if row['purpose'] != 'testing'], [(1, 1)])
        self.assertEqual(self.received, [])

    def test_carrying_on_keeps_the_record_and_adds_its_own_test_message(self):
        started = self.start()
        self.failures = 1000
        with patch.object(asking, 'RETRY_SECONDS', (0, 0, 0)):
            pipeline.advance(started.pk)
        self.failures = 1
        with patch.object(asking, 'RETRY_SECONDS', (0, 0, 0)):
            response = self.client.post(f'/api/v1/model-builds/{started.build_id}/resume/', {}, format='json')
        self.assertEqual(response.status_code, 200, response.content)
        testing, writing = response.data['sent']['calls']
        self.assertEqual((testing['calls'], testing['failed'], testing['retries']), (3, 1, 1))
        self.assertEqual((testing['calls'] + writing['calls'], writing['failed']), (len(self.received), writing['calls']))

    def test_a_provider_that_is_down_is_refused_before_the_build_starts(self):
        self.failures = 1000
        spec = {**model_spec.draft('Sort support tickets into billing, bugs and other')['spec'], 'examples': 24}
        with patch.object(asking, 'RETRY_SECONDS', (0, 0, 0)):
            response = self.client.post('/api/v1/model-builds/', {'spec': spec, 'teacher_model': self.target}, format='json')
        self.assertEqual(response.status_code, 400)
        self.assertRegex(response.json()['error']['details'][0]['message'],
                         r'^The teacher model Connected teacher did not answer a test message.* It said: External generation failed; check the selected [^\[{]*$')
        self.assertEqual(len(self.received), 2)
        self.assertFalse(ModelBuild.all_objects.exists())
