"""What a build needs from the computer: the estimate, and the checks when it starts, is carried on and before heavy steps."""
import errno
import ssl
from types import SimpleNamespace
from unittest.mock import patch
from urllib.error import URLError

from django.db import IntegrityError, OperationalError
from django.test import SimpleTestCase, TestCase
from django.utils import timezone
from rest_framework.test import APIClient

from modelanvil.agent_access import tools
from modelanvil.builds import asking, needs, pipeline, progress
from modelanvil.builds.steps import train
from modelanvil.builds.models import ModelBuild
from modelanvil.core.tenancy import reset_context
from modelanvil.identity.models import ApiKey, Project, Role, Team, Tenant, generate_api_key
from modelanvil.runners import external_inference, model_spec
from modelanvil.runners.disk_space import KEEP_FREE
from modelanvil.runners.training.managed import training_allowance

GB = 10**9
SMALL, LARGE = 269_060_552, 3_422_777_952  # the stored weights of the two base models


class EstimateTests(SimpleTestCase):
    def test_the_small_model_keeps_three_full_checkpoints(self):
        need = needs.estimate(SMALL)
        checkpoint = 6 * SMALL + 1024**2
        self.assertEqual((need.stays, need.temporary), (3 * checkpoint, checkpoint))
        self.assertAlmostEqual(need.disk / GB, 6.5, delta=0.1)

    def test_the_large_model_keeps_small_adapters_beside_one_copy(self):
        need = needs.estimate(LARGE)
        self.assertAlmostEqual(need.stays / GB, 0.65, delta=0.05)
        self.assertAlmostEqual(need.temporary / GB, 3.64, delta=0.05)

    def test_a_first_build_also_stores_the_base_model(self):
        for base in (SMALL, LARGE):
            self.assertEqual(needs.estimate(base, copied=False).stays - needs.estimate(base).stays, base)

    def test_a_connected_teacher_needs_nothing_and_a_large_local_one_does(self):
        for base in (SMALL, LARGE):
            connected, local = needs.estimate(base, 0), needs.estimate(base, LARGE)
            self.assertEqual(local.disk, max(connected.disk, LARGE), 'writing and training never hold their copies together')
            self.assertGreaterEqual(local.memory, needs.in_memory(LARGE))
            self.assertEqual(connected.memory, needs.in_memory(base))
        self.assertEqual(needs.estimate(SMALL, 20 * GB).disk, 20 * GB)

    def test_never_less_than_the_training_check_insists_on(self):
        """The preflight check asks for five checkpoints and, for an adapter, two copies of the base."""
        self.assertEqual(needs.estimate(SMALL, step='train').required, 5 * (6 * SMALL + 1024**2))
        self.assertEqual(needs.estimate(LARGE, step='train').required, 5 * (12 * needs.LARGE_ADAPTER + 1024**2) + 2 * LARGE)

    def test_the_blind_test_needs_only_its_copies(self):
        self.assertEqual(needs.estimate(SMALL, step='evaluate').stays, 0)
        self.assertLess(needs.estimate(LARGE, step='evaluate').disk, needs.estimate(LARGE, step='train').disk)


class ShortageTests(SimpleTestCase):
    need = needs.Need(stays=4 * GB, temporary=2 * GB, required=5 * GB, memory=8 * GB)

    def level(self, here, there=None, platform='linux', available=None):
        volumes = [(1, here * GB), (1, here * GB) if there is None else (2, there * GB)]
        with patch.object(needs, '_free', side_effect=volumes), patch.object(needs.sys, 'platform', platform), \
             patch('modelanvil.ops.system_monitor.memory_sample', return_value={'available_bytes': available}):
            return needs.shortage(self.need)

    def test_enough_tight_and_short(self):
        self.assertEqual(self.level(20), ('enough', 6 * GB + KEEP_FREE, 20 * GB))
        self.assertEqual(self.level(9)[0], 'tight')
        self.assertEqual(self.level(7.9)[0], 'short')

    def test_a_temporary_folder_on_another_disk_is_checked_by_itself(self):
        self.assertEqual(self.level(20, 1), ('short', 4 * GB, 1 * GB))
        self.assertEqual(self.level(6, 50)[0], 'short')
        self.assertEqual(self.level(20, 50)[0], 'enough')

    def test_missing_memory_becomes_swap_on_a_mac_only(self):
        self.assertEqual(self.level(20, platform='darwin', available=3 * GB)[1], (6 + 5) * GB + KEEP_FREE)
        self.assertEqual(self.level(20, platform='darwin', available=30 * GB)[1], 6 * GB + KEEP_FREE)
        self.assertEqual(self.level(20, platform='darwin')[1], 6 * GB + KEEP_FREE)
        self.assertEqual(self.level(20, available=3 * GB)[1], 6 * GB + KEEP_FREE)


class StartTests(TestCase):
    def setUp(self):
        reset_context()
        self.tenant = Tenant.objects.create(name='Needs', slug='needs')
        team = Team.all_objects.create(tenant_id=self.tenant.pk, name='Needs', slug='needs')
        self.project = Project.all_objects.create(tenant_id=self.tenant.pk, team=team, name='Needs', slug='needs')
        secret, hashed = generate_api_key()
        self.key = ApiKey.objects.create(tenant=self.tenant, name='engineer', role=Role.ENGINEER, secret_hash=hashed)
        self.client = APIClient()
        self.client.credentials(HTTP_AUTHORIZATION=f'Bearer {secret}', HTTP_X_PROJECT_ID=str(self.project.pk))
        self.spec = model_spec.draft('Sort support tickets into billing, bugs and other')['spec']
        training_allowance(self.tenant.pk, allow_new=True)
        self.models = [{'id': 'local', 'name': 'Big Local 3B', 'devices': ['cpu']}]
        self.free, self.memory = 100 * GB, 64 * GB
        real_ok = tools.Context.ok
        patches = (
            patch.object(tools.Context, 'ok', lambda ctx, method, path, *args, **kwargs: {'data': self.models} if path == '/inference/models/'
                         else real_ok(ctx, method, path, *args, **kwargs)),
            patch.object(needs, '_free', side_effect=lambda path: (1, self.free)),
            patch.object(needs, 'teacher_files', side_effect=lambda *args: LARGE),
            patch.object(needs, 'base_model', return_value=(SMALL, True)),
            patch('modelanvil.ops.system_monitor.memory_sample', side_effect=lambda: {'available_bytes': self.memory}),
            patch.object(asking, 'RETRY_SECONDS', (0, 0, 0)),
        )
        for patcher in patches:
            patcher.start()
            self.addCleanup(patcher.stop)

    def start(self, **extra):
        return self.client.post('/api/v1/model-builds/', {'spec': self.spec, 'teacher_model': 'this_computer', **extra}, format='json')

    def refused(self, *words, **extra):
        response = self.start(**extra)
        self.assertEqual(response.status_code, 400)
        text = response.content.decode()
        for word in words:
            self.assertIn(word, text)
        self.assertFalse(ModelBuild.all_objects.exists())
        self.assertFalse(ApiKey.objects.filter(is_active=True).exclude(pk=self.key.pk).exists(), 'a refused build keeps no key')

    def test_enough_room_starts_without_a_word(self):
        response = self.start()
        self.assertEqual(response.status_code, 201, response.content)
        self.assertNotIn('start_warnings', response.json()['result'])

    def test_tight_starts_with_the_figures(self):
        self.free = 11 * GB
        warning, = self.start().json()['result']['start_warnings']
        self.assertIn('Disk space is tight', warning)
        self.assertIn('11.0 GB is free', warning)

    def test_too_little_disk_is_refused_with_the_need_the_room_and_the_fix(self):
        self.free = 3 * GB
        self.refused('needs about 10.1 GB of free disk space', '3.0 GB is free', 'Free up space')

    def test_low_memory_names_the_teacher_and_a_way_out(self):
        self.memory = 4 * GB
        with patch.object(needs.sys, 'platform', 'linux'):
            warning, = self.start().json()['result']['start_warnings']
        for words in ('Big Local 3B', '7.8 GB', '4.0 GB', 'smaller or connected teacher'):
            self.assertIn(words, warning)

    def test_no_teacher_or_one_that_is_gone_is_refused(self):
        self.refused('is not a teacher in this project', teacher_model='gone')
        with patch.object(needs, 'teacher_files', side_effect=ValueError('Model artifact bytes are unavailable.')):
            self.refused('Big Local 3B cannot be used')
        self.models = []
        self.refused('there is no chat model here to write the examples')

    def test_a_connected_teacher_must_answer_one_message(self):
        self.models = [{'id': 'far', 'name': 'Far Model', 'owned_by': 'external-provider'}]
        self.memory = 1 * GB  # says nothing about a teacher that runs elsewhere
        far = {'id': 'far', 'name': 'Far Model', 'model': 'far-1', 'endpoint': 'https://api.provider.example/v1/chat/completions', 'credential_id': 'key'}
        allowed = []
        def answer(*args):
            allowed.append(external_inference._only.get())
            return {}
        with patch.object(external_inference, 'catalog', return_value=[far]), patch.object(needs.sys, 'platform', 'linux'):
            with patch.object(tools, '_chat', side_effect=tools.ToolError('External generation failed')) as chat:
                self.refused('Far Model did not answer a test message', 'choose another teacher', teacher_model='far')
                self.assertEqual(chat.call_count, 2)
            with patch.object(tools, '_chat', side_effect=[tools.ToolError('External generation failed'), {}]):
                self.assertEqual(self.start(teacher_model='far').status_code, 201)
            with patch.object(tools, '_chat', side_effect=answer):
                self.assertEqual(self.start(teacher_model='far').status_code, 201)
            self.assertEqual(allowed, [(far['endpoint'], 'far-1', 'key')])  # nothing else can be reached by the test message
            with patch.object(tools, '_chat', side_effect=tools.ToolError('The model is busy')) as chat:
                response = self.start(teacher_model='far')
        self.assertEqual((response.status_code, chat.call_count), (201, 1))
        self.assertNotIn('start_warnings', response.json()['result'])

    def test_an_agent_gets_the_same_reason(self):
        self.free = 3 * GB
        from modelanvil.agent_access.dispatch import Dispatcher
        ctx = tools.Context(dispatcher=Dispatcher(asking._Outer('localhost'), agent_key_id=self.key.pk, project_id=self.project.pk), project_id=str(self.project.pk))
        with self.assertRaises(tools.ToolError) as refusal:
            tools.start_model_build(ctx, {'spec': self.spec, 'teacher_model': 'this_computer'})
        self.assertIn('needs about 10.1 GB of free disk space and 3.0 GB is free', refusal.exception.message)
        self.free, self.memory = 11 * GB, 64 * GB
        self.assertIn('Disk space is tight', tools.start_model_build(ctx, {'spec': self.spec, 'teacher_model': 'this_computer'})['warnings'][0])

    def test_carrying_on_checks_the_steps_that_are_left(self):
        build = ModelBuild.all_objects.get(build_id=self.start().json()['build_id'])
        build.status, build.step, build.error, build.finished_at = 'failed', 'train', 'It stopped.', timezone.now()
        for item in build.steps[:3]:
            item['state'] = 'done'
        build.save()
        url = f'/api/v1/model-builds/{build.build_id}/resume/'
        self.models, self.free = [], 3 * GB  # the examples are written, so no teacher is needed any more
        refused = self.client.post(url, {}, format='json')
        self.assertEqual(refused.status_code, 400)
        self.assertIn('3.0 GB is free', refused.content.decode())
        build.refresh_from_db()
        self.assertEqual((build.status, build.error), ('failed', 'It stopped.'))
        self.free = 100 * GB
        self.assertEqual(self.client.post(url, {}, format='json').json()['status'], 'running')
        self.assertEqual(self.client.post(url, {}, format='json').status_code, 400)
        build.refresh_from_db()
        self.assertTrue(build.agent_key.is_active)

    def test_a_full_disk_pauses_training_and_the_blind_test_until_there_is_room(self):
        build = ModelBuild.all_objects.get(build_id=self.start().json()['build_id'])
        for step, fields in (('train', {'dataset_revision': 7}), ('evaluate', {'result': {'trained_model': 'a', 'base_model': 'b'}, 'test_cases': [{'input': 'x', 'expected': 'bugs'}]})):
            with self.subTest(step=step), patch.object(tools, 'start_fine_tune', return_value={'run': {'run_id': 'r1'}, 'steps': 3}) as train, \
                 patch.object(asking, 'gpu_for', return_value=None), \
                 patch.object(asking, 'chat_with', return_value=lambda *args: 'bugs') as chat:
                ModelBuild.all_objects.filter(pk=build.pk).update(status='running', step=step, claimed_until=None, **fields)
                self.free = GB // 2
                for _ in range(3):
                    self.assertIsNone(pipeline.advance(build.pk))
                build.refresh_from_db()
                note = progress.step_of(build, step)['note']
                self.assertEqual(build.status, 'running')
                self.assertIn('Waiting for disk space', note)
                self.assertIn('0.5 GB is free', note)
                train.assert_not_called()
                chat.assert_not_called()
                self.free = 100 * GB
                with self.assertLogs('modelanvil.builds.progress', 'INFO'):
                    self.assertIsNotNone(pipeline.advance(build.pk))
                build.refresh_from_db()
                self.assertNotIn('Waiting for disk', progress.step_of(build, step)['note'])
                self.assertEqual(train.call_count if step == 'train' else bool(chat.call_count), 1)

    def test_an_unplugged_drive_pauses_a_build_and_training_starts_again_when_it_is_back(self):
        from modelanvil.runners.models import TrainingRun
        build = ModelBuild.all_objects.get(build_id=self.start().json()['build_id'])
        ModelBuild.all_objects.filter(pk=build.pk).update(status='running', step='train', dataset_revision=7, training_run=str(build.build_id), claimed_until=None)
        failed = SimpleNamespace(exists=lambda: True)
        with patch.object(needs, 'files_away', return_value=True), patch.object(TrainingRun.all_objects, 'filter', return_value=failed), \
                patch.object(tools, 'get_training_run') as look:
            self.assertIsNone(pipeline.advance(build.pk))
            look.assert_not_called()
        build.refresh_from_db()
        self.assertEqual((build.status, build.training_run), ('running', ''))
        self.assertIn('Waiting for the drive', progress.step_of(build, 'train')['note'])
        self.free = 100 * GB
        with patch.object(tools, 'start_fine_tune', return_value={'run': {'run_id': 'r2'}, 'steps': 3}), self.assertLogs('modelanvil.builds.progress', 'INFO'):
            self.assertIsNotNone(pipeline.advance(build.pk))
        build.refresh_from_db()
        self.assertEqual(build.training_run, 'r2')

    def test_a_drive_unplugged_in_the_middle_of_a_step_is_a_pause(self):
        build = ModelBuild.all_objects.get(build_id=self.start().json()['build_id'])
        ModelBuild.all_objects.filter(pk=build.pk).update(status='running', step='evaluate', claimed_until=None)
        away = []

        def unplugged(b, ctx):
            away.append(True)
            raise tools.ToolError('Model artifact bytes are unavailable.', status=400)
        with patch.object(needs, 'files_away', lambda: bool(away)), patch.object(pipeline.KINDS['evaluate'], 'run', unplugged):
            self.assertIsNone(pipeline.advance(build.pk))
        build.refresh_from_db()
        self.assertEqual(build.status, 'running')
        self.assertIn('Waiting for the drive', progress.step_of(build, 'evaluate')['note'])

    def test_on_a_nearly_full_disk_only_a_failed_write_waits_for_room(self):
        self.free = 0
        for exc, waits in ((OperationalError('disk I/O error'), True), (OSError(errno.EIO, 'Input/output error'), True),
                           (RuntimeError('database or disk is full'), True), (progress.StepError('Only 3 examples passed review.'), False),
                           (tools.ToolError('That model is no longer here.', status=404), False),
                           (tools.ToolError('Queueing failed (HTTP 500): Internal error.', status=500), True), (FileNotFoundError(errno.ENOENT, 'No such file'), False),
                           (URLError('unreachable'), False), (ssl.SSLError(1, 'bad certificate'), False), (IntegrityError('UNIQUE constraint failed'), False),
                           (OperationalError('server closed the connection unexpectedly'), False), (OperationalError('database is locked'), False),
                           (OperationalError('could not extend file: No space left on device'), True),
                           (KeyError('labels'), False)):
            with self.subTest(exc=repr(exc)):
                self.assertEqual(needs.is_full(exc), waits)

    def test_a_cancel_on_a_full_disk_is_a_cancel(self):
        build = ModelBuild.all_objects.get(build_id=self.start().json()['build_id'])
        ModelBuild.all_objects.filter(pk=build.pk).update(status='running', step='train', training_run='r1')

        def cancelled_meanwhile(b, ctx):
            ModelBuild.all_objects.filter(pk=b.pk).update(status='cancelled')
            raise OperationalError('database or disk is full')
        with patch.object(pipeline.KINDS['train'], 'run', cancelled_meanwhile), patch.object(train, 'stop_training') as stop:
            pipeline.advance(build.pk)
        build.refresh_from_db()
        self.assertEqual((build.status, progress.step_of(build, 'train')['state']), ('cancelled', 'skipped'))
        stop.assert_called_once()


class TeacherFilesTests(SimpleTestCase):
    def test_the_size_counts_every_file(self):
        files = {'model.safetensors': {'byte_size': 5}, 'tokenizer.json': {'byte_size': 2}}
        from modelanvil.runners import inference
        from modelanvil.runners.models import ModelVersion
        found = SimpleNamespace(select_related=lambda *a: SimpleNamespace(filter=lambda **k: SimpleNamespace(first=lambda: 'version')))
        with patch.object(ModelVersion, 'all_objects', found), patch.object(inference, 'snapshot', return_value={'files': files}), \
             patch.object(inference, '_check_records') as check:
            self.assertEqual(needs.teacher_files('id', 't', 'p'), 7)
        check.assert_called_once()
