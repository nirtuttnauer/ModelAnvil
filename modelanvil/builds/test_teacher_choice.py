"""The teacher choice: a build asks who writes its examples, saves the answer and never swaps it."""
from contextlib import contextmanager
from unittest.mock import patch

from django.test import SimpleTestCase, TestCase, override_settings
from rest_framework.test import APIClient

from modelanvil.builds import asking, pipeline, progress, sent, teachers
from modelanvil.builds.models import ModelBuild
from modelanvil.builds.tests import fake_chat
from modelanvil.core.models import ProjectPrivacyPolicy
from modelanvil.core.tenancy import reset_context
from modelanvil.identity.models import ApiKey, Project, Role, Team, Tenant, generate_api_key
from modelanvil.runners import external_inference, model_spec
from modelanvil.runners.models import Model, ModelVersion, TokenizerVersion
from modelanvil.runners.training.managed import training_allowance

LISTING = '/api/v1/model-builds/'


def listing(*models):
    return type('Ctx', (), {'ok': lambda self, *a, **k: {'data': list(models)}})()


NEAR = {'id': 'near', 'name': 'Near-1B'}
FAR = {'id': 'far', 'name': 'Far Model', 'owned_by': 'external-provider'}


class LocalTeacherTests(SimpleTestCase):
    def build(self, **fields):
        return ModelBuild(plan={'base_model': {'name': 'SmolLM2-1.7B-Instruct'}},
                          **{'teacher_choice': {'where': 'this_computer', 'model': '', 'name': '', 'receives': []}, **fields})

    def test_this_computer_uses_its_largest_untrained_model_and_warns_when_it_is_the_trained_one(self):
        local = [{'id': 'small', 'name': 'SmolLM2-360M-Instruct'}, {'id': 'big', 'name': 'SmolLM2-1.7B-Instruct'},
                 {'id': 'mine', 'name': 'triage-7B', 'training_run_id': 'r1'}, {'id': 'built', 'name': 'sorter-7B', 'made_here': True}, {'id': 'triage', 'name': 'triage-7B', 'deployment': {'name': 'triage'}}]
        model, note = pipeline.pick_teacher(listing(*local, FAR), self.build())
        self.assertEqual(model, 'big')
        self.assertIn('same model being trained', note)
        self.assertEqual(pipeline.size_in_name('Qwen2.5-0.5B'), 0.5e9)

    def test_no_local_model_stops_the_build_instead_of_going_outside(self):
        with self.assertRaisesMessage(progress.StepError, 'there is no chat model here to write the examples'):
            pipeline.pick_teacher(listing(FAR), self.build())

    def test_a_removed_local_model_stops_the_build(self):
        chosen = {'where': 'this_computer', 'model': 'gone', 'name': 'Gone-3B', 'receives': []}
        with self.assertRaisesMessage(progress.StepError, 'Gone-3B cannot be used on this computer any more'):
            pipeline.pick_teacher(listing(NEAR, FAR), self.build(teacher_choice=chosen))
        # The same after a restart, when an earlier step already settled on a model.
        with self.assertRaises(progress.StepError):
            pipeline.pick_teacher(listing(NEAR, FAR), self.build(teacher_model='gone'))
        self.assertEqual(pipeline.pick_teacher(listing(NEAR, FAR), self.build(teacher_model='near'))[0], 'near')

    def test_a_build_from_before_the_choice_was_saved_stays_here_or_stops(self):
        old = self.build(teacher_choice={})
        self.assertEqual(pipeline.pick_teacher(listing(NEAR, FAR), old)[0], 'near')
        for fields in ({'teacher_model': 'far'}, {'plan': {'teacher': {'id': 'far', 'name': 'Far Model', 'outside': True}}}):
            with self.subTest(fields=fields), self.assertRaisesMessage(progress.StepError, 'Start it again and choose who writes the examples'):
                build = self.build(teacher_choice={}, **{k: v for k, v in fields.items() if k != 'plan'})
                build.plan = fields.get('plan', build.plan)
                pipeline.pick_teacher(listing(NEAR, FAR), build)


@override_settings(ALLOWED_HOSTS=['testserver'])
class ChoiceFixture(TestCase):
    """With real installed providers; nothing here opens a connection."""

    def setUp(self):
        reset_context(); self.addCleanup(reset_context)
        self.tenant = Tenant.objects.create(name='Choice', slug='choice')
        team = Team.all_objects.create(tenant_id=self.tenant.pk, name='Choice', slug='choice')
        self.project = Project.all_objects.create(tenant_id=self.tenant.pk, team=team, name='Choice', slug='choice')
        secret, hashed = generate_api_key()
        ApiKey.objects.create(tenant=self.tenant, name='engineer', role=Role.ENGINEER, secret_hash=hashed)
        self.client = APIClient()
        self.client.credentials(HTTP_AUTHORIZATION=f'Bearer {secret}', HTTP_X_PROJECT_ID=str(self.project.pk))
        training_allowance(self.tenant.pk, allow_new=True)
        self.spec = {**model_spec.draft('Sort support tickets into billing, bugs and other')['spec'], 'examples': 24}
        self.install('https://api.provider.example/v1/chat/completions')
        self.target = external_inference.installed_targets(self.tenant.pk, self.project.pk)[0]['id']
        self.allow(self.target)
        ready = patch.object(pipeline, 'check_start', return_value=[])  # tested in test_needs.py; here no model answers
        ready.start(); self.addCleanup(ready.stop)

    def install(self, endpoint):
        scope = f'{self.tenant.pk}:{self.project.pk}'
        override = override_settings(
            MODELANVIL_EXTERNAL_PROVIDERS={scope: {'teacher': {'name': 'Far Model', 'model': 'far-1', 'credential_id': 'key', 'endpoint': endpoint}}},
            MODELANVIL_EXTERNAL_PROVIDER_KEYS={scope: {'key': 'not-a-real-key'}})
        override.enable(); self.addCleanup(override.disable)

    def allow(self, *targets, offline=False):
        ProjectPrivacyPolicy.all_objects.update_or_create(tenant_id=self.tenant.pk, project_id=self.project.pk, defaults={
            'external_generation_targets': list(targets), 'offline': offline, 'acquisition_origins': [], 'measurement_retention_days': 30})

    def post(self, **extra):
        return self.client.post(LISTING, {'spec': self.spec, 'review': 'skip', **extra}, format='json')

    def start(self, teacher):
        response = self.post(teacher_model=teacher)
        self.assertEqual(response.status_code, 201, response.content)
        return ModelBuild.all_objects.get(build_id=response.data['build_id']), response.data

    def advance(self, build, chat=None):
        with patch.object(asking, 'chat_with', return_value=chat or fake_chat()) as asked, patch.object(asking, 'gpu_for', return_value=None):
            pipeline.advance(build.pk)
        build.refresh_from_db()
        return asked


class TeacherChoiceTests(ChoiceFixture):
    def test_the_list_of_models_says_which_were_made_here_even_without_a_training_run(self):
        model = Model.all_objects.create(tenant_id=self.tenant.pk, project=self.project, name='sorter')
        tokenizer = TokenizerVersion.all_objects.create(tenant_id=self.tenant.pk, project=self.project, name='t', vocabulary_size=1, configuration_digest='1' * 64)
        added, built, aligned = (ModelVersion.all_objects.create(tenant_id=self.tenant.pk, project=self.project, model=model, tokenizer=tokenizer, revision_no=n,
            architecture_ref='modelanvil.safetensors.v1', metadata={'imported': True, **extra}) for n, extra in ((1, {}), (2, {}), (3, {'source_run_id': 'gone'})))
        ModelBuild.objects.create(tenant_id=self.tenant.pk, project=self.project, name='sorter', spec={}, output_version=built)
        chat = {'chat': {'eligible': True, 'devices': ['cpu'], 'max_tokens': 32, 'context_limit': 64}}
        with patch('modelanvil.runners.capabilities.model_capabilities', return_value=chat):
            listed = {row['id']: row for row in self.client.get('/api/v1/inference/models/').data['data'] if row['owned_by'] == 'modelanvil'}
        self.assertEqual([listed[str(one.model_version_id)]['made_here'] for one in (added, built, aligned)], [False, True, True])
        self.assertIsNone(listed[str(built.model_version_id)]['training_run_id'])

    def test_a_start_without_a_choice_is_refused_with_the_options(self):
        for body in ({}, {'teacher_model': ''}):
            refused = self.post(**body)
            self.assertEqual(refused.status_code, 400)
            said = refused.content.decode()
            for words in ('this_computer', self.target, 'Far Model', 'api.provider.example receives the description, its rules, its labels, every example'):
                self.assertIn(words, said)
        self.assertFalse(ModelBuild.all_objects.exists())

    def test_the_draft_lists_the_choice_even_with_one_outside_teacher_and_plans_for_none(self):
        draft = self.client.post('/api/v1/model-specs/draft/', {'spec': self.spec}, format='json').json()
        self.assertEqual([item['id'] for item in draft['teachers']], ['this_computer', self.target])
        self.assertIsNone(draft['plan']['teacher'])
        self.assertNotIn('Far Model', str(draft['plan']))
        far = draft['teachers'][1]
        self.assertEqual((far['provider'], far['host'], far['receives']),
                         ('api.provider.example', 'api.provider.example', ['description', 'rules', 'labels', 'examples']))
        self.assertEqual((far['terms']['reviewed'], far['terms']['learns_from_prompts'], far['terms']['limits_training']), (False, 'unknown', 'unknown'))
        self.assertEqual(draft['teachers'][0]['model_terms'], {})
        self.assertNotIn('not-a-real-key', str(draft))
        chosen = self.client.post('/api/v1/model-specs/draft/', {'spec': self.spec, 'teacher_model': self.target}, format='json').json()['plan']
        self.assertEqual(chosen['teacher'], {'id': self.target, 'name': 'Far Model', 'outside': True, 'provider': 'api.provider.example'})
        self.assertIn('every example it writes are sent to api.provider.example', chosen['steps'][0]['detail'])

    def test_the_choice_is_saved_with_its_destination_and_what_is_sent(self):
        build, data = self.start(self.target)
        self.assertEqual({key: data['teacher_choice'][key] for key in ('where', 'model', 'name', 'host', 'upstream_model', 'receives')},
                         {'where': 'outside', 'model': self.target, 'name': 'Far Model', 'host': 'api.provider.example', 'upstream_model': 'far-1',
                          'receives': ['description', 'rules', 'labels', 'examples']})
        _, near = self.start('this_computer')
        self.assertEqual((near['teacher_choice']['where'], near['teacher_choice']['receives']), ('this_computer', []))
        self.assertFalse(near['plan']['teacher']['outside'])

    def test_an_older_build_shows_the_choice_as_not_recorded(self):
        build, _ = self.start('this_computer')
        ModelBuild.all_objects.filter(pk=build.pk).update(teacher_choice={}, status='completed')
        self.assertEqual(self.client.get(f'{LISTING}{build.build_id}/').data['teacher_choice'], {'where': 'not_recorded'})

    def test_a_model_that_is_not_allowed_or_unknown_is_refused(self):
        self.allow()
        self.assertIn('not allowed in this project', self.post(teacher_model=self.target).content.decode())
        for unknown in ('nonsense', '00000000-0000-0000-0000-000000000000'):
            self.assertIn('is not a teacher in this project', self.post(teacher_model=unknown).content.decode())
        self.assertFalse(ModelBuild.all_objects.exists())

    def test_a_local_build_with_only_an_outside_model_stops_and_asks_nobody(self):
        build, _ = self.start('this_computer')
        asked = self.advance(build)
        asked.assert_not_called()
        self.assertEqual((build.status, build.step), ('failed', 'test'))
        self.assertIn('This build stays on this computer', build.error)

    def test_an_outside_teacher_that_is_removed_stops_the_build_and_comes_back_on_resume(self):
        build, _ = self.start(self.target)
        self.allow()
        self.advance(build).assert_not_called()
        self.assertEqual(build.status, 'failed')
        self.assertIn('Far Model, the teacher chosen for this build, is not available in this project any more', build.error)
        self.allow(self.target)
        saved = build.teacher_choice
        self.assertEqual(self.client.post(f'{LISTING}{build.build_id}/resume/', {}, format='json').status_code, 200)
        self.assertEqual(self.advance(build).call_args.args[1], self.target)
        self.assertEqual((build.step, build.teacher_choice), ('approve', saved), build.error)

    def test_access_withdrawn_in_the_middle_of_an_answer_stops_the_build(self):
        def forbid(build):
            self.allow()

        def revoke(build):
            ApiKey.objects.filter(pk=ModelBuild.all_objects.get(pk=build.pk).agent_key_id).update(is_active=False)

        for name, withdraw in (('the teacher is no longer allowed', forbid), ("the build's access is taken away", revoke)):
            with self.subTest(name):
                self.allow(self.target)
                build, _ = self.start(self.target)
                asked, chat = [], fake_chat()

                @contextmanager
                def answer(value, messages, *, max_tokens, temperature, seed, build=build, asked=asked, chat=chat, withdraw=withdraw):
                    asked.append(messages)

                    def parts():
                        for word in chat(messages, max_tokens, temperature).split(' '):
                            yield {'text': f'{word} '}
                        if len(asked) == 5:
                            withdraw(build)
                        yield {'finish_reason': 'stop', 'usage': None, 'elapsed_seconds': 0.1, 'provider_model': None}
                    yield parts()

                with patch.object(external_inference, '_send', answer), patch.object(asking, 'gpu_for', return_value=None):
                    pipeline.advance(build.pk)
                build.refresh_from_db()
                self.assertEqual(build.status, 'failed', build.error)
                self.assertEqual(len(asked), 5)  # nothing more was sent, and the fifth answer was not used

    def test_a_teacher_that_moved_to_another_address_is_not_asked(self):
        build, _ = self.start(self.target)
        self.install('https://elsewhere.example/v1/chat/completions')
        self.advance(build).assert_not_called()
        self.assertIn('now goes to a different address or model', build.error)

    def test_a_restart_keeps_the_choice(self):
        build, _ = self.start(self.target)
        chat, calls = fake_chat(), []

        def stops_midway(*args):
            calls.append(1)
            if len(calls) == 32:
                raise KeyboardInterrupt
            return chat(*args)
        with self.assertRaises(KeyboardInterrupt):
            self.advance(build, stops_midway)
        build = ModelBuild.all_objects.get(pk=build.pk)
        self.assertEqual((build.teacher_choice['model'], len(build.test_examples)), (self.target, 10))
        self.assertEqual(self.advance(build).call_args.args[1], self.target)
        self.assertEqual(build.step, 'approve', build.error)

    def test_a_step_that_asks_another_model_is_refused_before_anything_is_sent(self):
        value = external_inference.resolve(self.target, self.tenant.pk, self.project.pk)
        ask = lambda: external_inference.session(value, [{'role': 'user', 'content': 'x'}], max_tokens=8, temperature=0, seed=1,  # noqa: E731
                                                 prompt_format='model', device='external').__enter__()
        near, far = self.start('this_computer')[0], self.start(self.target)[0]
        with patch('urllib.request.OpenerDirector.open', side_effect=OSError) as opened:
            with external_inference.only_target(teachers.allowed_target(near)), self.assertRaisesMessage(ValueError, 'Nothing was sent to Far Model'):
                ask()
            opened.assert_not_called()
            with external_inference.only_target(teachers.allowed_target(far)), self.assertRaisesMessage(ValueError, 'External generation failed'):
                ask()
            opened.assert_called_once()
            opened.reset_mock()
            value = {**value, 'credential_id': 'another-account'}
            with external_inference.only_target(teachers.allowed_target(far)), self.assertRaisesMessage(ValueError, 'Nothing was sent to Far Model'):
                ask()
            opened.assert_not_called()

    def test_every_step_of_a_build_runs_under_its_choice(self):
        seen = []
        build, _ = self.start('this_computer')
        with patch.object(pipeline.KINDS['test'], 'run', lambda b, ctx: seen.append(external_inference._only.get())):
            pipeline.advance(build.pk)
        self.assertEqual(seen, [None])

    def test_a_build_on_this_computer_says_nothing_was_sent_and_an_older_one_says_not_recorded(self):
        build, started = self.start('this_computer')
        self.assertEqual(started['sent'], {'state': 'nothing', 'calls': [], 'downloads': []})
        ModelBuild.all_objects.filter(pk=build.pk).update(sent={})
        build.refresh_from_db()
        self.assertIsNone(sent.recorder(build))  # counting from the middle would look complete
        self.assertEqual(self.client.get(f'{LISTING}{build.build_id}/').data['sent']['state'], 'not_recorded')

    def test_a_refused_call_is_not_counted_as_sent(self):
        build, _ = self.start('this_computer')
        value = external_inference.resolve(self.target, self.tenant.pk, self.project.pk)
        with external_inference.only_target(teachers.allowed_target(build), sent.recorder(build)), self.assertRaisesMessage(ValueError, 'Nothing was sent'):
            with external_inference.session(value, [], max_tokens=1, temperature=0, seed=0, prompt_format='model', device='external'):
                pass
        self.assertEqual(sent.shown(build)['state'], 'nothing')

    def test_published_model_files_are_listed_apart_from_calls(self):
        build, _ = self.start('this_computer')
        model = Model.all_objects.create(tenant_id=self.tenant.pk, project=self.project, name='Tiny')
        tokenizer = TokenizerVersion.all_objects.create(tenant_id=self.tenant.pk, project=self.project, name='Tiny', vocabulary_size=8)
        source = {'repo_id': 'example/tiny', 'revision': 'a' * 40}
        fetched, by_hand = (ModelVersion.all_objects.create(tenant_id=self.tenant.pk, project=self.project, model=model, tokenizer=tokenizer, revision_no=n,
                                                            metadata={'source': value}) for n, value in ((1, source), (2, {'local_snapshot_sha256': 'b'})))
        for version in (fetched, fetched, by_hand):
            sent.used_model(build, version.model_version_id)
        self.assertEqual(sent.shown(build), {'state': 'nothing', 'calls': [],
                                             'downloads': [{'name': 'example/tiny', 'revision': 'a' * 40, 'host': 'huggingface.co'}]})
