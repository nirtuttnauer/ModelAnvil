"""Model builds: the server-side teacher, the step runner and the API."""
import itertools
import json
import re
from datetime import timedelta
from unittest.mock import patch

from django.test import SimpleTestCase, TestCase, override_settings
from django.utils import timezone
from rest_framework.test import APIClient

from modelanvil.builds import pipeline, teacher
from modelanvil.builds.models import ModelBuild
from modelanvil.core.tenancy import reset_context
from modelanvil.identity.models import ApiKey, Project, Role, Team, Tenant, generate_api_key
from modelanvil.runners import model_spec

WORDS = itertools.count()


def fake_chat(trained=True):
    """A stand-in teacher: messages carry their label as [label], reviewers read it back."""
    def chat(messages, max_tokens, temperature):
        system, user = messages[0]['content'], messages[-1]['content']
        if 'diverse test data' in system:
            return json.dumps([{'name': 'tone', 'values': ['angry', 'calm']}, {'name': 'channel', 'values': ['email', 'chat']}])
        if 'one realistic user message' in system:
            label = re.search(r'correct label is "([^"]+)"', user)
            n = next(WORDS)
            return f'[{label.group(1) if label else "help"}] case{n} alpha{n} beta{n} gamma{n}'
        if 'careful reviewer' in system:
            label = re.search(r'Message:\n\[([^\]]+)\]', user)
            return f'LABEL: {label.group(1) if label else "pass"}\nREASON: fits'
        if system.startswith('You are an assistant'):
            return 'Sure, here is how.'
        label = re.search(r'^\[([^\]]+)\]', user)
        return label.group(1) if trained and label else 'not sure'
    return chat


class TeacherTests(SimpleTestCase):
    brief = {'mode': 'label', 'task': 'Sort tickets', 'rules': '', 'labels': ['billing', 'bugs', 'other'], 'language': 'English', 'count': 24}

    def test_writes_balanced_verified_examples(self):
        written = teacher.write_examples(self.brief, fake_chat())
        kept = [e for e in written['examples'] if e['status'] == 'verified']
        self.assertEqual(len(kept), 24)
        self.assertEqual({e['target'] for e in kept}, {'billing', 'bugs', 'other'})
        self.assertTrue(all(e['answer'] == e['target'] for e in kept))

    def test_rejects_examples_reviewers_disagree_with(self):
        def doubtful(messages, max_tokens, temperature):
            return 'LABEL: other\nREASON: unclear' if 'careful reviewer' in messages[0]['content'] else fake_chat()(messages, max_tokens, temperature)
        examples = teacher.write_examples(self.brief, doubtful)['examples']
        self.assertTrue(all(e['status'] == 'verified' for e in examples if e['target'] == 'other'))
        self.assertTrue(all(e['status'] == 'rejected' and e['rewritten'] for e in examples if e['target'] != 'other'))

    def test_hold_out_keeps_every_label_in_the_test(self):
        examples = teacher.write_examples(self.brief, fake_chat())['examples']
        train, test = teacher.hold_out(examples)
        self.assertEqual(len(test), 5)
        self.assertEqual(len(train) + len(test), 24)
        self.assertEqual({e['target'] for e in test}, {'billing', 'bugs', 'other'})

    def test_parse_verdict_matches_multiword_labels(self):
        self.assertEqual(teacher.parse_verdict('LABEL: Not urgent\nREASON: x', 'strict', ['urgent', 'not urgent'])['label'], 'not urgent')
        self.assertEqual(teacher.parse_verdict('LABEL: **pass**', 'lenient')['label'], 'pass')
        self.assertEqual(teacher.parse_verdict('maybe', 'lenient')['label'], 'unclear')

    def test_needs_dimensions_and_labels(self):
        with self.assertRaises(teacher.TeacherError):
            teacher.write_examples({**self.brief, 'labels': ['only']}, fake_chat())
        with self.assertRaises(teacher.TeacherError):
            teacher.write_examples(self.brief, lambda *args: 'no json here')

    def test_verdict_needs_a_clear_margin(self):
        case = lambda b, t: {'base_passed': b, 'trained_passed': t}  # noqa: E731
        self.assertEqual(pipeline.verdict([case(False, True)] * 4 + [case(True, True)] * 6)['outcome'], 'better')
        self.assertEqual(pipeline.verdict([case(False, True)] + [case(True, True)] * 9)['outcome'], 'unclear')
        self.assertEqual(pipeline.verdict([case(True, False)] * 3 + [case(False, False)] * 2)['outcome'], 'worse')


@override_settings(ALLOWED_HOSTS=['testserver'])
class BuildFlowTests(TestCase):
    def setUp(self):
        reset_context()
        self.tenant = Tenant.objects.create(name='Builds', slug='builds')
        team = Team.all_objects.create(tenant_id=self.tenant.pk, name='Builds', slug='builds')
        self.project = Project.all_objects.create(tenant_id=self.tenant.pk, team=team, name='Builds', slug='builds')
        secret, hashed = generate_api_key()
        ApiKey.objects.create(tenant=self.tenant, name='engineer', role=Role.ENGINEER, secret_hash=hashed)
        self.client = APIClient()
        self.client.credentials(HTTP_AUTHORIZATION=f'Bearer {secret}', HTTP_X_PROJECT_ID=str(self.project.pk))
        self.spec = model_spec.draft('Sort support tickets into billing, bugs and other')['spec']
        self.spec['examples'] = 24

    def start(self, **extra):
        response = self.client.post('/api/v1/model-builds/', {'spec': self.spec, **extra}, format='json')
        self.assertEqual(response.status_code, 201, response.data)
        return response.data

    def run_until(self, build_id, step=None, status=None, limit=20):
        for _ in range(limit):
            build = ModelBuild.all_objects.get(build_id=build_id)
            if (step and build.step == step) or (status and build.status == status):
                return build
            pipeline.advance(build.pk)
        self.fail(f'Build stopped at {build.step} ({build.status}): {build.error}')

    def test_a_build_runs_from_examples_to_deployment(self):
        from modelanvil.agent_access import tools
        data = self.start()
        self.assertEqual(data['status'], 'queued')
        self.assertEqual([s['id'] for s in data['steps']], list(pipeline.STEPS))
        key = ApiKey.objects.get(pk=ModelBuild.all_objects.get(build_id=data['build_id']).agent_key_id)
        self.assertEqual((key.project_id, key.role), (self.project.pk, Role.ENGINEER))
        self.assertIsNotNone(key.expires_at)
        runs = iter([{'status': 'running', 'current_step': 3, 'total_steps': 30}, {'status': 'completed', 'total_steps': 30, 'latest_loss': 0.4}])
        chats = {'teacher': fake_chat(), 'trained': fake_chat(), 'base': fake_chat(trained=False)}
        with patch.object(pipeline, 'pick_teacher', return_value='teacher'), \
             patch.object(pipeline, 'chat_with', side_effect=lambda ctx, model: chats[model]), \
             patch.object(pipeline, 'trained_models', return_value=('trained', 'base')), \
             patch.object(tools, 'upload_dataset', return_value={'revision': {'id': 7, 'row_count': 19}}) as upload, \
             patch.object(tools, 'start_fine_tune', return_value={'run': {'run_id': 'r1'}, 'steps': 30}) as start, \
             patch.object(tools, 'get_training_run', side_effect=lambda ctx, args: next(runs)), \
             patch.object(tools, 'deploy_model', return_value={}) as deploy:
            build = self.run_until(data['build_id'], status='waiting')
            self.assertEqual(build.step, 'approve')
            self.assertEqual(len(build.test_cases), 5)
            self.assertIsNone(pipeline.advance(build.pk))  # waiting on a person is not work
            detail = self.client.get(f'/api/v1/model-builds/{data["build_id"]}/').data
            self.assertEqual((detail['kept'], len(detail['test_cases'])), (24, 5))
            self.assertEqual(self.client.post(f'/api/v1/model-builds/{data["build_id"]}/approve/').status_code, 200)
            build = self.run_until(data['build_id'], status='completed')
        rows = [json.loads(line) for line in upload.call_args.args[1]['content'].splitlines()]
        self.assertEqual(len(rows), 19)
        test_inputs = {case['input'] for case in build.test_cases}
        self.assertFalse(test_inputs & {row['messages'][0]['content'] for row in rows}, 'test cases must never be trained on')
        self.assertEqual(start.call_args.args[1], {'dataset_revision': 7})
        self.assertEqual(build.result['evaluation']['outcome'], 'better')
        self.assertEqual((build.result['evaluation']['trained_passed'], build.result['evaluation']['base_passed']), (5, 0))
        deploy.assert_called_once()
        self.assertEqual(deploy.call_args.args[1], {'name': self.spec['name'], 'model_version': 'trained'})
        self.assertEqual([s['state'] for s in build.steps], ['done', 'done', 'done', 'done', 'done', 'skipped', 'done'])
        self.assertFalse(ApiKey.objects.get(pk=build.agent_key_id).is_active)

    def test_no_deploy_without_a_clear_win(self):
        from modelanvil.agent_access import tools
        data = self.start(review='skip')
        chats = {'teacher': fake_chat(), 'trained': fake_chat(trained=False), 'base': fake_chat(trained=False)}
        with patch.object(pipeline, 'pick_teacher', return_value='teacher'), \
             patch.object(pipeline, 'chat_with', side_effect=lambda ctx, model: chats[model]), \
             patch.object(pipeline, 'trained_models', return_value=('trained', 'base')), \
             patch.object(tools, 'upload_dataset', return_value={'revision': {'id': 7, 'row_count': 19}}), \
             patch.object(tools, 'start_fine_tune', return_value={'run': {'run_id': 'r1'}, 'steps': 30}), \
             patch.object(tools, 'get_training_run', return_value={'status': 'completed', 'total_steps': 30}), \
             patch.object(tools, 'deploy_model') as deploy:
            build = self.run_until(data['build_id'], status='completed')
        deploy.assert_not_called()
        self.assertEqual(build.result['evaluation']['outcome'], 'unclear')
        self.assertEqual(build.steps[2]['state'], 'skipped')
        self.assertIn('did not clearly beat', build.steps[-1]['note'])

    def test_a_failed_step_fails_the_build_with_its_reason(self):
        from modelanvil.agent_access import tools
        data = self.start(review='skip')
        with patch.object(pipeline, 'pick_teacher', return_value='teacher'), \
             patch.object(pipeline, 'chat_with', return_value=fake_chat()), \
             patch.object(tools, 'upload_dataset', return_value={'revision': {'id': 7, 'row_count': 19}}), \
             patch.object(tools, 'start_fine_tune', side_effect=tools.ToolError('Compute is not available for fine-tuning right now.')):
            build = self.run_until(data['build_id'], status='failed')
        self.assertEqual(build.step, 'train')
        self.assertIn('Compute is not available', build.error)
        self.assertFalse(ApiKey.objects.get(pk=build.agent_key_id).is_active)

    def test_cancel_and_limits(self):
        data = self.start()
        self.assertEqual(self.client.post(f'/api/v1/model-builds/{data["build_id"]}/cancel/').data['status'], 'cancelled')
        self.assertIsNone(pipeline.advance(ModelBuild.all_objects.get(build_id=data['build_id']).pk))
        self.assertEqual(self.client.post(f'/api/v1/model-builds/{data["build_id"]}/approve/').status_code, 400)
        for _ in range(3):
            self.start()
        self.assertEqual(self.client.post('/api/v1/model-builds/', {'spec': self.spec}, format='json').status_code, 400)
        self.assertEqual(len(self.client.get('/api/v1/model-builds/').data['results']), 4)

    def test_cancelling_mid_step_ends_cancelled_not_failed(self):
        data = self.start(review='skip')
        build = ModelBuild.all_objects.get(build_id=data['build_id'])

        def write_then_cancel(b, ctx):
            ModelBuild.all_objects.filter(pk=b.pk).update(status='cancelled')
            raise pipeline.StepError('Only 3 examples passed review.')
        with patch.dict(pipeline.RUN, {'write': write_then_cancel}):
            build = pipeline.advance(build.pk)
        self.assertEqual((build.status, build.error), ('cancelled', ''))
        self.assertEqual(ModelBuild.all_objects.get(pk=build.pk).status, 'cancelled')

    def test_key_is_extended_when_a_build_moves_again(self):
        data = self.start(review='skip')
        build = ModelBuild.all_objects.get(build_id=data['build_id'])
        ApiKey.objects.filter(pk=build.agent_key_id).update(expires_at=timezone.now() + timedelta(minutes=5))
        with patch.dict(pipeline.RUN, {'write': lambda b, ctx: None}):
            pipeline.advance(build.pk)
        self.assertGreater(ApiKey.objects.get(pk=build.agent_key_id).expires_at, timezone.now() + timedelta(days=2))

    def test_specs_cannot_ask_for_a_pattern_metric(self):
        body = {'spec': {**self.spec, 'metric': 'regex'}}
        self.assertEqual(self.client.post('/api/v1/model-builds/', body, format='json').status_code, 400)

    def test_answers_get_room_for_the_longest_expected_reply(self):
        self.assertEqual(pipeline.answer_tokens([{'expected': 'billing'}]), 64)
        self.assertEqual(pipeline.answer_tokens([{'expected': 'x' * 300}]), 200)
        self.assertEqual(pipeline.answer_tokens([{'expected': 'x' * 5000}]), 512)

    def test_rejects_bad_requests_and_viewers(self):
        for body in ({'spec': {**self.spec, 'task': 'x'}}, {'spec': self.spec, 'review': 'later'}, {'spec': self.spec, 'extra': 1}):
            self.assertEqual(self.client.post('/api/v1/model-builds/', body, format='json').status_code, 400)
        secret, hashed = generate_api_key()
        ApiKey.objects.create(tenant=self.tenant, name='viewer', role=Role.VIEWER, secret_hash=hashed)
        viewer = APIClient()
        viewer.credentials(HTTP_AUTHORIZATION=f'Bearer {secret}', HTTP_X_PROJECT_ID=str(self.project.pk))
        self.assertEqual(viewer.post('/api/v1/model-builds/', {'spec': self.spec}, format='json').status_code, 403)
        self.assertEqual(viewer.get('/api/v1/model-builds/').status_code, 200)
        self.assertEqual(self.client.get('/api/v1/model-builds/00000000-0000-0000-0000-000000000000/').status_code, 404)
