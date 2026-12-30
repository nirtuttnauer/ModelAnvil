"""Experimental canary rollouts, and model memory, on named deployments."""
import contextlib
import uuid
from datetime import timedelta
from unittest import mock

from django.core.management import call_command
from django.test import override_settings
from django.utils import timezone

from modelanvil.api.test_model_deployments import DeploymentApiTests
from modelanvil.api.views import model_workspace
from modelanvil.core.models import AuditEvent
from modelanvil.runners import canary, deployments, model_memory
from modelanvil.runners import self_improvement as si
from modelanvil.runners.models import (DeploymentCanary, FailureReport, ImprovementCycle, ModelDeployment, ModelMemoryEntry,
                                       ModelVersion, SelfImprovementPolicy, TrainingRun)

CANARY = override_settings(MODELANVIL_EXPERIMENTAL_CANARY=True)
PATH = '/api/v1/deployments/support-bot/canary/'
MEMORY_PATH = '/api/v1/deployments/support-bot/memory/'
GOOD = 'Your order ships on Monday and arrives within three days.'


def output(stdout_calls):
    return type('W', (), {'write': lambda self, text: stdout_calls.append(text)})()


class Planted:
    """Replaces generation: the live version answers well, the new version breaks the way a test asks."""

    def __init__(self, broken, mode='error'):
        self.broken, self.mode = broken, mode
        real = model_workspace.local_session

        @contextlib.contextmanager
        def tagged(version, **kwargs):
            with real(version, **kwargs) as session:
                session['_served'] = str(version.model_version_id)
                yield session
        self.session = tagged

    def generate(self, session, messages, **kwargs):
        if session.get('_served') == self.broken and self.mode == 'error':
            raise RuntimeError('planted regression')
        text = '' if session.get('_served') == self.broken else GOOD
        if text:
            yield {'text': text}
        yield {'finish_reason': 'stop', 'elapsed_seconds': 0.01, 'usage': {'prompt_tokens': 3, 'completion_tokens': 9, 'total_tokens': 12}}

    def __enter__(self):
        self.patches = [mock.patch.object(model_workspace, 'local_session', self.session),
                        mock.patch.object(model_workspace, 'generate', self.generate)]
        for patch in self.patches:
            patch.start()
        return self

    def __exit__(self, *exc):
        for patch in reversed(self.patches):
            patch.stop()


class CanaryBase(DeploymentApiTests):
    test_deploy_call_by_name_redeploy_and_roll_back = None
    test_project_scope_roles_and_validation = None

    def setUp(self):
        super().setUp()
        self.assertEqual(self.deploy(self.first).status_code, 201)
        self.deployment = ModelDeployment.all_objects.get(name='support-bot')

    def users(self, row, arm, count):
        """User ids that land on ``arm`` for this canary (the split is sticky per user)."""
        found, index = [], 0
        while len(found) < count:
            name = f'user-{index}'
            if canary.bucket(row, name) == (arm == 'canary'):
                found.append(name)
            index += 1
        return found

    def start(self, **extra):
        with CANARY:
            response = self.client.post(PATH, {'model_version': self.second, **extra}, format='json')
        self.assertEqual(response.status_code, 201, response.content)
        return DeploymentCanary.all_objects.get(status='running')

    def ask(self, user, **extra):
        with CANARY:
            return self.client.post('/api/v1/inference/chat/completions', {
                'model': 'support-bot', 'user': user, 'max_tokens': 8,
                'messages': [{'role': 'user', 'content': 'When does my order ship?'}], **extra}, format='json')


@override_settings(ALLOWED_HOSTS=['testserver'])
class CanaryTests(CanaryBase):
    def test_off_by_default(self):
        state = self.client.get(PATH).data
        self.assertEqual((state['available'], state['running']), (False, None))
        refused = self.client.post(PATH, {'model_version': self.second}, format='json')
        self.assertEqual(refused.status_code, 400)
        self.assertIn('MODELANVIL_EXPERIMENTAL_CANARY', refused.content.decode())
        self.assertNotIn('canary', self.client.get('/api/v1/deployments/').data['results'][0])
        row = self.start(percent=50)
        # With the flag off again, a leftover running canary routes nothing: every answer comes from the live version.
        for user in self.users(row, 'canary', 3):
            reply = self.client.post('/api/v1/inference/chat/completions', {'model': 'support-bot', 'user': user, 'max_tokens': 2,
                                                                            'messages': [{'role': 'user', 'content': 'hi'}]}, format='json')
            self.assertEqual(reply['X-ModelAnvil-Deployment'], f'support-bot; model={self.first}')
        calls = []
        call_command('watch_canaries', stdout=output(calls))
        self.assertIn('off', calls[0])

    def test_start_validation_and_roles(self):
        with CANARY:
            self.assertEqual(self.viewer.post(PATH, {'model_version': self.second}, format='json').status_code, 403)
            for body, message in (({'model_version': self.first}, 'already live'), ({'model_version': self.second, 'percent': 0}, 'between 1% and 50%'),
                                  ({'model_version': self.second, 'percent': 51}, 'between 1% and 50%'),
                                  ({'model_version': self.second, 'minutes': 2}, 'Watch for 5'),
                                  ({'model_version': self.second, 'min_requests': True}, 'answers before deciding'),
                                  ({'model_version': self.second, 'steps': 3}, 'Unsupported canary fields'),
                                  ({'model_version': str(uuid.uuid4())}, 'Choose a model in this project')):
                response = self.client.post(PATH, body, format='json')
                self.assertEqual(response.status_code, 400, body)
                self.assertIn(message, response.content.decode(), body)
            other = self.other.post('/api/v1/model-versions/initialize-cpu/', {'name': 'Elsewhere', 'seed': 1}, format='json').data
            self.assertEqual(self.client.post(PATH, {'model_version': other['model_version']['model_version_id']}, format='json').status_code, 400)
            self.assertEqual(self.other.get(PATH).status_code, 404)
        self.start()
        with CANARY:
            again = self.client.post(PATH, {'model_version': self.second}, format='json')
            self.assertIn('already running', again.content.decode())
            listed = self.client.get('/api/v1/deployments/').data['results'][0]['canary']
        self.assertEqual((listed['percent'], listed['min_requests'], listed['minutes'], listed['candidate_version_id']), (5, 20, 30, self.second))

    def test_sticky_split_serves_and_counts_both_sides(self):
        row = self.start(percent=50)
        with Planted(broken=None):
            for user in self.users(row, 'canary', 2) + self.users(row, 'stable', 3):
                reply = self.ask(user)
                self.assertEqual(reply.status_code, 200, reply.content)
                expected = (f'support-bot; model={self.second}; canary=1' if canary.bucket(row, user)
                            else f'support-bot; model={self.first}')
                self.assertEqual(reply['X-ModelAnvil-Deployment'], expected)
                self.assertEqual(reply.data['choices'][0]['message']['content'], GOOD)
            self.assertEqual(self.ask('user-x')['X-ModelAnvil-Deployment'], self.ask('user-x')['X-ModelAnvil-Deployment'])
        row.refresh_from_db()
        self.assertEqual((row.canary_requests + row.stable_requests, row.canary_bad, row.stable_bad), (7, 0, 0))
        self.assertGreaterEqual(row.canary_requests, 2)

    def test_a_planted_regression_is_rolled_back_on_live_traffic(self):
        row = self.start(percent=5)
        live, new = self.users(row, 'stable', 12), self.users(row, 'canary', 6)
        started = timezone.now()
        with Planted(broken=self.second):
            for user in live:
                self.assertEqual(self.ask(user).status_code, 200)
            for index, user in enumerate(new[:5]):
                self.assertEqual(self.ask(user).status_code, 400)  # the broken version cannot answer
                row.refresh_from_db()
                self.assertEqual(row.status, 'running' if index < 4 else 'rolled_back')
            after = self.ask(new[5])  # the next request from a canary user is served by the live version again
        self.assertLess(timezone.now() - started, timedelta(minutes=10))
        self.assertEqual(after.status_code, 200)
        self.assertEqual(after['X-ModelAnvil-Deployment'], f'support-bot; model={self.first}')
        self.assertIn('5 of 5 answers from the new version were bad', row.reason)
        self.assertIn('0% from the live one', row.reason)
        self.deployment.refresh_from_db()
        self.assertEqual(str(self.deployment.model_version.model_version_id), self.first)
        with CANARY:
            state = self.client.get(PATH).data
        self.assertEqual((state['running'], state['recent'][0]['status']), (None, 'rolled_back'))

    def test_empty_replies_count_and_land_in_the_inbox_under_the_version_that_served_them(self):
        self.client.post('/api/v1/deployments/support-bot/catch-failures/', {'enabled': True}, format='json')
        row = self.start(percent=10)
        with Planted(broken=self.second, mode='empty'):
            for user in self.users(row, 'stable', 6):
                self.ask(user)
            for user in self.users(row, 'canary', 5):
                self.assertEqual(self.ask(user).status_code, 200)
        row.refresh_from_db()
        self.assertEqual((row.status, row.canary_bad, row.canary_requests, row.stable_bad), ('rolled_back', 5, 5, 0))
        caught = FailureReport.all_objects.filter(source='auto')
        self.assertEqual(caught.count(), 5)
        self.assertEqual({str(r.model_version.model_version_id) for r in caught}, {self.second})

    def test_a_healthy_canary_is_promoted_after_its_wait(self):
        row = self.start(percent=50, min_requests=5, minutes=5)
        with Planted(broken=None):
            for user in self.users(row, 'canary', 5) + self.users(row, 'stable', 5):
                self.ask(user)
        row.refresh_from_db()
        self.assertEqual(row.status, 'running')  # enough answers, but not yet 5 minutes
        with CANARY:
            self.assertEqual(canary.watch(now=timezone.now() + timedelta(minutes=2)), [])
            DeploymentCanary.all_objects.filter(pk=row.pk).update(created_at=timezone.now() - timedelta(minutes=6))
            calls = []
            call_command('watch_canaries', stdout=output(calls))
        self.assertIn('support-bot: promoted', calls[0])
        row.refresh_from_db()
        self.assertIn('Promoted after 5 answers in 6 minutes', row.reason)
        self.deployment.refresh_from_db()
        self.assertEqual(str(self.deployment.model_version.model_version_id), self.second)
        self.assertEqual(self.deployment.history[-1]['action'], 'canary')
        self.assertTrue(self.client.get('/api/v1/deployments/support-bot/').data['can_roll_back'])
        event = AuditEvent.all_objects.get(action='deployment.canary_promote')  # nobody asked, so the event says why
        self.assertEqual((event.actor_type, event.system_reason, event.tenant_id, event.project_id, event.resource_id),
                         ('system', row.reason, self.deployment.tenant_id, self.deployment.project_id, self.deployment.deployment_id))
        self.assertEqual(event.input_snapshot, {'canary_id': str(row.canary_id), 'status': 'promoted', 'model_version': self.second})

    def test_hand_decisions_and_hand_changes(self):
        self.start()
        with CANARY:
            self.assertEqual(self.viewer.post(PATH + 'promote/', format='json').status_code, 403)
            promoted = self.client.post(PATH + 'promote/', format='json')
        self.assertEqual(promoted.status_code, 200, promoted.content)
        self.assertEqual((promoted.data['canary']['status'], promoted.data['deployment']['model_version_id']), ('promoted', self.second))
        self.assertNotEqual(AuditEvent.all_objects.get(action='deployment.canary_promote').actor_type, 'system')  # once, by the person
        with CANARY:
            self.assertIn('No canary is running', self.client.post(PATH + 'rollback/', format='json').content.decode())
            self.assertEqual(self.client.post(PATH, {'model_version': self.first}, format='json').status_code, 201)
            rolled = self.client.post(PATH + 'rollback/', format='json')
        self.assertEqual((rolled.data['canary']['status'], rolled.data['deployment']['model_version_id']), ('rolled_back', self.second))
        # Changing the deployment by hand ends a running canary instead of leaving it comparing the wrong versions.
        with CANARY:
            self.client.post(PATH, {'model_version': self.first}, format='json')
        self.assertEqual(self.client.post('/api/v1/deployments/support-bot/rollback/', format='json').status_code, 200)
        self.assertEqual(DeploymentCanary.all_objects.order_by('-created_at').first().status, 'cancelled')
        third = self.model('Third model')
        with CANARY:
            self.client.post(PATH, {'model_version': third}, format='json')
        self.deploy(self.first, max_tokens=8)  # settings only: the canary keeps running
        self.assertTrue(DeploymentCanary.all_objects.filter(status='running').exists())
        self.deploy(self.second)
        self.assertFalse(DeploymentCanary.all_objects.filter(status='running').exists())
        self.assertIn('pointed at another version by hand', DeploymentCanary.all_objects.order_by('-created_at').first().reason)

    def test_a_promotion_after_a_hand_change_is_refused(self):
        row = self.start()
        ModelDeployment.all_objects.filter(pk=self.deployment.pk).update(model_version_id=ModelVersion.all_objects.get(model_version_id=self.second).pk)
        with CANARY:
            after = canary.promote_now(row, actor='someone')
        self.assertEqual(after.status, 'cancelled')
        with CANARY, self.assertRaisesRegex(canary.CanaryError, 'already finished'):
            canary.rollback_now(after, actor='someone')

    def test_user_reports_count_once_against_the_side_that_served(self):
        row = self.start(percent=50)
        user = self.users(row, 'canary', 1)[0]
        with Planted(broken=None):
            reply = self.ask(user)
        question = [{'role': 'user', 'content': 'When does my order ship?'}]
        body = {'deployment': 'support-bot', 'messages': question, 'reply': GOOD, 'reason': 'wrong', 'completion_id': reply.data['id']}
        self.assertEqual(self.client.post('/api/v1/failures/', body, format='json').status_code, 201)
        self.client.post('/api/v1/failures/', body, format='json')  # the same completion again
        row.refresh_from_db()
        self.assertEqual((row.canary_requests, row.canary_bad, row.stable_bad), (1, 1, 0))
        report = FailureReport.all_objects.get()
        self.assertTrue(report.verified)
        self.assertEqual(str(report.model_version.model_version_id), self.second)
        self.assertIn(str(report.request_id), row.bad_request_ids)

    def test_reports_only_count_answers_the_canary_counted(self):
        from modelanvil.runners.models import InferenceRequest
        row = self.start(percent=50)
        user = self.users(row, 'canary', 1)[0]
        with Planted(broken=None):
            reply = self.ask(user)
        # As if the request had been served by the candidate without the canary counting it (a tool call, a direct call).
        for record in InferenceRequest.all_objects.all():
            InferenceRequest.all_objects.filter(pk=record.pk).update(
                configuration={k: v for k, v in (record.configuration or {}).items() if k != 'canary'})
        question = [{'role': 'user', 'content': 'When does my order ship?'}]
        body = {'deployment': 'support-bot', 'messages': question, 'reply': GOOD, 'reason': 'wrong', 'completion_id': reply.data['id']}
        self.assertEqual(self.client.post('/api/v1/failures/', body, format='json').status_code, 201)
        row.refresh_from_db()
        self.assertEqual((row.canary_requests, row.canary_bad), (1, 0))

    def test_a_promotion_that_fails_ends_the_canary(self):
        row = self.start()
        with CANARY, mock.patch.object(deployments, 'deploy', side_effect=ValueError('settings no longer valid')):
            after = canary.promote_now(row, actor='someone')
        self.assertEqual(after.status, 'cancelled')
        self.assertIn('could not be promoted (settings no longer valid)', after.reason)
        self.deployment.refresh_from_db()
        self.assertEqual(str(self.deployment.model_version.model_version_id), self.first)

    def test_decision_rules(self):
        now = timezone.now()
        row = DeploymentCanary(min_requests=100, minutes=30, created_at=now - timedelta(minutes=40))
        def read(canary_bad, canary_requests, stable_bad, stable_requests):
            row.canary_bad, row.canary_requests, row.stable_bad, row.stable_requests = canary_bad, canary_requests, stable_bad, stable_requests
            return canary.verdict(row, now)[0]
        self.assertEqual(read(4, 4, 0, 80), None)          # too few answers for the fast rule
        self.assertEqual(read(3, 5, 0, 95), 'rollback')    # fast: 60% bad against 0%
        self.assertEqual(read(3, 5, 40, 95), None)         # the live version is nearly as bad
        self.assertEqual(read(10, 100, 40, 2000), 'rollback')  # 10% against 2%, z well above 1.96
        self.assertEqual(read(4, 100, 40, 2000), 'promote')    # 4% against 2% is within noise
        self.assertEqual(read(2, 99, 40, 2000), None)          # one answer short of deciding
        row.created_at = now - timedelta(days=8)
        self.assertEqual(read(2, 50, 40, 2000), 'stop')


class FakeDriver:
    """Self-improvement steps that end in a passed gate."""
    def __init__(self, candidate):
        self.candidate, self.calls = candidate, []

    def build_dataset(self, cycle, rows, lineage):
        return 77, len(rows), 'Trained on saved examples.'

    def retrain(self, cycle, lineage, revision, steps):
        return uuid.uuid4()

    def training(self, run_id):
        return 'completed', self.candidate, ''

    def evaluate(self, run_id):
        return uuid.uuid4()

    def gate(self, evaluation_run_id):
        return {'outcome': 'pass', 'status': 'completed', 'reason': 'The candidate beats the baseline.', 'candidate_accuracy': 0.93,
                'baseline_accuracy': 0.81, 'sample_count': 120, 'improved_slices': ['billing'], 'regressed_slices': []}

    def promote(self, deployment, version_id):
        self.calls.append('promote')
        deployments.deploy(tenant=deployment.tenant_id, project=deployment.project, name=deployment.name,
                           version=ModelVersion.all_objects.get(model_version_id=version_id), actor='policy-key')

    def canary(self, deployment, version_id):
        self.calls.append('canary')
        return canary.start(deployment, ModelVersion.all_objects.get(model_version_id=version_id), actor='policy-key').canary_id


@override_settings(ALLOWED_HOSTS=['testserver'], MODELANVIL_EXPERIMENTAL_SELF_TRAINING=True)
class SelfImprovementCanaryAndMemoryTests(CanaryBase):
    def setUp(self):
        super().setUp()
        version = self.deployment.model_version
        TrainingRun.all_objects.create(tenant_id=version.tenant_id, project_id=version.project_id, recipe_type='full_sft',
            status='completed', tokenizer_version=version.tokenizer, output_model_version=version, base_model_version=version)
        self.assertEqual(self.client.post('/api/v1/deployments/support-bot/self-improvement/', {'enabled': True, 'min_fixes': 2},
                                          format='json').status_code, 200)
        self.policy = SelfImprovementPolicy.all_objects.get()
        for index, reason in enumerate(['wrong', 'too_long']):
            row = self.client.post('/api/v1/failures/', {'deployment': 'support-bot', 'reason': reason, 'reply': f'Bad answer {index}',
                                                          'messages': [{'role': 'user', 'content': f'Question number {index}?'}]}, format='json').data
            self.client.post(f"/api/v1/failures/{row['failure_id']}/train/", {'reply': f'Good answer {index}.'}, format='json')

    def run_cycle(self, driver, steps=4):
        cycle = si.start(self.policy)
        for _ in range(steps):
            cycle = si.advance(cycle, driver)
        return cycle

    def test_a_passed_gate_goes_through_a_canary_first(self):
        driver = FakeDriver(self.second)
        with CANARY:
            cycle = self.run_cycle(driver)
            self.assertEqual((cycle.status, driver.calls), ('canary', ['canary']))
            self.assertIn('Now trying it on live traffic', cycle.reason)
            self.assertEqual(si.advance(cycle, driver).status, 'canary')
            row = DeploymentCanary.all_objects.get(canary_id=cycle.canary_id)
            canary.rollback_now(row, actor='x')
            cycle = si.advance(cycle, driver)
        self.assertEqual(cycle.status, 'held')
        self.assertEqual(cycle.reason, 'Kept the current model. Rolled back by hand. The live version stays.')
        self.deployment.refresh_from_db()
        self.assertEqual(str(self.deployment.model_version.model_version_id), self.first)

    def test_a_cycle_waiting_on_its_canary_survives_turning_the_policy_off(self):
        with CANARY:
            cycle = self.run_cycle(FakeDriver(self.second))
            self.assertEqual(cycle.status, 'canary')
            SelfImprovementPolicy.all_objects.filter(pk=self.policy.pk).update(enabled=False)

            def refuse(policy):
                raise si.SelfImprovementError('Self-improvement was turned off.')
            si.tick(driver_for=refuse)
            cycle.refresh_from_db()
            self.assertEqual(cycle.status, 'canary')
            canary.promote_now(DeploymentCanary.all_objects.get(canary_id=cycle.canary_id), actor='x')
            si.tick(driver_for=refuse)
        cycle.refresh_from_db()
        self.assertEqual(cycle.status, 'promoted')

    def test_memory_records_what_a_promoted_version_learned(self):
        with CANARY:
            cycle = self.run_cycle(FakeDriver(self.second))
            row = DeploymentCanary.all_objects.get(canary_id=cycle.canary_id)
            DeploymentCanary.all_objects.filter(pk=row.pk).update(canary_requests=25, canary_bad=1, stable_requests=480, stable_bad=12,
                                                                 created_at=timezone.now() - timedelta(minutes=31))
            canary.watch()
            self.assertEqual(si.advance(cycle, FakeDriver(self.second)).status, 'promoted')
            state = self.client.get(MEMORY_PATH).data
        self.assertEqual((state['live_sequence'], state['versions'], state['fixes']), (2, 2, 2))
        self.assertEqual((state['first_accuracy'], state['latest_accuracy']), (0.81, 0.93))
        entry = state['entries'][0]
        self.assertEqual((entry['sequence'], entry['how'], entry['model_version_id']), (2, 'canary', self.second))
        self.assertEqual(entry['previous_version_id'], self.first)
        learned = entry['learned']
        self.assertEqual((learned['source'], learned['fix_count'], learned['reasons']), ('self_improvement', 2, {'wrong': 1, 'too_long': 1}))
        self.assertEqual(learned['fixes'][0], {'reason': 'wrong', 'question': 'Question number 0?', 'bad': 'Bad answer 0', 'fixed': 'Good answer 0.'})
        self.assertEqual(entry['scores']['improved_slices'], ['billing'])
        self.assertEqual(entry['scores']['against'], 'base_model')
        self.assertEqual((entry['canary']['requests'], entry['canary']['bad'], entry['canary']['live_bad'], entry['canary']['percent']), (25, 1, 12, 5))

    def test_memory_for_hand_deploys_rollbacks_retention_and_cap(self):
        self.deploy(self.second)
        self.assertEqual(self.client.post('/api/v1/deployments/support-bot/rollback/', format='json').status_code, 200)
        entries = self.client.get(MEMORY_PATH).data['entries']
        self.assertEqual([(e['sequence'], e['how'], e['learned']['source']) for e in entries], [(1, 'rollback', 'rollback'), (2, 'deploy', 'none'), (1, 'deploy', 'none')])
        self.assertEqual(entries[1]['previous_version_id'], self.first)
        self.run_cycle(FakeDriver(self.second))  # promoted directly (no canary)
        entry = ModelMemoryEntry.all_objects.order_by('-created_at', '-pk').first()
        self.assertEqual((entry.how, entry.learned['source'], entry.sequence), ('deploy', 'self_improvement', 2))
        ModelMemoryEntry.all_objects.filter(pk=entry.pk).update(created_at=timezone.now() - timedelta(days=400))
        state = self.client.get(MEMORY_PATH).data
        old = next(e for e in state['entries'] if e['entry_id'] == str(entry.entry_id))
        self.assertEqual((old['learned']['fixes'], old['learned']['text_expired'], old['learned']['fix_count']), ([], True, 2))
        self.assertEqual(state['fixes'], 2)
        with mock.patch.object(model_memory, 'MAX_ENTRIES', 2):
            self.deploy(self.first)
        self.assertEqual(ModelMemoryEntry.all_objects.count(), 2)

    def test_a_memory_failure_never_breaks_a_deploy(self):
        with mock.patch.object(model_memory, '_remember', side_effect=RuntimeError('disk full')), self.assertLogs(model_memory.logger, 'ERROR'):
            self.assertEqual(self.deploy(self.second).status_code, 200)
        self.deployment.refresh_from_db()
        self.assertEqual(str(self.deployment.model_version.model_version_id), self.second)
        self.assertFalse(ImprovementCycle.all_objects.exists())


@override_settings(ALLOWED_HOSTS=['testserver'])
class StaleCopyTests(CanaryBase):
    def test_a_canary_compares_against_the_version_live_now_not_a_stale_copy(self):
        stale = ModelDeployment.all_objects.get(pk=self.deployment.pk)
        third = self.model('Third model')
        self.deploy(self.second)  # the row moves on; ``stale`` still says first
        with CANARY:
            row = canary.start(stale, ModelVersion.all_objects.get(model_version_id=third), actor='x')
            with self.assertRaisesRegex(canary.CanaryError, 'already live'):
                canary.start(stale, ModelVersion.all_objects.get(model_version_id=self.second), actor='x')
        self.assertEqual(str(row.stable_version.model_version_id), self.second)
        with CANARY:
            self.assertEqual(canary.promote_now(row, actor='x').status, 'promoted')
