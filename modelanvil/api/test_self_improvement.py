"""Experimental self-improving deployments: retrain on inbox fixes, promote only on a passed gate."""
import uuid
from datetime import datetime, timedelta, timezone as tz

from django.core.management import call_command
from django.test import override_settings

from modelanvil.api.test_model_deployments import DeploymentApiTests
from modelanvil.identity.models import ApiKey
from modelanvil.runners import self_improvement as si
from modelanvil.runners.models import FailureReport, ImprovementCycle, ModelDeployment, ModelVersion, SelfImprovementPolicy, TrainingRun

ON = override_settings(MODELANVIL_EXPERIMENTAL_SELF_TRAINING=True)
PATH = '/api/v1/deployments/support-bot/self-improvement/'


class FakeDriver:
    """Records the steps a cycle takes; each answer can be set per test."""
    def __init__(self, candidate, training='completed', gate=None, no_gate=False):
        self.calls, self.candidate, self.training_status, self.gate_result, self.no_gate = [], candidate, training, gate, no_gate

    def build_dataset(self, cycle, rows, lineage):
        self.calls.append(('dataset', len(rows), lineage.pk)); return 77, len(rows), 'Trained on saved examples.'

    def retrain(self, cycle, lineage, revision, steps):
        self.calls.append(('retrain', revision, steps)); return uuid.uuid4()

    def training(self, run_id):
        self.calls.append(('training',)); return self.training_status, self.candidate, 'out of memory' if self.training_status == 'failed' else ''

    def evaluate(self, run_id):
        self.calls.append(('evaluate',))
        if self.no_gate:
            raise si.NoGate('No automatic test can judge this model yet.')
        return uuid.uuid4()

    def gate(self, evaluation_run_id):
        self.calls.append(('gate',)); return self.gate_result

    def promote(self, deployment, version_id):
        self.calls.append(('promote', str(version_id)))
        deployment.model_version = ModelVersion.all_objects.get(model_version_id=version_id); deployment.save()


@override_settings(ALLOWED_HOSTS=['testserver'])
class SelfImprovementTests(DeploymentApiTests):
    test_deploy_call_by_name_redeploy_and_roll_back = None
    test_project_scope_roles_and_validation = None

    def setUp(self):
        super().setUp()
        self.deploy(self.first)
        self.deployment = ModelDeployment.all_objects.get(name='support-bot')
        version = self.deployment.model_version
        self.lineage = TrainingRun.all_objects.create(tenant_id=version.tenant_id, project_id=version.project_id, recipe_type='full_sft',
            status='completed', tokenizer_version=version.tokenizer, output_model_version=version, base_model_version=version)
        self.candidate = ModelVersion.all_objects.get(model_version_id=self.second)

    def fixes(self, count):
        for index in range(count):
            row = self.client.post('/api/v1/failures/', {'deployment': 'support-bot', 'messages': [{'role': 'user', 'content': f'Question {index}?'}],
                                                          'reply': 'wrong'}, format='json').data
            self.assertEqual(self.client.post(f"/api/v1/failures/{row['failure_id']}/train/", {'reply': f'Answer {index}.'}, format='json').status_code, 200)

    def enable(self, **extra):
        with ON:
            return self.client.post(PATH, {'enabled': True, **extra}, format='json')

    def test_off_by_default(self):
        state = self.client.get(PATH).data
        self.assertEqual((state['available'], state['policy']), (False, None))
        refused = self.client.post(PATH, {'enabled': True}, format='json')
        self.assertEqual(refused.status_code, 400)
        self.assertIn('MODELANVIL_EXPERIMENTAL_SELF_TRAINING', refused.content.decode())
        out = []
        call_command('improve_deployments', stdout=type('W', (), {'write': lambda s, x: out.append(x)})())
        self.assertIn('off', out[0])

    def test_turning_on_makes_a_key_and_off_revokes_it(self):
        self.assertEqual(self.viewer.post(PATH, {'enabled': True}, format='json').status_code, 403)
        with ON:
            self.assertEqual(self.client.post(PATH, {'enabled': True, 'cadence': 'hourly'}, format='json').status_code, 400)
            self.assertEqual(self.client.post(PATH, {'enabled': True, 'hour_utc': 24}, format='json').status_code, 400)
        state = self.enable(cadence='weekly', hour_utc=3, min_fixes=2).data
        self.assertEqual(state['policy'], {'enabled': True, 'cadence': 'weekly', 'hour_utc': 3, 'min_fixes': 2})
        self.assertTrue(state['has_recipe'])
        policy = SelfImprovementPolicy.all_objects.get()
        self.assertTrue(policy.api_key.is_active)
        self.assertEqual(policy.api_key.role, 'engineer')
        self.assertNotIn('mkv_', policy.sealed_key)  # sealed, never stored in the clear
        key = policy.api_key_id
        with ON:
            self.assertFalse(self.client.post(PATH, {'enabled': False}, format='json').data['policy']['enabled'])
        self.assertFalse(ApiKey.objects.get(pk=key).is_active)
        self.assertEqual(SelfImprovementPolicy.all_objects.get().sealed_key, '')

    def test_a_cycle_waits_for_enough_fixes_and_a_recipe(self):
        self.enable(min_fixes=3)
        policy = SelfImprovementPolicy.all_objects.get()
        self.fixes(2)
        with ON, self.assertRaisesRegex(si.SelfImprovementError, '2 new fixes are waiting; retraining starts at 3'):
            si.start(policy)
        self.fixes(1)
        self.lineage.delete()
        with ON, self.assertRaisesRegex(si.SelfImprovementError, 'not trained in ModelAnvil'):
            si.start(policy)

    def test_a_passed_gate_promotes_and_the_next_cycle_only_counts_new_fixes(self):
        self.enable(min_fixes=2)
        self.fixes(2)
        policy = SelfImprovementPolicy.all_objects.get()
        driver = FakeDriver(self.second, gate={'outcome': 'pass', 'status': 'completed', 'reason': 'The candidate beats the baseline.'})
        with ON:
            cycle = si.start(policy)
            self.assertEqual((len(cycle.failure_ids), cycle.example_count), (2, 2))
            for _ in range(4):
                cycle = si.advance(cycle, driver)
        self.assertEqual(cycle.status, 'promoted')
        self.assertEqual([c[0] for c in driver.calls], ['dataset', 'retrain', 'training', 'evaluate', 'gate', 'promote'])
        self.assertEqual(driver.calls[1][2], 6)  # 2 examples x 3 passes
        self.deployment.refresh_from_db()
        self.assertEqual(str(self.deployment.model_version.model_version_id), self.second)
        self.assertEqual(si.pending_fixes(self.deployment), [])
        self.fixes(1)
        self.assertEqual(len(si.pending_fixes(self.deployment)), 1)
        state = self.client.get(PATH).data
        self.assertEqual((state['promoted'], state['cycles'][0]['status'], state['pending_fixes']), (1, 'promoted', 1))

    def test_a_regression_or_no_gate_keeps_the_current_model(self):
        self.enable(min_fixes=1)
        policy = SelfImprovementPolicy.all_objects.get()
        self.fixes(1)
        held = FakeDriver(self.second, gate={'outcome': 'regression', 'status': 'completed', 'reason': 'These slices regressed: billing.'})
        with ON:
            cycle = si.start(policy)
            for _ in range(4):
                cycle = si.advance(cycle, held)
        self.assertEqual(cycle.status, 'held')
        self.assertIn('Kept the current model. These slices regressed: billing.', cycle.reason)
        self.assertNotIn('promote', [c[0] for c in held.calls])
        self.fixes(1)
        with ON:
            cycle = si.start(policy)
            for _ in range(3):
                cycle = si.advance(cycle, FakeDriver(self.second, no_gate=True))
        self.assertEqual(cycle.status, 'held')
        self.assertIn('try it in the Playground', cycle.reason)
        self.assertEqual(str(cycle.candidate_version_id), self.second)
        self.deployment.refresh_from_db()
        self.assertEqual(str(self.deployment.model_version.model_version_id), self.first)

    def test_a_running_evaluation_waits_and_failed_training_fails(self):
        self.enable(min_fixes=1)
        policy = SelfImprovementPolicy.all_objects.get()
        self.fixes(1)
        with ON:
            cycle = si.start(policy)
            waiting = FakeDriver(self.second, training='running')
            for _ in range(3):
                cycle = si.advance(cycle, waiting)
            self.assertEqual(cycle.status, 'training')
            pending = FakeDriver(self.second, gate={'outcome': 'incomplete', 'status': 'running'})
            for _ in range(3):
                cycle = si.advance(cycle, pending)
            self.assertEqual(cycle.status, 'evaluating')
            with self.assertRaisesRegex(si.SelfImprovementError, 'already running'):
                si.start(policy, force=True)
        ImprovementCycle.all_objects.update(status='failed')
        self.fixes(1)
        with ON:
            cycle = si.start(policy)
            for _ in range(2):
                cycle = si.advance(cycle, FakeDriver(self.second, training='failed'))
        self.assertEqual((cycle.status, cycle.reason), ('failed', 'out of memory'))

    def test_schedule(self):
        self.enable(min_fixes=1, hour_utc=2)
        policy = SelfImprovementPolicy.all_objects.get()
        at = lambda day, hour: datetime(2026, 12, day, hour, 5, tzinfo=tz.utc)
        self.assertTrue(si.is_due(policy, at(11, 2)))
        self.assertFalse(si.is_due(policy, at(11, 1)))
        self.fixes(1)
        with ON:
            cycle = si.start(policy)
        ImprovementCycle.all_objects.filter(pk=cycle.pk).update(created_at=at(11, 2), status='held')
        self.assertFalse(si.is_due(policy, at(11, 3)))
        self.assertTrue(si.is_due(policy, at(12, 2)))
        policy.cadence = 'weekly'
        self.assertFalse(si.is_due(policy, at(12, 2)))
        self.assertTrue(si.is_due(policy, at(18, 2)))

    def test_deleting_the_deployment_switches_off_its_key(self):
        self.enable()
        key = SelfImprovementPolicy.all_objects.get().api_key_id
        self.assertEqual(self.client.delete('/api/v1/deployments/support-bot/').status_code, 204)
        self.assertFalse(SelfImprovementPolicy.all_objects.exists())
        self.assertFalse(ApiKey.objects.get(pk=key).is_active)

    def test_an_unexpected_error_fails_that_cycle_and_tick_carries_on(self):
        self.enable(min_fixes=1, hour_utc=0)
        self.fixes(1)
        now = datetime.now(tz.utc).replace(hour=0, minute=10) + timedelta(days=1)

        class Broken(FakeDriver):
            def build_dataset(self, *args, **kwargs):
                raise KeyError('revision')
        with ON:
            report = si.tick(now=now, driver_for=lambda policy: Broken(self.second))
        self.assertEqual(report[0][:2], ('support-bot', 'failed'))
        self.assertIn('KeyError', report[0][2])

    def test_tick_runs_due_policies_and_reports_skips(self):
        self.enable(min_fixes=5, hour_utc=0)
        now = datetime.now(tz.utc).replace(hour=0, minute=10) + timedelta(days=1)
        with ON:
            report = si.tick(now=now, driver_for=lambda policy: FakeDriver(self.second))
        self.assertEqual(report, [('support-bot', 'skipped', '0 new fixes are waiting; retraining starts at 5.')])
        self.fixes(5)
        driver = FakeDriver(self.second, gate={'outcome': 'pass', 'status': 'completed'})
        with ON:
            report = si.tick(now=now, driver_for=lambda policy: driver)
            self.assertEqual(report[0][:2], ('support-bot', 'training'))
            si.tick(now=now, driver_for=lambda policy: driver)
            report = si.tick(now=now, driver_for=lambda policy: driver)
        self.assertEqual(report[0][:2], ('support-bot', 'promoted'))

    def test_api_driver_uploads_the_examples_and_promotes_through_the_api(self):
        self.enable(min_fixes=1)
        self.fixes(3)
        policy = SelfImprovementPolicy.all_objects.get()
        with ON:
            driver = si.api_driver(policy)
            cycle = si.start(policy)
            revision, train, note = driver.build_dataset(cycle, si.training_rows(self.deployment.project), self.lineage)
        self.assertGreater(revision, 0)
        self.assertGreaterEqual(train, 1)
        self.assertEqual(note, 'Trained on saved examples.')
        driver.promote(self.deployment, self.second)
        self.deployment.refresh_from_db()
        self.assertEqual(str(self.deployment.model_version.model_version_id), self.second)
        self.assertEqual(self.deployment.history[-1]['actor'], str(policy.api_key_id))
        # Turning it off revokes the key, so the driver can no longer act.
        with ON:
            self.client.post(PATH, {'enabled': False}, format='json')
            with self.assertRaisesRegex(si.SelfImprovementError, 'turned off'):
                si.api_driver(SelfImprovementPolicy.all_objects.get())

    def test_run_now_needs_a_policy_and_reports_why_it_stopped(self):
        with ON:
            self.assertIn('Turn on', self.client.post(PATH + 'run/').content.decode())
        self.enable(min_fixes=5)
        with ON:
            self.assertIn('0 new fixes are waiting', self.client.post(PATH + 'run/').content.decode())
        self.fixes(1)
        with ON:
            ran = self.client.post(PATH + 'run/')
        self.assertEqual(ran.status_code, 201, ran.content)
        cycle = ran.data['cycles'][0]
        self.assertEqual((cycle['trigger'], cycle['fixes']), ('manual', 1))
        # The lineage run is a bare record with no base data, so the real driver stops with the API's own reason.
        self.assertIn(cycle['status'], ('training', 'failed'))
        self.assertEqual(FailureReport.all_objects.filter(status='trained').count(), 1)

    def test_the_retrain_reuses_the_original_runs_pool_and_runner(self):
        from modelanvil.jobs.models import WorkerPool
        from modelanvil.runners.models import RunnerManifest
        pool = WorkerPool.all_objects.create(tenant_id=self.lineage.tenant_id, name='gpu')
        # bulk_create skips the manifest schema check; only the contract digest matters here.
        runner, = RunnerManifest.all_objects.bulk_create([RunnerManifest(tenant_id=self.lineage.tenant_id, name='r', version='1',
                                                                         digest='d' * 64, manifest={}, compatibility={'contract_digest': 'c' * 64})])
        self.lineage.pool = pool
        self.lineage.hardware_config = {'execution_mode': 'worker', 'pins': {'contract_digest': 'c' * 64}}
        self.lineage.save()
        self.assertEqual(si._compute_of(self.lineage), {'pool': pool.pk, 'runner_manifest': runner.pk})


del DeploymentApiTests
