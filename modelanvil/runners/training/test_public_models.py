"""Public model listings: ModelAnvil re-runs the claimed scores of a really trained model before they count."""
from datetime import timedelta
from io import StringIO

from django.core.management import call_command
from django.test import override_settings
from django.utils import timezone
from rest_framework.test import APIClient

from modelanvil.identity.models import ApiKey, Role, generate_api_key
from modelanvil.runners.models import EvaluationRun, ExchangeListing, ScoreCheck
from modelanvil.runners.passport import sign, verify
from modelanvil.runners.training.test_exchange_training import SharedModelSetup

CASES = [{'case_id': 'ab', 'input_prompt': 'a', 'expected_output': 'b', 'slice': 'all'},
         {'case_id': 'cd', 'input_prompt': 'c', 'expected_output': 'd', 'slice': 'all'}]


@override_settings(MODELANVIL_EXPERIMENTAL_PUBLIC_MODELS=True)
class PublicModelTests(SharedModelSetup):
    def setUp(self):
        super().setUp()
        secret, hashed = generate_api_key()
        ApiKey.objects.create(tenant=self.tenant, name='manager', role=Role.MANAGER, secret_hash=hashed)
        self.manager = APIClient(); self.manager.credentials(HTTP_AUTHORIZATION=f'Bearer {secret}')
        self.anyone = APIClient()
        run = self.train(self.a, self.base, self.data_a, 'owner')
        self.model = run.output_model_version
        # Score the trained model on a small frozen suite, in-process on the CPU, like the Evaluate page does.
        suite = self.client.post('/api/v1/evaluation-suites/', {'name': 'Letters'}, format='json', **self.headers(self.a))
        self.assertEqual(suite.status_code, 201, suite.content)
        from modelanvil.runners.models import EvaluationSuite
        version = self.client.post('/api/v1/evaluation-suite-versions/', {
            'suite': EvaluationSuite.all_objects.get(suite_id=suite.data['suite_id']).pk, 'revision_no': 1,
            'scorer_type': 'exact_match', 'cases': CASES}, format='json', **self.headers(self.a))
        self.assertEqual(version.status_code, 201, version.content)
        evaluation = self.client.post('/api/v1/evaluation-runs/', {'suite_version': version.data['id'], 'candidate_model_version': self.model.pk,
                                                                   'baseline_model_version': self.base.pk}, format='json', **self.headers(self.a))
        self.assertEqual(evaluation.status_code, 201, evaluation.content)
        done = self.client.post(f"/api/v1/evaluation-runs/{evaluation.data['run_id']}/execute/", {'max_tokens': 4}, format='json', **self.headers(self.a))
        self.assertEqual(done.data['status'], 'completed', done.content)
        self.evaluation = EvaluationRun.all_objects.get(run_id=evaluation.data['run_id'])
        listing = self.client.post('/api/v1/exchange/listings/', {'training_run': str(run.run_id)}, format='json', **self.headers(self.a))
        self.assertEqual(listing.status_code, 201, listing.content)
        self.listing_id = listing.json()['id']

    def publish(self, client=None, project=None, action='publish'):
        return (client or self.manager).post(f'/api/v1/exchange/public/{self.listing_id}/{action}/', {}, format='json',
                                             **self.headers(project or self.a))

    def test_publishing_re_runs_the_claimed_score_and_anyone_can_read_the_result(self):
        self.assertEqual(self.anyone.get('/api/v1/public/models/').json()['models'], [])
        response = self.publish()
        self.assertEqual(response.status_code, 200, response.content)
        public = response.json()['public']
        self.assertEqual(public['verdict'], 'checked')
        check = public['score_checks'][0]
        self.assertEqual((check['status'], check['suite'], check['evaluation']), ('reproduced', 'Letters', str(self.evaluation.run_id)))
        self.assertEqual(check['claimed'], check['observed'])
        self.assertIsNotNone(check['fresh_until'])
        rerun = ScoreCheck.all_objects.get().rerun
        self.assertNotEqual(rerun.pk, self.evaluation.pk)
        self.assertEqual(rerun.status, 'completed')
        self.assertEqual(rerun.protocol_ref['score_check_of'], str(self.evaluation.run_id))

        listed = self.anyone.get('/api/v1/public/models/')
        self.assertEqual(listed.status_code, 200)
        [row] = listed.json()['models']
        self.assertEqual(row['verdict'], 'checked')
        self.assertNotIn('project', row)
        detail = self.anyone.get(f'/api/v1/public/models/{self.listing_id}/').json()
        card = detail['passport']
        self.assertTrue(verify(card)['valid'])
        self.assertEqual(card['audience'], 'public')
        self.assertEqual(card['known_failures'], [])
        self.assertIsNone(card['training']['cost'])
        self.assertEqual(card['known_failure_count'], len(ExchangeListing.all_objects.get().passport['known_failures']))
        markdown = self.anyone.get(f'/api/v1/public/models/{self.listing_id}/?as=markdown')
        self.assertEqual(markdown['Content-Type'], 'text/markdown; charset=utf-8')
        self.assertIn('## Score checks', markdown.content.decode())
        self.assertIn('Reproduced by this ModelAnvil', markdown.content.decode())

        self.assertEqual(self.publish(action='unpublish').status_code, 200)
        self.assertEqual(self.anyone.get('/api/v1/public/models/').json()['models'], [])
        self.assertEqual(self.anyone.get(f'/api/v1/public/models/{self.listing_id}/').status_code, 404)

    def test_a_score_the_model_does_not_reach_again_is_marked_as_different(self):
        listing = ExchangeListing.all_objects.get()
        body = {k: v for k, v in listing.passport.items() if k not in ('digest', 'signature')}
        for metric in body['evaluations'][0]['metrics']:
            metric['value'] = 0.97  # A passport claiming more than the model really scores.
        listing.passport = sign(body); listing.save(update_fields=['passport'])
        public = self.publish().json()['public']
        self.assertEqual(public['verdict'], 'differs')
        check = public['score_checks'][0]
        self.assertEqual(check['status'], 'differs')
        self.assertEqual(check['claimed'], 0.97)
        self.assertNotEqual(check['observed'], 0.97)
        self.assertIn('Did not reproduce', self.anyone.get(f'/api/v1/public/models/{self.listing_id}/?as=markdown').content.decode())

    def test_checks_go_stale_and_the_daily_command_re_runs_them(self):
        self.publish()
        ScoreCheck.all_objects.update(checked_at=timezone.now() - timedelta(days=31))
        self.assertEqual(self.anyone.get('/api/v1/public/models/').json()['models'][0]['score_checks'][0]['status'], 'expired')
        first = ScoreCheck.all_objects.get().rerun_id
        out = StringIO(); call_command('recheck_public_scores', stdout=out)
        self.assertIn('re-running 1 scores', out.getvalue())
        check = ScoreCheck.all_objects.get()
        self.assertEqual(check.status, 'reproduced')
        self.assertNotEqual(check.rerun_id, first)
        out = StringIO(); call_command('recheck_public_scores', stdout=out)
        self.assertIn('within 30 days', out.getvalue())

    def test_publishing_again_while_the_re_run_is_in_flight_does_not_queue_a_second(self):
        from modelanvil.budgets.models import BudgetPolicy, BudgetReservation
        from modelanvil.runners.eval_worker import BUILD_DIGEST, CONTRACT_DIGEST, MEMORY_BYTES

        policy = BudgetPolicy.objects.create(tenant_id=self.tenant.pk, name='checks', period='lifetime',
                                             unit='evaluation_cases', limit_amount=10)
        self.worker.last_heartbeat_at = timezone.now()
        self.worker.capabilities = {**self.worker.capabilities, 'evaluation_runtime': CONTRACT_DIGEST,
                                    'evaluation_build': BUILD_DIGEST,
                                    'memory_bytes': max(self.worker.capabilities.get('memory_bytes', 0), MEMORY_BYTES)}
        self.worker.save(update_fields=['last_heartbeat_at', 'capabilities', 'updated_at'])
        # Make the claimed evaluation look like one that ran on a worker pool, so its re-run stays pending.
        self.evaluation.protocol_ref = {**self.evaluation.protocol_ref, 'execution_request': {
            'pool': self.pool.pk, 'budget_policy_id': str(policy.policy_id), 'max_tokens': 4}}
        self.evaluation.save(update_fields=['protocol_ref', 'updated_at'])

        self.publish()
        check = ScoreCheck.all_objects.get()
        self.assertEqual(check.status, ScoreCheck.Status.QUEUED)
        first = check.rerun_id
        self.assertIsNotNone(first)

        self.assertEqual(self.publish().status_code, 200)  # publish again while the re-run is still pending
        self.assertEqual(ScoreCheck.all_objects.count(), 1)
        self.assertEqual(EvaluationRun.all_objects.filter(protocol_ref__score_check_of=str(self.evaluation.run_id)).count(), 1)
        self.assertEqual(BudgetReservation.all_objects.filter(policy=policy).count(), 1)
        check.refresh_from_db()
        self.assertEqual((check.status, check.rerun_id), (ScoreCheck.Status.QUEUED, first))

    def test_only_a_manager_of_the_sharing_project_can_publish(self):
        self.assertEqual(self.publish(client=self.client).status_code, 403)  # engineer
        refused = self.publish(project=self.b)
        self.assertEqual(refused.status_code, 409)
        self.assertIn('Only the project that shared', refused.json()['detail'])
        self.assertEqual(self.anyone.post(f'/api/v1/exchange/public/{self.listing_id}/publish/', {}, format='json').status_code, 401)
        self.assertFalse(ExchangeListing.all_objects.filter(published_at__isnull=False).exists())

    def test_re_sharing_keeps_the_model_public_with_fresh_checks(self):
        self.publish()
        run = ExchangeListing.all_objects.get().training_run
        again = self.manager.post('/api/v1/exchange/listings/', {'training_run': str(run.run_id)}, format='json', **self.headers(self.a))
        self.assertEqual(again.status_code, 201, again.content)
        [row] = self.anyone.get('/api/v1/public/models/').json()['models']
        self.assertEqual(row['id'], again.json()['id'])
        self.assertEqual(row['verdict'], 'checked')

    def test_an_engineer_re_share_does_not_publish_the_new_passport(self):
        self.publish()
        run = ExchangeListing.all_objects.get().training_run
        again = self.client.post('/api/v1/exchange/listings/', {'training_run': str(run.run_id)}, format='json', **self.headers(self.a))
        self.assertEqual(again.status_code, 201, again.content)
        self.assertEqual(self.anyone.get('/api/v1/public/models/').json()['models'], [])

    def test_withdrawn_models_leave_the_public_list(self):
        self.publish()
        self.assertEqual(self.client.post(f'/api/v1/exchange/listings/{self.listing_id}/withdraw/', {}, format='json',
                                          **self.headers(self.a)).status_code, 200)
        self.assertEqual(self.anyone.get('/api/v1/public/models/').json()['models'], [])

    @override_settings(MODELANVIL_EXPERIMENTAL_PUBLIC_MODELS=False)
    def test_off_by_default_nothing_is_public(self):
        self.assertEqual(self.anyone.get('/api/v1/public/models/').status_code, 404)
        self.assertEqual(self.publish().status_code, 404)
        self.assertFalse(self.client.get('/api/v1/exchange/', **self.headers(self.a)).json()['public_enabled'])
        self.assertNotIn('public', self.client.get('/api/v1/exchange/', **self.headers(self.a)).json()['listings'][0])
