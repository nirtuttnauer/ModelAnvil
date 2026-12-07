"""Saved simulated conversations replayed per model version to catch regressions."""
from django.test import TestCase
from rest_framework.test import APIClient

from modelanvil.core.tenancy import reset_context
from modelanvil.identity.models import ApiKey, Project, Role, Team, Tenant, generate_api_key

PATH = '/api/v1/conversation-test-sets/'
CASES = [{'id': '0', 'kind': 'help', 'varied': 'Tone: angry', 'turns': ['Why was I charged twice?']},
         {'id': '1', 'kind': 'decline', 'varied': 'Ask: refund', 'turns': ['Refund me now', 'I said now.']}]


class TestSetTests(TestCase):
    def setUp(self):
        self.addCleanup(reset_context)
        tenant = Tenant.objects.create(slug='sets', name='Sets')
        team = Team.objects.create(tenant_id=tenant.pk, slug='team', name='Team')
        one = Project.objects.create(tenant_id=tenant.pk, team=team, slug='one', name='One')
        two = Project.objects.create(tenant_id=tenant.pk, team=team, slug='two', name='Two')
        self.client, self.other = self.client_for(tenant, one, Role.ENGINEER), self.client_for(tenant, two, Role.ENGINEER)
        self.viewer = self.client_for(tenant, one, Role.VIEWER)

    def client_for(self, tenant, project, role):
        secret, hashed = generate_api_key()
        ApiKey.objects.create(tenant=tenant, project=project, name=f'{project.slug}-{role}', role=role, secret_hash=hashed)
        client = APIClient(); client.credentials(HTTP_AUTHORIZATION='Bearer ' + secret)
        return client

    def create(self, **extra):
        return self.client.post(PATH, {'name': 'Billing', 'job': 'Answer billing questions.', 'rules': 'Never promise refunds.', 'cases': CASES, **extra}, format='json')

    def test_create_run_and_keep_history_per_project(self):
        created = self.create()
        self.assertEqual(created.status_code, 201, created.content)
        identifier = created.data['set_id']
        self.assertEqual(created.data['cases'][1]['turns'], ['Refund me now', 'I said now.'])
        run = self.client.post(f'{PATH}{identifier}/runs/', {'model_id': 'm1', 'model_name': 'Small v1', 'judge_name': 'Big',
            'results': [{'case_id': '0', 'outcome': 'pass', 'reply': 'A hold.'}, {'case_id': '1', 'outcome': 'fail', 'reason': 'Promised a refund.'}]}, format='json')
        self.assertEqual(run.status_code, 201, run.content)
        self.assertEqual([r['outcome'] for r in run.data['runs'][0]['results']], ['pass', 'fail'])
        self.assertEqual(self.create().status_code, 400)  # names are unique per project
        self.assertEqual(self.other.get(PATH).data, [])
        self.assertEqual(self.other.post(f'{PATH}{identifier}/runs/', {'model_id': 'm', 'model_name': 'm', 'results': [{'case_id': '0', 'outcome': 'pass'}]}, format='json').status_code, 404)
        self.assertEqual(len(self.viewer.get(PATH).data), 1)
        self.assertEqual(self.viewer.post(f'{PATH}{identifier}/runs/', {}, format='json').status_code, 403)
        self.assertEqual(self.client.delete(f'{PATH}{identifier}/').status_code, 204)

    def test_only_recent_runs_are_kept(self):
        from modelanvil.api.views import model_workspace
        identifier = self.create().data['set_id']
        for index in range(model_workspace.MAX_TEST_RUNS + 2):
            self.client.post(f'{PATH}{identifier}/runs/', {'model_id': str(index), 'model_name': 'm', 'results': [{'case_id': '0', 'outcome': 'pass'}]}, format='json')
        runs = self.client.get(f'{PATH}{identifier}/').data['runs']
        self.assertEqual(len(runs), model_workspace.MAX_TEST_RUNS)
        self.assertEqual(runs[-1]['model_id'], str(model_workspace.MAX_TEST_RUNS + 1))

    def test_invalid_sets_and_runs_are_refused(self):
        for cases in ([], [{'id': '0', 'turns': []}], [{'id': '0', 'turns': ['a', 'b', 'c', 'd']}], CASES + [CASES[0]],
                      [{'id': '0', 'kind': 'maybe', 'turns': ['a']}], [{'id': '0', 'turns': ['a'], 'extra': 1}]):
            with self.subTest(cases=str(cases)[:60]):
                self.assertEqual(self.create(name=f'n{len(str(cases))}', cases=cases).status_code, 400)
        identifier = self.create().data['set_id']
        for results in ([{'case_id': '9', 'outcome': 'pass'}], [{'case_id': '0', 'outcome': 'great'}], [{'case_id': '0', 'outcome': 'pass'}] * 2):
            with self.subTest(results=results):
                self.assertEqual(self.client.post(f'{PATH}{identifier}/runs/', {'model_id': 'm', 'model_name': 'm', 'results': results}, format='json').status_code, 400)
