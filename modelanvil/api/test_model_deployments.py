"""Named deployments: apps call one stable name; redeploy and rollback swap the version behind it."""
import tempfile

from django.conf import settings
from django.test import SimpleTestCase, TestCase, override_settings
from rest_framework.test import APIClient

from modelanvil.core.tenancy import reset_context
from modelanvil.identity.models import ApiKey, Project, Role, Team, Tenant, generate_api_key
from modelanvil.runners import deployments

PATH = '/api/v1/deployments/'


class DeploymentRulesTests(SimpleTestCase):
    def test_names(self):
        for good in ('support-bot', 'a', 'v2', 'my-model-2'):
            self.assertEqual(deployments.validate_name(good), good)
        for bad in ('', '-x', 'x-', 'Support', 'a_b', 'a' * 49, '0190f3c2-7a1b-7c3d-8e4f-1234567890ab', None, 3):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                deployments.validate_name(bad)
        self.assertEqual(deployments.suggested_name('Support bot · v2!'), 'support-bot-v2')
        self.assertEqual(deployments.suggested_name('***'), 'my-model')

    def test_apply_fills_only_what_the_request_leaves_out(self):
        class Version: model_version_id = 'abc'
        class Deployment: model_version = Version(); system_prompt = 'Be brief.'; temperature = 0.3; max_tokens = 64
        body = deployments.apply({'model': 'support-bot', 'messages': [{'role': 'user', 'content': 'Hi'}]}, Deployment())
        self.assertEqual(body, {'model': 'abc', 'temperature': 0.3, 'max_tokens': 64,
                                'messages': [{'role': 'system', 'content': 'Be brief.'}, {'role': 'user', 'content': 'Hi'}]})
        own = deployments.apply({'model': 'x', 'temperature': 0, 'max_completion_tokens': 9,
                                 'messages': [{'role': 'system', 'content': 'Mine'}, {'role': 'user', 'content': 'Hi'}]}, Deployment())
        self.assertEqual((own['temperature'], own['messages'][0]['content'], 'max_tokens' in own), (0, 'Mine', False))

    def test_settings_ranges(self):
        for bad in ({'temperature': 3}, {'temperature': True}, {'max_tokens': 0}, {'max_tokens': 257}, {'system_prompt': 'x' * 8001}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                deployments.validate_settings(**bad)


@override_settings(ALLOWED_HOSTS=['testserver'])
class DeploymentApiTests(TestCase):
    def setUp(self):
        self.addCleanup(reset_context)
        storage = tempfile.TemporaryDirectory(); self.addCleanup(storage.cleanup)
        override = override_settings(MODELANVIL={**settings.MODELANVIL, 'artifact_backend': 'filesystem', 'artifact_root': storage.name})
        override.enable(); self.addCleanup(override.disable)
        tenant = Tenant.objects.create(slug='deploy', name='Deploy')
        team = Team.objects.create(tenant_id=tenant.pk, slug='team', name='Team')
        self.project = Project.objects.create(tenant_id=tenant.pk, team=team, slug='one', name='One')
        other = Project.objects.create(tenant_id=tenant.pk, team=team, slug='two', name='Two')
        self.client = self.client_for(tenant, self.project, Role.ENGINEER)
        self.viewer = self.client_for(tenant, self.project, Role.VIEWER)
        self.other = self.client_for(tenant, other, Role.ENGINEER)
        self.first, self.second = self.model('First model'), self.model('Second model')

    def client_for(self, tenant, project, role):
        secret, hashed = generate_api_key()
        ApiKey.objects.create(tenant=tenant, project=project, name=f'{project.slug}-{role}', role=role, secret_hash=hashed)
        client = APIClient(); client.credentials(HTTP_AUTHORIZATION='Bearer ' + secret)
        return client

    def model(self, name):
        response = self.client.post('/api/v1/model-versions/initialize-cpu/', {'name': name, 'seed': 42}, format='json')
        self.assertEqual(response.status_code, 201, response.data)
        return response.data['model_version']['model_version_id']

    def deploy(self, version, client=None, **extra):
        return (client or self.client).post(PATH, {'name': 'support-bot', 'model_version': version, **extra}, format='json')

    def chat(self, model, **extra):
        return self.client.post('/api/v1/inference/chat/completions',
            {'model': model, 'messages': [{'role': 'user', 'content': 'hi'}], 'max_tokens': 2, **extra}, format='json')

    def test_deploy_call_by_name_redeploy_and_roll_back(self):
        self.assertEqual(self.deploy(self.first, system_prompt='Answer briefly.').status_code, 400)  # plain-prompt model
        created = self.deploy(self.first, max_tokens=4)
        self.assertEqual(created.status_code, 201, created.content)
        self.assertEqual((created.data['model_version_id'], created.data['can_roll_back']), (self.first, False))
        reply = self.chat('support-bot')
        self.assertEqual(reply.status_code, 200, reply.content)
        self.assertEqual(reply['X-ModelAnvil-Deployment'], f'support-bot; model={self.first}')
        listed = self.client.get('/api/v1/inference/models').json()['data']
        self.assertEqual(listed[0]['id'], 'support-bot')
        self.assertEqual(listed[0]['deployment']['model_version_id'], self.first)
        self.assertIn(self.first, [entry['id'] for entry in listed])

        moved = self.deploy(self.second)
        self.assertEqual(moved.status_code, 200, moved.content)
        self.assertTrue(moved.data['can_roll_back'])
        self.assertEqual(self.chat('support-bot')['X-ModelAnvil-Deployment'], f'support-bot; model={self.second}')
        back = self.client.post(f'{PATH}support-bot/rollback/')
        self.assertEqual(back.status_code, 200, back.content)
        self.assertEqual(back.data['model_version_id'], self.first)
        self.assertEqual([h['action'] for h in back.data['history']], ['rollback', 'deploy', 'deploy'])

    def test_project_scope_roles_and_validation(self):
        self.assertEqual(self.deploy(self.first).status_code, 201)
        self.assertEqual(self.other.get(PATH).json()['results'], [])
        self.assertEqual(self.other.get(f'{PATH}support-bot/').status_code, 404)
        self.assertEqual(self.deploy(self.first, client=self.other).status_code, 400)  # model is in another project
        self.assertEqual(self.viewer.get(PATH).status_code, 200)
        self.assertEqual(self.deploy(self.first, client=self.viewer).status_code, 403)
        self.assertEqual(self.client.post(f'{PATH}support-bot/rollback/').status_code, 400)  # nothing earlier
        for body in ({'name': 'Bad Name', 'model_version': self.first}, {'name': 'x', 'model_version': 'nope'},
                     {'name': 'x', 'model_version': self.first, 'temperature': 9}, {'name': 'x', 'model_version': self.first, 'surprise': 1}):
            with self.subTest(body=body):
                self.assertEqual(self.client.post(PATH, body, format='json').status_code, 400)
        self.assertEqual(self.client.delete(f'{PATH}support-bot/').status_code, 204)
        self.assertEqual(self.chat('support-bot').status_code, 400)  # unknown names fail the model ID check
