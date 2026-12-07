"""Chat presets are named settings scoped to one project."""
from django.test import TestCase
from rest_framework.test import APIClient

from modelanvil.core.tenancy import reset_context
from modelanvil.identity.models import ApiKey, Project, Role, Team, Tenant, generate_api_key

PATH = '/api/v1/chat-presets/'


class ChatPresetTests(TestCase):
    def setUp(self):
        self.addCleanup(reset_context)
        tenant = Tenant.objects.create(slug='presets', name='Presets')
        team = Team.objects.create(tenant_id=tenant.pk, slug='team', name='Team')
        one = Project.objects.create(tenant_id=tenant.pk, team=team, slug='one', name='One')
        two = Project.objects.create(tenant_id=tenant.pk, team=team, slug='two', name='Two')
        self.client, self.other, self.viewer = (self.client_for(tenant, one, Role.ENGINEER), self.client_for(tenant, two, Role.ENGINEER),
            self.client_for(tenant, one, Role.VIEWER))

    def client_for(self, tenant, project, role):
        secret, hashed = generate_api_key()
        ApiKey.objects.create(tenant=tenant, project=project, name=f'{project.slug}-{role}', role=role, secret_hash=hashed)
        client = APIClient(); client.credentials(HTTP_AUTHORIZATION='Bearer ' + secret)
        return client

    def test_create_list_update_delete_within_project(self):
        body = {'name': 'Support agent', 'description': 'Friendly and brief', 'system_prompt': 'You are a support agent.', 'temperature': 0.7, 'max_tokens': 200, 'seed': 7, 'prompt_format': 'model'}
        created = self.client.post(PATH, body, format='json')
        self.assertEqual(created.status_code, 201, created.content)
        path = f"{PATH}{created.data['preset_id']}/"
        self.assertEqual([p['name'] for p in self.client.get(PATH).data], ['Support agent'])
        self.assertEqual(self.other.get(PATH).data, [])
        self.assertEqual(self.other.get(path).status_code, 404)
        self.assertEqual(self.viewer.get(PATH).status_code, 200)
        self.assertEqual(self.viewer.post(PATH, {**body, 'name': 'x'}, format='json').status_code, 403)
        updated = self.client.patch(path, {'temperature': 0.2}, format='json')
        self.assertEqual(updated.status_code, 200, updated.content)
        self.assertEqual(updated.data['temperature'], 0.2)
        self.assertEqual(self.client.post(PATH, body, format='json').status_code, 400)  # duplicate name
        self.assertEqual(self.other.post(PATH, body, format='json').status_code, 201)  # same name elsewhere is fine
        self.assertEqual(self.client.delete(path).status_code, 204)
        self.assertEqual(self.client.get(PATH).data, [])

    def test_invalid_settings_are_refused(self):
        for body in ({'name': ''}, {'name': '   '}, {'name': 'x', 'temperature': 3}, {'name': 'x', 'max_tokens': 0}, {'name': 'x', 'prompt_format': 'other'},
                     {'name': 'x', 'system_prompt': 'y' * 8001}, {'name': 'x', 'unknown': True}, {'name': 'x' * 81}):
            with self.subTest(body=str(body)[:40]):
                self.assertEqual(self.client.post(PATH, body, format='json').status_code, 400)
