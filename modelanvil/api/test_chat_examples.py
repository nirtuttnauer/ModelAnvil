"""Saved chat replies become project-scoped training records and export as fine-tuning JSONL."""
import json

from django.test import TestCase
from rest_framework.test import APIClient

from modelanvil.core.tenancy import reset_context, set_active_tenant
from modelanvil.data.training_import import source_records
from modelanvil.identity.models import ApiKey, Project, Role, Team, Tenant, generate_api_key
from modelanvil.runners.models import ChatConversation

PATH = '/api/v1/chat-examples/'
TURN = [{'role': 'system', 'content': 'Be brief.'}, {'role': 'user', 'content': 'Refund window?'}, {'role': 'assistant', 'content': '30 days.'}]


class ChatExampleTests(TestCase):
    def setUp(self):
        self.addCleanup(reset_context)
        tenant = Tenant.objects.create(slug='examples', name='Examples')
        team = Team.objects.create(tenant_id=tenant.pk, slug='team', name='Team')
        self.one = Project.objects.create(tenant_id=tenant.pk, team=team, slug='one', name='One')
        two = Project.objects.create(tenant_id=tenant.pk, team=team, slug='two', name='Two')
        set_active_tenant(tenant.pk)
        self.conversation = ChatConversation.objects.create(tenant_id=tenant.pk, project=self.one, title='t', messages=TURN)
        self.foreign = ChatConversation.objects.create(tenant_id=tenant.pk, project=two, title='t', messages=TURN)
        set_active_tenant(None)
        self.client, self.other = self.client_for(tenant, self.one, Role.ENGINEER), self.client_for(tenant, two, Role.ENGINEER)

    def client_for(self, tenant, project, role):
        secret, hashed = generate_api_key()
        ApiKey.objects.create(tenant=tenant, project=project, name=project.slug, role=role, secret_hash=hashed)
        client = APIClient(); client.credentials(HTTP_AUTHORIZATION='Bearer ' + secret)
        return client

    def test_save_list_export_and_delete(self):
        saved = self.client.post(PATH, {'messages': TURN, 'conversation_id': str(self.conversation.conversation_id), 'model_name': 'Qwen', 'edited': True}, format='json')
        self.assertEqual(saved.status_code, 201, saved.content)
        self.assertEqual(str(saved.data['source_conversation_id']), str(self.conversation.conversation_id))
        self.assertEqual(len(self.client.get(PATH).data), 1)
        self.assertEqual(self.other.get(PATH).data, [])
        exported = self.client.get(PATH + 'export/')
        self.assertEqual(exported.status_code, 200)
        self.assertEqual(json.loads(exported.content.decode().splitlines()[0]), {'messages': TURN})
        self.assertEqual(len(source_records(exported.content)), 1)  # the fine-tuning import accepts it
        self.assertEqual(self.other.delete(f"{PATH}{saved.data['example_id']}/").status_code, 404)
        self.assertEqual(self.client.delete(f"{PATH}{saved.data['example_id']}/").status_code, 204)

    def test_invalid_examples_are_refused(self):
        for body in ({'messages': TURN[:2]}, {'messages': [{'role': 'assistant', 'content': 'x'}]}, {'messages': []},
                     {'messages': TURN, 'conversation_id': str(self.foreign.conversation_id)}, {'messages': TURN, 'extra': 1}):
            with self.subTest(body=str(body)[:50]):
                self.assertEqual(self.client.post(PATH, body, format='json').status_code, 400)
