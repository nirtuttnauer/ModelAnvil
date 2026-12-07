"""Saved conversations keep validated earlier versions after an edit or regenerate."""
from django.test import TestCase
from rest_framework.test import APIClient

from modelanvil.core.tenancy import reset_context, set_active_tenant
from modelanvil.identity.models import ApiKey, Project, Role, Team, Tenant, generate_api_key
from modelanvil.runners.models import Model, ModelVersion, TokenizerVersion
from modelanvil.runners.training.runtime import RUNTIME_ID


class ConversationBranchTests(TestCase):
    def setUp(self):
        self.addCleanup(reset_context)
        tenant = Tenant.objects.create(slug='branches', name='Branches')
        set_active_tenant(tenant.pk)
        team = Team.objects.create(tenant_id=tenant.pk, slug='team', name='Team')
        project = Project.objects.create(tenant_id=tenant.pk, team=team, slug='one', name='One')
        tokenizer = TokenizerVersion.objects.create(tenant_id=tenant.pk, project=project, name='Character', vocabulary_size=4, compatibility={})
        parent = Model.objects.create(tenant_id=tenant.pk, project=project, name='Local')
        self.version = ModelVersion.objects.create(tenant_id=tenant.pk, project=project, model=parent, revision_no=1,
            tokenizer=tokenizer, architecture_ref=RUNTIME_ID, artifact_manifest_id='unused', metadata={})
        set_active_tenant(None)
        secret, hashed = generate_api_key()
        ApiKey.objects.create(tenant=tenant, project=project, name='local', role=Role.ENGINEER, secret_hash=hashed)
        self.client = APIClient(); self.client.credentials(HTTP_AUTHORIZATION='Bearer ' + secret)
        self.config = {'model': str(self.version.model_version_id), 'device': 'cpu', 'max_tokens': 32, 'temperature': 0, 'seed': 42, 'prompt_format': 'plain'}

    def save(self, **extra):
        return self.client.post('/api/v1/chat-conversations/', {'title': 'Edited chat', 'messages': [{'role': 'user', 'content': 'hello there'}],
            'configuration': {**self.config, **extra}}, format='json')

    def test_earlier_versions_round_trip(self):
        earlier = [{'role': 'user', 'content': 'hello'}, {'role': 'assistant', 'content': 'hi'}]
        response = self.save(branches=[earlier], branch_slot=0)
        self.assertEqual(response.status_code, 201, response.content)
        saved = self.client.get(f"/api/v1/chat-conversations/{response.data['conversation_id']}/").data
        self.assertEqual(saved['configuration']['branches'], [earlier])
        self.assertEqual(saved['configuration']['branch_slot'], 0)
        self.assertEqual(self.save().status_code, 201)

    def test_invalid_versions_are_refused(self):
        earlier = [{'role': 'user', 'content': 'hello'}]
        for extra in ({'branches': [earlier] * 9}, {'branches': [[{'role': 'robot', 'content': 'x'}]]}, {'branches': 'x'},
                      {'branches': [earlier], 'branch_slot': 2}, {'branches': [earlier], 'branch_slot': '0'},
                      {'branches': [[{'role': 'user', 'content': 'x' * 32001}]]}, {'branches': [[]]}):
            with self.subTest(extra=str(extra)[:60]):
                self.assertEqual(self.save(**extra).status_code, 400)
