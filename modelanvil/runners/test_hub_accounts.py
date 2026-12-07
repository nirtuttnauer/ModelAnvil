"""Hugging Face account connection: encrypted at rest, verified once, never handed back."""
import json
from unittest.mock import patch

from django.test import TestCase, override_settings
from rest_framework.test import APIClient

from modelanvil.core.models import AuditEvent
from modelanvil.core.tenancy import reset_context
from modelanvil.identity.models import ApiKey, Project, Role, Team, Tenant, generate_api_key
from modelanvil.runners import hub_accounts, model_catalog
from modelanvil.runners.models import HubCredential

TOKEN = 'hf_' + 'a1B2c3D4e5' * 3
IDENTITY = {'username': 'nir', 'token_name': 'modelanvil', 'token_role': 'read', 'organizations': ['acme']}


@override_settings(ALLOWED_HOSTS=['testserver'], MODELANVIL_HUB_TOKENS={})
class HubAccountTests(TestCase):
    def setUp(self):
        self.tenant = Tenant.objects.create(slug='hub', name='Hub')
        team = Team.objects.create(tenant_id=self.tenant.pk, slug='team', name='Team')
        self.project = Project.objects.create(tenant_id=self.tenant.pk, team=team, slug='one', name='One')
        self.addCleanup(reset_context)

    def client_for(self, role):
        secret, hashed = generate_api_key()
        ApiKey.objects.create(tenant=self.tenant, project=self.project, name=f'k-{role}', role=role, secret_hash=hashed)
        client = APIClient(); client.credentials(HTTP_AUTHORIZATION='Bearer ' + secret)
        return client

    def test_encryption_round_trip_and_key_change(self):
        cipher = hub_accounts.encrypt_token(TOKEN)
        self.assertNotIn(TOKEN, cipher)
        self.assertEqual(hub_accounts.decrypt_token(cipher), TOKEN)
        with override_settings(SECRET_KEY='a-different-secret-key-for-this-test-only'):
            self.assertIsNone(hub_accounts.decrypt_token(cipher))

    def test_token_text_is_checked_before_any_network_call(self):
        for bad in ['', 'abc', 'hf_ab cd', 'ghp_' + 'x' * 30, 'hf_' + 'x' * 300, None]:
            with self.assertRaises(ValueError):
                hub_accounts._check_token_text(bad)

    @patch('modelanvil.runners.hub_accounts.verify_token', return_value=IDENTITY)
    def test_connect_stores_ciphertext_and_hub_token_uses_it(self, _):
        hub_accounts.connect(self.tenant.pk, self.project.pk, TOKEN, 'actor')
        credential = HubCredential.all_objects.get(project=self.project)
        self.assertNotEqual(credential.token_ciphertext, TOKEN)
        self.assertEqual(credential.token_hint, TOKEN[-4:])
        self.assertEqual(model_catalog.hub_token(self.tenant.pk, self.project.pk), TOKEN)
        status = hub_accounts.status(self.tenant.pk, self.project.pk)
        self.assertEqual((status['connected'], status['source'], status['username']), (True, 'project', 'nir'))
        self.assertNotIn(TOKEN, json.dumps(status))

    @patch('modelanvil.runners.hub_accounts.verify_token', return_value=IDENTITY)
    def test_environment_token_wins_and_blocks_management(self, _):
        hub_accounts.connect(self.tenant.pk, self.project.pk, TOKEN, 'actor')
        with override_settings(MODELANVIL_HUB_TOKENS={f'{self.tenant.pk}:{self.project.pk}': 'hf_installed_by_owner'}):
            self.assertEqual(model_catalog.hub_token(self.tenant.pk, self.project.pk), 'hf_installed_by_owner')
            status = hub_accounts.status(self.tenant.pk, self.project.pk)
            self.assertEqual((status['source'], status['can_manage']), ('environment', False))
            response = self.client_for(Role.ADMIN).post('/api/v1/hub-connection/', {'token': TOKEN}, format='json')
            self.assertEqual(response.status_code, 400)

    def test_unreadable_token_asks_to_reconnect_and_is_not_used(self):
        HubCredential.all_objects.create(tenant_id=self.tenant.pk, project=self.project, token_ciphertext='not-a-fernet-token',
            token_hint='abcd', username='nir')
        status = hub_accounts.status(self.tenant.pk, self.project.pk)
        self.assertEqual((status['connected'], status['needs_reconnect']), (False, True))
        self.assertFalse(model_catalog.hub_token(self.tenant.pk, self.project.pk))

    def test_no_account_means_anonymous(self):
        self.assertIs(model_catalog.hub_token(self.tenant.pk, self.project.pk), False)

    @patch('modelanvil.runners.hub_accounts.verify_token', return_value=IDENTITY)
    def test_api_connect_status_disconnect(self, verify):
        admin = self.client_for(Role.ADMIN)
        response = admin.post('/api/v1/hub-connection/', {'token': TOKEN}, format='json')
        self.assertEqual(response.status_code, 201, response.content)
        self.assertNotIn(TOKEN, response.content.decode())
        self.assertEqual(response.json()['organizations'], ['acme'])
        self.assertEqual(response['Cache-Control'], 'no-store')
        audit = AuditEvent.objects.filter(action='connect', resource_type='hub_credential').get()
        self.assertNotIn(TOKEN, json.dumps(audit.input_snapshot))
        viewer = self.client_for(Role.VIEWER)
        self.assertEqual(viewer.get('/api/v1/hub-connection/').json()['username'], 'nir')
        self.assertEqual(viewer.post('/api/v1/hub-connection/', {'token': TOKEN}, format='json').status_code, 403)
        self.assertEqual(viewer.delete('/api/v1/hub-connection/').status_code, 403)
        response = admin.delete('/api/v1/hub-connection/')
        self.assertFalse(response.json()['connected'])
        self.assertFalse(HubCredential.all_objects.exists())

    def test_rejected_token_hides_hub_error_and_stores_nothing(self):
        with patch('modelanvil.runners.hub_accounts.verify_token', side_effect=ValueError('Hugging Face did not accept this token.')):
            response = self.client_for(Role.ADMIN).post('/api/v1/hub-connection/', {'token': TOKEN}, format='json')
        self.assertEqual(response.status_code, 400)
        self.assertIn('did not accept', response.content.decode())
        self.assertFalse(HubCredential.all_objects.exists())

    def test_verify_error_text_never_echoes_upstream_detail(self):
        class Boom(Exception):
            pass
        with patch('huggingface_hub.HfApi.whoami', side_effect=Boom('upstream secret detail ' + TOKEN)), \
             patch('modelanvil.core.privacy.require_destination'), patch('modelanvil.core.privacy.install_hub_guard'):
            with self.assertRaises(ValueError) as caught:
                hub_accounts.verify_token(TOKEN, self.tenant.pk, self.project.pk)
        self.assertNotIn('upstream', str(caught.exception))
        self.assertNotIn(TOKEN, str(caught.exception))

    @patch('modelanvil.runners.hub_accounts.verify_token', return_value=IDENTITY)
    def test_gated_and_private_failures_say_what_to_do(self, _):
        from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError
        fallback = 'unavailable'
        gated = GatedRepoError.__new__(GatedRepoError); missing = RepositoryNotFoundError.__new__(RepositoryNotFoundError)
        self.assertIn('Connect your Hugging Face account', model_catalog._hub_failure(gated, self.tenant.pk, self.project.pk, fallback))
        self.assertIn('If it is private', model_catalog._hub_failure(missing, self.tenant.pk, self.project.pk, fallback))
        self.assertEqual(model_catalog._hub_failure(RuntimeError('x'), self.tenant.pk, self.project.pk, fallback), fallback)
        hub_accounts.connect(self.tenant.pk, self.project.pk, TOKEN, 'actor')
        self.assertIn('accept its terms', model_catalog._hub_failure(gated, self.tenant.pk, self.project.pk, fallback))
        self.assertIn('connected Hugging Face account can see', model_catalog._hub_failure(missing, self.tenant.pk, self.project.pk, fallback))

    def test_account_models_need_a_connection(self):
        response = self.client_for(Role.VIEWER).get('/api/v1/hub-connection/models/')
        self.assertEqual(response.status_code, 400)
        self.assertIn('Connect a Hugging Face account', response.content.decode())

    @patch('modelanvil.runners.hub_accounts.verify_token', return_value=IDENTITY)
    def test_account_models_list_user_and_orgs_newest_first(self, _):
        from types import SimpleNamespace
        hub_accounts.connect(self.tenant.pk, self.project.pk, TOKEN, 'actor')
        def model(repo, modified, private=False):
            from datetime import datetime, timezone
            return SimpleNamespace(id=repo, sha='a' * 40, pipeline_tag='text-generation', card_data=None, gated=False, private=private,
                downloads=1, likes=0, config={}, tags=[], siblings=[], safetensors=None, gguf=None, library_name=None,
                last_modified=datetime(2026, 12, modified, tzinfo=timezone.utc))
        calls = []
        class Client:
            def list_models(self, **kwargs):
                calls.append(kwargs)
                if kwargs['author'] == 'nir':
                    return [model('nir/old', 1), model('nir/support-slm', 6, private=True)]
                raise RuntimeError('org listing failed')
        with patch('modelanvil.runners.model_catalog.hub_client', return_value=Client()), patch('modelanvil.core.privacy.acquisition_scope'):
            response = self.client_for(Role.VIEWER).get('/api/v1/hub-connection/models/')
        self.assertEqual(response.status_code, 200, response.content)
        body = response.json()
        self.assertEqual([c['author'] for c in calls], ['nir', 'acme'])
        self.assertEqual([r['repo_id'] for r in body['results']], ['nir/support-slm', 'nir/old'])
        self.assertTrue(body['results'][0]['private'])
        self.assertEqual((body['owners'], body['unavailable']), (['nir', 'acme'], ['acme']))
