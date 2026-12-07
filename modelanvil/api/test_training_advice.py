from unittest.mock import patch

from django.test import TestCase
from rest_framework.test import APIClient

from modelanvil.artifacts.models import Dataset, DatasetRevision
from modelanvil.identity.models import ApiKey, Membership, Role, Tenant, User, generate_api_key
from modelanvil.runners.models import Model, ModelVersion, TokenizerVersion, TrainingRun

GIB = 1024 ** 3


class TrainingAdviceApiTests(TestCase):
    url = '/api/v1/training-runs/advice/'

    def setUp(self):
        self.tenant = Tenant.objects.create(slug='advice-org', name='Advice Org')
        user = User.objects.create_user(email='admin@advice.test', password='testpassword123')
        Membership.objects.create(tenant=self.tenant, user=user, role=Role.ADMIN)
        secret, secret_hash = generate_api_key()
        ApiKey.objects.create(tenant=self.tenant, name='key', secret_hash=secret_hash, role=Role.ADMIN)
        self.client = APIClient()
        self.client.credentials(HTTP_AUTHORIZATION=f'Bearer {secret}')
        tokenizer = TokenizerVersion.objects.create(tenant_id=self.tenant.tenant_id, name='tok', vocabulary_size=1000)
        model = Model.objects.create(tenant_id=self.tenant.tenant_id, name='SmolLM2 135M', intended_tasks=['chat'])
        self.version = ModelVersion.objects.create(tenant_id=self.tenant.tenant_id, model=model, revision_no=1,
            architecture_ref='transformer', tokenizer=tokenizer, parameters_count=135_000_000, state=ModelVersion.State.QUALIFIED)
        dataset = Dataset.objects.create(tenant_id=self.tenant.tenant_id, name='support')
        self.revision = DatasetRevision.objects.create(tenant_id=self.tenant.tenant_id, dataset=dataset, revision_no=1,
            manifest_digest='b' * 64, state=DatasetRevision.State.PUBLISHED)

    def manifest(self, count):
        rows = [{'sample_id': f's{i}', 'blocks': [{'role': 'user', 'text': 'q' * 200}, {'role': 'assistant', 'text': 'a' * 400}]} for i in range(count)]
        rows.append({'sample_id': 'held', 'blocks': [{'text': 'x' * 40000}]})
        return {'rows': rows, 'split_manifest': {'train': [f's{i}' for i in range(count)], 'validation': ['held'], 'test': []}}

    def test_recommends_from_model_dataset_and_reported_hardware(self):
        with patch('modelanvil.api.resource_inspection.prepared_manifest', return_value=self.manifest(300)):
            response = self.client.post(self.url, {'base_model_version': self.version.pk, 'dataset_revision': self.revision.pk,
                'hardware': {'backend': 'mps', 'memory_bytes': 16 * GIB, 'name': 'MacBook'}}, format='json')
        self.assertEqual(response.status_code, 200, response.data)
        data = response.data
        self.assertEqual(data['model']['name'], 'SmolLM2 135M')
        self.assertEqual(data['dataset']['examples'], 300)
        # Held-out rows are not counted; 600 characters is about 151 tokens.
        self.assertEqual(data['dataset']['p95_tokens'], 151)
        self.assertEqual(data['plan']['method'], 'lora')
        self.assertEqual(data['plan']['sequence_length'], 256)
        self.assertEqual(data['hardware']['basis'], 'reported')
        self.assertEqual(data['apply'], {'recipe_type': 'lora_adapter', 'total_steps': 900, 'learning_rate': 2e-4})
        self.assertEqual(TrainingRun.objects.count(), 0)

    def test_falls_back_to_this_computer_without_a_dataset(self):
        response = self.client.post(self.url, {'parameters': 1_700_000_000}, format='json')
        self.assertEqual(response.status_code, 200, response.data)
        self.assertEqual(response.data['hardware']['basis'], 'api_host')
        self.assertIsNone(response.data['apply']['total_steps'])

    def test_rejects_unknown_fields_and_missing_size(self):
        self.assertEqual(self.client.post(self.url, {'parameters': 10**8, 'surprise': 1}, format='json').status_code, 400)
        self.version.parameters_count = None
        self.version.save()
        response = self.client.post(self.url, {'base_model_version': self.version.pk}, format='json')
        self.assertEqual(response.status_code, 400)
        self.assertIn('parameter count', str(response.json()))

    def test_other_tenants_model_is_not_visible(self):
        other = Tenant.objects.create(slug='other', name='Other')
        tokenizer = TokenizerVersion.objects.create(tenant_id=other.tenant_id, name='tok', vocabulary_size=10)
        model = Model.objects.create(tenant_id=other.tenant_id, name='secret', intended_tasks=['chat'])
        version = ModelVersion.objects.create(tenant_id=other.tenant_id, model=model, revision_no=1, architecture_ref='x',
            tokenizer=tokenizer, parameters_count=10**8)
        response = self.client.post(self.url, {'base_model_version': version.pk}, format='json')
        self.assertEqual(response.status_code, 400)
