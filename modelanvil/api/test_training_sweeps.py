from unittest.mock import patch

from django.test import TestCase
from rest_framework.test import APIClient

from modelanvil.core.models import IdempotencyKey
from modelanvil.identity.models import ApiKey, Membership, Role, Tenant, User, generate_api_key
from modelanvil.runners.models import Model, ModelVersion, TokenizerVersion, TrainingRun


class TrainingSweepApiTests(TestCase):
    url = '/api/v1/training-runs/sweep/'

    def setUp(self):
        self.tenant = Tenant.objects.create(slug='sweep-org', name='Sweep Org')
        user = User.objects.create_user(email='admin@sweep.test', password='testpassword123')
        Membership.objects.create(tenant=self.tenant, user=user, role=Role.ADMIN)
        secret, secret_hash = generate_api_key()
        ApiKey.objects.create(tenant=self.tenant, name='key', secret_hash=secret_hash, role=Role.ADMIN)
        self.client = APIClient()
        self.client.credentials(HTTP_AUTHORIZATION=f'Bearer {secret}')
        self.tokenizer = TokenizerVersion.objects.create(tenant_id=self.tenant.tenant_id, name='tok', vocabulary_size=1000)
        model = Model.objects.create(tenant_id=self.tenant.tenant_id, name='base', intended_tasks=['chat'])
        self.version = ModelVersion.objects.create(tenant_id=self.tenant.tenant_id, model=model, revision_no=1,
            architecture_ref='transformer', tokenizer=self.tokenizer, state=ModelVersion.State.QUALIFIED)

    def base(self, **extra):
        return {'execution_mode': 'simulation', 'recipe_type': 'lora_adapter', 'tokenizer_version': self.tokenizer.pk,
                'base_model_version': self.version.pk, 'initialization_seed': 3, 'total_steps': 20, **extra}

    def test_check_lists_every_trial_without_creating_runs(self):
        response = self.client.post(self.url, {'base': self.base(), 'vary': {'total_steps': [10, 40], 'initialization_seed': [1, 2]}}, format='json')
        self.assertEqual(response.status_code, 200, response.data)
        self.assertTrue(response.data['ready'])
        self.assertEqual([t['label'] for t in response.data['trials']], ['10 steps · seed 1', '10 steps · seed 2', '40 steps · seed 1', '40 steps · seed 2'])
        self.assertEqual(response.data['total_steps'], 100)
        self.assertEqual(TrainingRun.objects.count(), 0)

    def test_check_reports_a_trial_that_fails_validation(self):
        response = self.client.post(self.url, {'base': self.base(base_model_version=None), 'vary': {'initialization_seed': [1, 2]}}, format='json')
        self.assertEqual(response.status_code, 200, response.data)
        self.assertFalse(response.data['ready'])
        self.assertIn('base_model_version', response.data['trials'][0]['problems'][0])

    def test_confirm_launches_tagged_runs_that_differ_only_in_the_varied_setting(self):
        response = self.client.post(self.url, {'base': self.base(), 'vary': {'initialization_seed': [1, 2, 3]}, 'confirm': True}, format='json')
        self.assertEqual(response.status_code, 201, response.data)
        runs = TrainingRun.objects.order_by('initialization_seed')
        self.assertEqual([r.initialization_seed for r in runs], [1, 2, 3])
        self.assertEqual({r.total_steps for r in runs}, {20})
        tags = [r.hardware_config['sweep'] for r in runs]
        self.assertEqual({t['id'] for t in tags}, {response.data['sweep_id']})
        self.assertEqual([t['index'] for t in tags], [0, 1, 2])
        self.assertEqual(tags[0]['label'], 'seed 1')
        self.assertEqual(response.data['runs'][0]['runtime']['sweep']['size'], 3)

    def test_learning_rate_goes_into_hyperparameters(self):
        response = self.client.post(self.url, {'base': self.base(hyperparameters={'validation_interval': 5}),
            'vary': {'learning_rate': [1e-4, 5e-4]}, 'confirm': True}, format='json')
        self.assertEqual(response.status_code, 201, response.data)
        self.assertEqual(sorted(r.hyperparameters['learning_rate'] for r in TrainingRun.objects.all()), [1e-4, 5e-4])
        self.assertTrue(all(r.hyperparameters['validation_interval'] == 5 for r in TrainingRun.objects.all()))

    def test_a_failing_trial_starts_nothing(self):
        from rest_framework import serializers
        from modelanvil.api import training_admission
        real = training_admission.admit_training
        calls = []
        def flaky(serializer, request):
            calls.append(1)
            if len(calls) == 2:
                raise serializers.ValidationError({'budget_policy_id': 'Budget exhausted.'})
            return real(serializer, request)
        with patch('modelanvil.api.training_admission.admit_training', flaky):
            response = self.client.post(self.url, {'base': self.base(), 'vary': {'initialization_seed': [1, 2]}, 'confirm': True},
                format='json', HTTP_IDEMPOTENCY_KEY='sweep-1')
        self.assertEqual(response.status_code, 400)
        self.assertIn('No trials started', str(response.json()))
        self.assertIn('Budget exhausted', str(response.json()))
        self.assertEqual(TrainingRun.objects.count(), 0)
        self.assertFalse(IdempotencyKey.objects.filter(key='sweep-1').exists())

    def test_worker_sweeps_need_an_idempotency_key_and_replay_it(self):
        response = self.client.post(self.url, {'base': self.base(execution_mode='worker'), 'vary': {'initialization_seed': [1, 2]}, 'confirm': True}, format='json')
        self.assertEqual(response.status_code, 400)
        self.assertIn('Idempotency-Key', str(response.json()))
        body = {'base': self.base(), 'vary': {'initialization_seed': [1, 2]}, 'confirm': True}
        first = self.client.post(self.url, body, format='json', HTTP_IDEMPOTENCY_KEY='sweep-2')
        again = self.client.post(self.url, body, format='json', HTTP_IDEMPOTENCY_KEY='sweep-2')
        self.assertEqual(first.status_code, 201)
        self.assertEqual(again.data['sweep_id'], first.data['sweep_id'])
        self.assertEqual(TrainingRun.objects.count(), 2)

    def test_rejects_bad_grids_and_unknown_fields(self):
        for body, field in [({'base': self.base(), 'vary': {'learning_rate': [1e-4]}}, 'vary'),
                            ({'base': self.base(), 'vary': {'batch_size': [1, 2]}}, 'vary'),
                            ({'base': 'x', 'vary': {'initialization_seed': [1, 2]}}, 'base')]:
            response = self.client.post(self.url, body, format='json')
            self.assertEqual(response.status_code, 400)
            self.assertIn(f"'path': '{field}'", str(response.json()))
        response = self.client.post(self.url, {'base': self.base(), 'vary': {}, 'extra': 1}, format='json')
        self.assertEqual(response.status_code, 400)
