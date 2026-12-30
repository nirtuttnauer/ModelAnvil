"""What a run measured inside its model: only its own workspace reads it, and a reader can ask for what is new."""
from datetime import timedelta

from django.test import TestCase, override_settings
from django.utils import timezone
from rest_framework.test import APIClient

from modelanvil.identity.models import ApiKey, Role, Tenant, generate_api_key
from modelanvil.runners.models import TokenizerVersion, TrainingInsight, TrainingRun


@override_settings(ALLOWED_HOSTS=['testserver'])
class TrainingInsideTests(TestCase):
    def setUp(self):
        self.one, self.two = (Tenant.objects.create(slug=s, name=s) for s in ('inside-one', 'inside-two'))
        tokenizer = TokenizerVersion.objects.create(tenant_id=self.one.pk, name='t', vocabulary_size=16)
        self.run_row = TrainingRun.objects.create(tenant_id=self.one.pk, recipe_type='lora_adapter', status='running',
                                                  tokenizer_version=tokenizer, total_steps=9, current_step=2)
        self.url = f'/api/v1/training-runs/{self.run_row.run_id}/inside/'

    def client_of(self, tenant):
        secret, digest = generate_api_key()
        ApiKey.objects.create(tenant=tenant, name='test', role=Role.OWNER, secret_hash=digest)
        client = APIClient()
        client.credentials(HTTP_AUTHORIZATION=f'Bearer {secret}')
        return client

    def add(self, kind, step, **payload):
        return TrainingInsight.objects.create(tenant_id=self.one.pk, training_run=self.run_row, kind=kind, step=step, payload=payload)

    def test_a_run_that_measured_nothing_answers_with_no_rows(self):
        body = self.client_of(self.one).get(self.url).json()
        self.assertEqual((body['rows'], body['cursor'], body['status'], body['current_step'], body['total_steps']), ([], None, 'running', 2, 9))

    def test_the_cursor_leaves_out_what_was_sent_and_brings_what_changed(self):
        client = self.client_of(self.one)
        old, look = self.add('start', 0, layers=['layers.0']), self.add('look', 2, done=False)
        TrainingInsight.objects.filter(pk=old.pk).update(updated_at=timezone.now() - timedelta(minutes=5))
        first = client.get(self.url).json()
        self.assertEqual(first['rows'], [{'kind': 'start', 'step': 0, 'layers': ['layers.0']}, {'kind': 'look', 'step': 2, 'done': False}])
        look.payload = {'done': True}
        look.save()
        again = client.get(self.url, {'since': first['cursor']}).json()
        self.assertEqual(again['rows'], [{'kind': 'look', 'step': 2, 'done': True}])
        self.assertGreater(again['cursor'], first['cursor'])
        self.assertEqual(client.get(self.url, {'since': 'yesterday'}).status_code, 400)

    def test_another_workspace_cannot_read_it(self):
        self.add('start', 0, layers=[])
        self.assertEqual(self.client_of(self.two).get(self.url).status_code, 404)

    def test_the_text_of_the_mapped_examples_comes_from_the_dataset(self):
        from unittest.mock import patch
        from modelanvil.artifacts.models import Dataset, DatasetRevision
        url, client = f'{self.url}examples/', self.client_of(self.one)
        self.assertEqual(client.get(url).json(), {'examples': {}, 'missing': 0})
        self.add('start', 0, map={'examples': ['a', 'gone']})
        self.assertEqual(client.get(url).json(), {'examples': {}, 'missing': 2})
        dataset = Dataset.objects.create(tenant_id=self.one.pk, name='mine')
        self.run_row.dataset_revision = DatasetRevision.objects.create(tenant_id=self.one.pk, dataset=dataset, revision_no=1, manifest_digest='0' * 64)
        self.run_row.save()
        chat = [{'type': 'text', 'role': 'system', 'text': 'Sort the message.'}, {'type': 'text', 'role': 'user', 'text': 'Where is my order?'}, {'type': 'text', 'role': 'assistant', 'text': 'delivery'}]
        rows = [{'sample_id': 'a', 'blocks': chat}, {'sample_id': 'not on the map', 'blocks': chat}]
        with patch('modelanvil.data.prepared.prepared_manifest', return_value={'rows': rows}):
            self.assertEqual(client.get(url).json(), {'examples': {'a': {'text': 'Where is my order?', 'answer': 'delivery'}}, 'missing': 1})
            self.assertEqual(self.client_of(self.two).get(url).status_code, 404)
        with patch('modelanvil.data.prepared.prepared_manifest', side_effect=ValueError('deleted')):
            self.assertEqual(client.get(url).json(), {'examples': {}, 'missing': 2})
