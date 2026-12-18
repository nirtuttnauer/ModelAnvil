"""Model passports: contents, signing, tampering, privacy and tenant isolation."""
import copy
import json
from datetime import timedelta

from django.test import TestCase, override_settings
from django.utils import timezone
from rest_framework.test import APIClient

from modelanvil.artifacts.models import Dataset, DatasetRevision
from modelanvil.data.models import DataSource, SourceSnapshot
from modelanvil.identity.models import ApiKey, Role, Tenant, generate_api_key
from modelanvil.runners import passport
from modelanvil.runners.models import (
    EvaluationCaseResult,
    EvaluationMetric,
    EvaluationRun,
    EvaluationSuite,
    EvaluationSuiteVersion,
    InferenceRequest,
    Model,
    ModelVersion,
    TokenizerVersion,
    TrainingCheckpoint,
    TrainingRun,
)
from modelanvil.identity.models import Project, Team


class PassportFixture(TestCase):
    """A finished run (triage r2) trained from triage r1, itself trained from an imported base."""

    def setUp(self):
        self.client = APIClient()
        self.one = Tenant.objects.create(slug='passport-one', name='One')
        self.two = Tenant.objects.create(slug='passport-two', name='Two')
        self.auth = {'HTTP_AUTHORIZATION': f'Bearer {self.key(self.one)}'}
        self.auth_two = {'HTTP_AUTHORIZATION': f'Bearer {self.key(self.two)}'}
        t = self.one.tenant_id
        team = Team.objects.create(tenant_id=t, name='Team', slug='team')
        self.project = Project.objects.create(tenant_id=t, team=team, name='Passports', slug='passports')
        self.tokenizer = TokenizerVersion.objects.create(tenant_id=t, name='tok', vocabulary_size=128)
        base_model = Model.objects.create(tenant_id=t, name='SmolLM2-135M')
        self.base = ModelVersion.objects.create(tenant_id=t, model=base_model, revision_no=1, tokenizer=self.tokenizer,
                                                architecture_ref='llama', parameters_count=135_000_000,
                                                metadata={'imported': True, 'repo_id': 'HuggingFaceTB/SmolLM2-135M'})
        source = DataSource.objects.create(tenant_id=t, name='Support tickets', kind='upload')
        snapshot = SourceSnapshot.objects.create(tenant_id=t, source=source, source_revision='v1', item_count=40,
                                                 state='ready', detail={'license': 'CC-BY-4.0'})
        dataset = Dataset.objects.create(tenant_id=t, name='tickets')
        self.revision = DatasetRevision.objects.create(tenant_id=t, dataset=dataset, revision_no=2, manifest_digest='m' * 64,
                                                       row_count=40, source_snapshots=[{'snapshot_id': str(snapshot.snapshot_id)}])
        # An earlier run made "triage r1"; this run continues from it to make "triage r2".
        self.triage = Model.objects.create(tenant_id=t, name='triage', description='Routes support tickets.',
                                           intended_tasks=['classification'])
        self.parent_output = ModelVersion.objects.create(tenant_id=t, model=self.triage, revision_no=1, tokenizer=self.tokenizer,
                                                         architecture_ref='llama', state='qualified')
        self.parent = self.make_run(self.base, self.parent_output, status='completed')
        self.output = ModelVersion.objects.create(tenant_id=t, model=self.triage, revision_no=2, tokenizer=self.tokenizer,
                                                  architecture_ref='llama', parameters_count=135_000_000)
        self.child = self.make_run(self.parent_output, self.output, status='completed')
        suite = EvaluationSuite.objects.create(tenant_id=t, name='Ticket labels')
        suite_version = EvaluationSuiteVersion.objects.create(tenant_id=t, suite=suite, revision_no=3,
                                                              cases=[{'id': 'a'}, {'id': 'b'}])
        evaluation = EvaluationRun.objects.create(
            tenant_id=t, suite_version=suite_version, candidate_model_version=self.output, baseline_model_version=self.base,
            status='completed', completed_at=timezone.now(),
            protocol_ref={'baseline_metrics': [{'key': 'accuracy', 'slice_name': 'all', 'value': 0.5}]})
        EvaluationMetric.objects.create(tenant_id=t, run=evaluation, key='accuracy', value=0.9, sample_count=2)
        EvaluationCaseResult.objects.create(tenant_id=t, run=evaluation, case_id='a', passed=True, score=1.0)
        EvaluationCaseResult.objects.create(tenant_id=t, run=evaluation, case_id='b', passed=False, score=0.0,
                                            input_prompt='My card number is 4111 and it was charged twice',
                                            expected_output='billing', candidate_output='shipping',
                                            failure_reason='Wrong label')
        for elapsed in (0.5, 1.0):
            InferenceRequest.objects.create(tenant_id=t, project=self.project, model_version=self.output, principal_id='p',
                                            input_digest='i', status='completed', usage={'completion_tokens': 50},
                                            elapsed_seconds=elapsed)

    @staticmethod
    def key(tenant):
        secret, digest = generate_api_key()
        ApiKey.objects.create(tenant=tenant, name='test', role=Role.OWNER, secret_hash=digest)
        return secret

    def make_run(self, base, output, *, status):
        now = timezone.now()
        run = TrainingRun.objects.create(
            tenant_id=self.one.tenant_id, recipe_type=TrainingRun.RecipeType.LORA_ADAPTER, status=status,
            base_model_version=base, tokenizer_version=self.tokenizer, dataset_revision=self.revision,
            output_model_version=output, total_steps=10, current_step=10,
            started_at=now - timedelta(minutes=5), completed_at=now,
            hardware_config={'execution_mode': 'worker', 'pins': {
                'runtime': 'hf-general-sft', 'contract_digest': 'c' * 16,
                'accelerator': {'host_key': 'secret-host', 'device': {'backend': 'mps', 'name': 'Apple M3', 'uuid': 'gpu-uuid'}}}},
            metrics_log=[{'step': s, 'loss': 2.0 - s / 10, 'tokens_per_second': 12.0} for s in range(1, 11)],
        )
        TrainingCheckpoint.objects.create(tenant_id=self.one.tenant_id, training_run=run, step=10, state_digest='d' * 64)
        return run

    def get(self, run, query='', auth=None):
        return self.client.get(f'/api/v1/training-runs/{run.run_id}/passport/{query}', **(auth or self.auth))

@override_settings(ALLOWED_HOSTS=['testserver'])
class PassportTests(PassportFixture):
    def test_passport_describes_the_model_and_its_evidence(self):
        response = self.get(self.child)
        self.assertEqual(response.status_code, 200, response.content)
        card = response.json()
        self.assertEqual(card['schema'], passport.SCHEMA)
        self.assertEqual((card['model']['name'], card['model']['version']), ('triage', 2))
        self.assertEqual(card['model']['intended_tasks'], ['classification'])
        self.assertEqual(card['base_model']['name'], 'triage')
        self.assertEqual(card['data']['sources'][0]['name'], 'Support tickets')
        self.assertEqual(card['data']['licenses'], ['CC-BY-4.0'])
        self.assertTrue(card['data']['licenses_declared'])
        self.assertEqual(card['evaluations'][0]['suite'], 'Ticket labels')
        self.assertEqual(card['evaluations'][0]['metrics'][0]['value'], 0.9)
        self.assertEqual(card['evaluations'][0]['baseline_metrics'][0]['value'], 0.5)
        kinds = {row['kind']: row for row in card['device_benchmarks']}
        self.assertEqual(kinds['training']['device'], 'Apple M3')
        self.assertEqual(kinds['training']['value'], 12.0)
        self.assertEqual(kinds['inference']['samples'], 2)
        self.assertEqual(kinds['inference']['value'], 50.0)  # nearest-rank p50 of 50 and 100 tokens/s
        # Lineage: triage r2 <- triage r1 <- imported SmolLM2.
        self.assertEqual([step['model'] for step in card['lineage']], ['triage r2', 'triage r1', 'SmolLM2-135M r1'])
        self.assertEqual(card['lineage'][-1]['method'], 'imported')
        self.assertEqual(card['lineage'][-1]['source_repo'], 'HuggingFaceTB/SmolLM2-135M')
        self.assertTrue(passport.verify(card)['valid'])

    def test_identifying_machine_details_and_examples_stay_out_by_default(self):
        text = self.get(self.child).content.decode()
        for secret in ('secret-host', 'gpu-uuid', 'card number is 4111'):
            self.assertNotIn(secret, text)
        card = json.loads(text)
        self.assertEqual(card['known_failures'][0]['case_id'], 'b')
        self.assertFalse(card['includes_examples'])
        with_examples = self.get(self.child, '?examples=1').json()
        self.assertIn('4111', with_examples['known_failures'][0]['input'])
        self.assertTrue(with_examples['includes_examples'])

    def test_any_edit_breaks_the_signature(self):
        card = self.get(self.child).json()
        forged = copy.deepcopy(card)
        forged['evaluations'][0]['metrics'][0]['value'] = 0.99
        response = self.client.post('/api/v1/passports/verify/', {'passport': forged}, format='json', **self.auth)
        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.json()['valid'])
        self.assertFalse(response.json()['signature_valid'])
        good = self.client.post('/api/v1/passports/verify/', card, format='json', **self.auth).json()
        self.assertTrue(good['valid'])
        self.assertTrue(good['issued_here'])
        self.assertEqual(good['model'], {'name': 'triage', 'version': 2})

    def test_a_passport_from_another_install_is_valid_but_not_issued_here(self):
        card = self.get(self.child).json()
        with override_settings(SECRET_KEY='another-installation-secret-key-for-tests'):
            result = passport.verify(card)
        self.assertTrue(result['valid'])
        self.assertFalse(result['issued_here'])
        self.assertIn('another ModelAnvil', result['reason'])

    def test_garbage_is_reported_not_raised(self):
        for body in ({}, {'schema': passport.SCHEMA}, {'schema': passport.SCHEMA, 'signature': {'algorithm': 'ed25519', 'public_key': '!!', 'value': '??'}}):
            response = self.client.post('/api/v1/passports/verify/', body, format='json', **self.auth)
            self.assertEqual(response.status_code, 200)
            self.assertFalse(response.json()['valid'])

    def test_unfinished_runs_and_runs_without_a_model_get_a_reason(self):
        self.child.status = 'running'
        self.child.save()
        response = self.get(self.child)
        self.assertEqual(response.status_code, 409)
        self.assertIn('finishes', response.json()['reason'])

    def test_markdown_card_and_download_names(self):
        response = self.get(self.child, '?as=markdown&download=1')
        self.assertEqual(response.status_code, 200)
        self.assertIn('attachment; filename="triage-r2.passport.md"', response['Content-Disposition'])
        body = response.content.decode()
        self.assertIn('# triage · version 2', body)
        self.assertIn('| Ticket labels | accuracy | all | 0.9 | 0.5 | 2 |', body)
        self.assertIn('base_model: triage', body)
        download = self.get(self.child, '?download=1')
        self.assertIn('triage-r2.passport.json', download['Content-Disposition'])

    def test_other_tenants_cannot_see_the_run(self):
        self.assertEqual(self.get(self.child, auth=self.auth_two).status_code, 404)

    def test_issuer_key_is_stable_and_matches_signatures(self):
        issuer = self.client.get('/api/v1/passports/issuer/', **self.auth).json()
        card = self.get(self.child).json()
        self.assertEqual(issuer['key_id'], card['signature']['key_id'])
        self.assertEqual(issuer['key_id'], card['issuer']['key_id'])

    def test_configured_signing_key_is_used(self):
        import base64
        seed = base64.b64encode(b'\x07' * 32).decode()
        with override_settings(MODELANVIL_PASSPORT_SIGNING_KEY=seed):
            card = passport.build(TrainingRun.objects.get(pk=self.child.pk))
            self.assertTrue(passport.verify(card)['issued_here'])
        self.assertNotEqual(card['signature']['key_id'], passport.issuer_key()['key_id'])
