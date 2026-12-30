"""Model passports: contents, signing, tampering, privacy and tenant isolation."""
import copy
import json
from datetime import timedelta

from django.test import TestCase, override_settings
from django.utils import timezone
from rest_framework.test import APIClient

from modelanvil.artifacts.models import Dataset, DatasetRevision
from modelanvil.builds import verdicts
from modelanvil.builds.models import ModelBuild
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

    def test_a_passport_from_before_a_key_change_still_verifies(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        from modelanvil.core import change_key
        folder = tempfile.TemporaryDirectory(); self.addCleanup(folder.cleanup); home = Path(folder.name)
        with override_settings(MODELANVIL_HOME=home, MODELANVIL_KEYS_FILE=home / 'installation-keys', MODELANVIL_SECRETS_KEY='', MODELANVIL_PASSPORT_SIGNING_KEY=''), \
                patch.object(change_key.time, 'sleep'):
            card = self.get(self.child).json()

            def check():
                return self.client.post('/api/v1/passports/verify/', card, format='json', **self.auth).json()
            change_key.change()
            with override_settings(SECRET_KEY=(home / 'secret-key').read_text()):
                found = check()
                self.assertTrue(found['valid'] and found['issued_here'], found)
                self.assertEqual(self.get(self.child).json()['signature']['key_id'], card['signature']['key_id'])
                change_key.change(identity=True)
            with override_settings(SECRET_KEY=(home / 'secret-key').read_text()):
                found = check()
                self.assertTrue(found['valid']); self.assertFalse(found['issued_here']); self.assertIn('identity_replaced_at', found)
                self.assertNotEqual(self.get(self.child).json()['signature']['key_id'], card['signature']['key_id'])
                card['model']['version'] = 9
                self.assertNotIn('identity_replaced_at', check())  # changed files get no such note

    def test_configured_signing_key_is_used(self):
        import base64
        seed = base64.b64encode(b'\x07' * 32).decode()
        with override_settings(MODELANVIL_PASSPORT_SIGNING_KEY=seed):
            card = passport.build(TrainingRun.objects.get(pk=self.child.pk))
            self.assertTrue(passport.verify(card)['issued_here'])
        self.assertNotEqual(card['signature']['key_id'], passport.issuer_key()['key_id'])


@override_settings(ALLOWED_HOSTS=['testserver'])
class BuildTestSectionTests(PassportFixture):
    """The blind test of the build that made the model, carried in the model's passport."""

    def build(self, wins=10, both=20, tenant=None, **changes):
        cases = [{'input': f'SECRET message {i}', 'expected': 'billing', 'target': 'billing', 'author': 'teacher', 'base_answer': 'SECRET base',
                  'trained_answer': 'SECRET trained', 'base_passed': i < both, 'trained_passed': True} for i in range(both + wins)]
        return ModelBuild.all_objects.create(**{
            'tenant_id': (tenant or self.one).tenant_id, 'project': self.project, 'name': 'tickets', 'status': 'completed', 'step': 'deploy',
            'spec': {'metric': 'label', 'task': 'classification'}, 'training_run': str(self.child.run_id), 'finished_at': timezone.now(),
            'result': {'evaluation': {**verdicts.verdict(cases), 'base_instructions': 'Sort into billing or bugs.'}, 'cases': cases}, **changes})

    def test_a_finished_build_puts_its_score_in_both_cards(self):
        build = self.build()
        card = self.get(self.child).json()
        tested, score = card['build_test'], verdicts.evaluation_of(build)
        self.assertEqual((tested['outcome'], tested['cases'], tested['wins'], tested['losses'], tested['p_value']),
                         ('better', 30, 10, 0, score['p_value']))
        self.assertEqual(tested['model'], {'passed': 30, 'score': 1.0, 'range': score['trained_range'], 'instructions': None})
        self.assertEqual(tested['base'], {'passed': 20, 'score': 0.667, 'range': score['base_range'], 'instructions': 'Sort into billing or bugs.'})
        self.assertEqual((tested['metric'], tested['test_author'], tested['build_id']), ('label', 'teacher', str(build.build_id)))
        self.assertRegex(tested['cases_digest'], r'^sha256:[0-9a-f]{64}$')
        self.assertTrue(passport.verify(card)['valid'])
        body = self.get(self.child, '?as=markdown').content.decode()
        self.assertIn('**Better than the base model**, on 30 cases', body)
        self.assertIn('| This model | 30 of 30 | 100% | 89% to 100% |', body)
        self.assertIn('| Base model | 20 of 30 | 67% |', body)
        self.assertIn('measures agreement with that teacher', body)

    def test_case_text_needs_asking_and_never_goes_public(self):
        build = self.build()
        cases = build.result['cases']
        cases[0]['trained_passed'] = False
        ModelBuild.all_objects.filter(pk=build.pk).update(result={**build.result, 'cases': cases})
        self.assertNotIn('SECRET', self.get(self.child).content.decode())
        asked = self.get(self.child, '?examples=1').json()
        self.assertEqual(asked['build_test']['failures'], [{'input': 'SECRET message 0', 'expected': 'billing', 'got': 'SECRET trained'}])
        public = passport.public_copy(asked)
        self.assertNotIn('SECRET', json.dumps(public))
        self.assertNotIn('Sort into billing', json.dumps(public))
        self.assertEqual((public['build_test']['outcome'], public['build_test']['cases']), ('better', 30))
        self.assertTrue(passport.verify(public)['valid'])

    def test_too_few_cases_is_shown_not_left_out(self):
        self.build(wins=5, both=4)
        self.assertEqual(self.get(self.child).json()['build_test']['outcome'], 'too_few_cases')
        body = self.get(self.child, '?as=markdown').content.decode()
        self.assertIn('**Too few cases to tell**, on 9 cases', body)
        self.assertIn('At least 30 cases are needed', body)

    def test_a_plain_run_and_another_workspace_have_no_build_test(self):
        self.assertIsNone(self.get(self.child).json()['build_test'])
        team = Team.objects.create(tenant_id=self.two.tenant_id, name='Other', slug='other')
        other = Project.objects.create(tenant_id=self.two.tenant_id, team=team, name='Other', slug='other')
        self.build(tenant=self.two, project=other)
        self.assertIsNone(self.get(self.child).json()['build_test'])
        self.assertNotIn('Blind test', self.get(self.child, '?as=markdown').content.decode())

    def test_a_passport_from_before_the_section_still_verifies(self):
        card = self.get(self.child).json()
        old = {key: value for key, value in card.items() if key not in ('build_test', 'digest', 'signature')}
        old = passport.sign({**old, 'schema': 'modelanvil.passport/v1'})
        self.assertTrue(passport.verify(old)['valid'])
        self.assertIn('# triage', passport.markdown(old))
        self.assertFalse(passport.verify(passport.sign({**old, 'schema': 'modelanvil.passport/v9'}))['valid'])

    def test_the_hub_card_shows_the_outcome_and_case_count(self):
        from modelanvil.runners.hub_publish import model_card
        self.build()
        card = model_card(self.child, {}, 'nir/tickets', ['model.safetensors'])
        self.assertIn('**Better than the base model**, on 30 cases', card)
        self.assertNotIn('SECRET', card)
        shared = passport.build(self.child, for_public=True)
        self.assertNotIn('Sort into billing', json.dumps(shared))
        self.assertEqual(shared['build_test']['outcome'], 'better')
        self.assertTrue(passport.verify(shared)['valid'])


TERMS = {'reviewed': True, 'license': 'MIT License', 'license_link': 'https://example.test/license', 'open': 'yes', 'learns_from_prompts': 'no',
         'limits_training': 'yes', 'link': 'https://example.test/terms', 'checked_on': '2026-12-27'}


@override_settings(ALLOWED_HOSTS=['testserver'])
class WrittenByTests(PassportFixture):
    """Who wrote the training rows, as the passport, the model card and the model page say it."""

    def record(self, *teachers, **rows):
        found = {'version': 1, 'rows': {'teacher': 0, 'person': 0, 'uploaded': 0, 'corrected': 0, 'not_recorded': 0, **rows}, 'teachers': list(teachers)}
        DatasetRevision.all_objects.filter(pk=self.revision.pk).update(metadata={'row_sources': found})
        return found

    def shown(self):
        card = self.get(self.child).json()
        self.assertTrue(passport.verify(card)['valid'])
        page = self.client.get(f'/api/v1/model-versions/{self.output.model_version_id}/lineage/', **self.auth).json()['written_by']
        self.assertEqual(page, {'recorded': card['data']['row_sources']})  # the model page and the passport give the same answer
        body = self.get(self.child, '?as=markdown').content.decode()
        self.assertTrue(body.count('### Who wrote the examples') == 1)
        return card['data']['row_sources'], body

    def test_a_reviewed_teacher_is_named_with_its_terms_and_counts(self):
        saved = self.record({'id': 'far/x', 'where': 'outside', 'name': 'Far Model', 'provider': 'OpenCode', 'model': 'opencode/x', 'terms': TERMS, 'rows': 36, 'corrected': 4},
                            teacher=36, corrected=4)
        found, body = self.shown()
        self.assertEqual(found, saved)
        self.assertEqual(sum(found['rows'].values()), self.get(self.child).json()['data']['rows'])
        for words in ('- 36 rows written by a teacher model', '- 4 rows corrected by a person',
                      'Teacher: **Far Model** (`opencode/x`), asked at OpenCode. A person corrected 4 of the rows it wrote. License: MIT License.',
                      'its terms limit training other models on its answers', '[terms](https://example.test/terms)', 'read 2026-12-27'):
            self.assertIn(words, body)
        self.assertNotIn('unknown', body.split('### Who wrote the examples')[1].split('## ')[0])

    def test_unknown_terms_read_as_unknown(self):
        from modelanvil.runners import model_terms
        self.record({'id': 'far/x', 'where': 'outside', 'name': 'Far Model', 'provider': 'api.example', 'model': 'x', 'terms': model_terms.unknown(), 'rows': 40}, teacher=40)
        found, body = self.shown()
        self.assertEqual({found['teachers'][0]['terms'][key] for key in ('open', 'learns_from_prompts', 'limits_training')}, {'unknown'})
        for words in ('License: unknown', 'Not known whether it learns', 'Its terms are unknown: nobody has checked them, so there may be restrictions'):
            self.assertIn(words, body)

    def test_all_rows_from_a_person_say_so_and_name_no_teacher(self):
        self.record(person=40)
        found, body = self.shown()
        self.assertEqual((found['rows']['person'], found['teachers']), (40, []))
        self.assertIn('- 40 rows written by a person', body)
        self.assertNotIn('Teacher:', body)

    def test_data_from_before_this_was_kept_is_not_recorded(self):
        found, body = self.shown()
        self.assertIsNone(found)
        self.assertIn('Not recorded. That does not mean there are no terms to follow.', body)

    def test_a_passport_issued_before_the_field_still_verifies(self):
        card = self.get(self.child).json()
        old = passport.sign({**{k: v for k, v in card.items() if k not in ('digest', 'signature')},
                             'data': {k: v for k, v in card['data'].items() if k != 'row_sources'}})
        self.assertTrue(passport.verify(old)['valid'])
        self.assertIn('Not recorded.', passport.markdown(old))

    def test_a_model_that_was_not_trained_here_makes_no_claim(self):
        page = self.client.get(f'/api/v1/model-versions/{self.base.model_version_id}/lineage/', **self.auth).json()
        self.assertIsNone(page['written_by'])

    def test_the_hub_card_names_the_teacher(self):
        from modelanvil.runners.hub_publish import model_card
        self.record({'id': 'far/x', 'where': 'outside', 'name': 'Far Model', 'provider': 'OpenCode', 'model': 'opencode/x', 'terms': TERMS, 'rows': 40}, teacher=40)
        self.child = TrainingRun.objects.get(pk=self.child.pk)
        self.assertIn('Teacher: **Far Model**', model_card(self.child, {}, 'nir/tickets', ['model.safetensors']))

    def test_copies_for_others_leave_out_a_private_providers_address(self):
        from modelanvil.runners.hub_publish import model_card
        host = 'llm.internal.example'
        self.record({'id': f'{host}/x', 'where': 'outside', 'name': 'Far Model', 'provider': host, 'model': 'x', 'terms': TERMS, 'rows': 30, 'corrected': 0},
                    {'id': 'near/y', 'where': 'this_computer', 'name': 'Near Model', 'provider': '', 'model': 'y', 'terms': {**TERMS, 'declared': True}, 'rows': 10, 'corrected': 0}, teacher=40)
        inside = self.get(self.child).json()
        self.assertIn(host, json.dumps(inside))
        self.child = TrainingRun.objects.get(pk=self.child.pk)
        uploaded, public = passport.build(self.child, for_public=True), passport.public_copy(inside)
        card = model_card(self.child, {}, 'nir/tickets', ['model.safetensors'])
        for shared in (uploaded, public):
            self.assertTrue(passport.verify(shared)['valid'])
            far, near = shared['data']['row_sources']['teachers']
            self.assertEqual((far['name'], far['provider'], far['terms'], near['id']), ('Far Model', '', TERMS, 'near/y'))
        for text in (json.dumps(uploaded), json.dumps(public), passport.markdown(public), card):
            self.assertNotIn(host, text)
        self.assertIn('Teacher: **Far Model** (`x`), at a provider whose address is not shown.', card)
        self.assertIn('License: MIT License (as recorded when the model was added).', card)
