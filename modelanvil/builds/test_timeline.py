"""The timeline of a built model: each version and each change of the live one, once, in counts and never in text."""
import json
from datetime import timedelta
from unittest import mock

from django.utils import timezone

from modelanvil.artifacts.models import Dataset, DatasetRevision
from modelanvil.builds import pipeline
from modelanvil.builds.models import ModelBuild
from modelanvil.builds.test_homes import SPEC, HomesCase
from modelanvil.identity.models import ApiKey, User
from modelanvil.runners.models import EvaluationSuite, EvaluationSuiteVersion, Model, ModelDeployment, ModelMemoryEntry, ModelVersion


class TimelineTests(HomesCase):
    def setUp(self):
        super().setUp()
        self.suite = EvaluationSuite.all_objects.create(tenant_id=self.tenant.pk, project=self.project, name='sorter blind test')
        self.dataset = Dataset.all_objects.create(tenant_id=self.tenant.pk, project=self.project, name='sorter examples')
        self.clock = timezone.now() - timedelta(days=9)

    def frozen(self, number, digest):
        return EvaluationSuiteVersion.all_objects.create(tenant_id=self.tenant.pk, project=self.project, suite=self.suite, revision_no=number,
                                                   digest=digest * 64, cases_count=40, cases=[{'case_id': 'c1'}])

    def made(self, right, *, model=None, test=None, examples=100, **extra):
        """A finished version that got this many of 40 cases right; the base model got 10."""
        cases = [{'id': f'c{n}', 'input': f'private question {n}', 'expected': 'other', 'trained_passed': n < right, 'base_passed': n < 10} for n in range(40)]
        version, run = self.trained(f'technical-{ModelBuild.all_objects.count()}')
        revision = DatasetRevision.all_objects.create(tenant_id=self.tenant.pk, project=self.project, dataset=self.dataset, row_count=examples,
                                                      revision_no=DatasetRevision.all_objects.filter(dataset=self.dataset).count() + 1, manifest_digest='0' * 64)
        self.clock += timedelta(hours=1)
        result = {'evaluation': pipeline.verdict(cases), 'cases': cases, **extra.pop('result', {})}
        build = ModelBuild.all_objects.create(**{
            'tenant_id': self.tenant.pk, 'project': self.project, 'name': 'sorter', 'spec': SPEC, 'steps': [], 'step': 'deploy', 'status': 'completed',
            'result': result, 'output_version': version, 'training_run': str(run.run_id), 'dataset_revision': revision.pk, 'test_version': test,
            'finished_at': self.clock, **({'model': model} if model else {}), **extra})
        return build

    def live(self, build, actor='Dana', **extra):
        from modelanvil.runners import deployments
        return deployments.deploy(tenant=self.tenant.pk, project=self.project, name='sorter', version=build.output_version, actor=actor, **extra)[0]

    def timeline(self, model):
        return self.open(model)['timeline']

    def kinds(self, model, kind):
        return [entry for entry in self.timeline(model) if entry['kind'] == kind]

    def test_a_deploy_and_a_rollback_appear_once_each_with_who_from_and_why(self):
        test = self.frozen(1, 'a')
        first = self.made(30, test=test)
        self.live(first)
        second = self.made(35, model=first.model, test=test)
        self.live(second, 'Noa')
        self.live(second, 'Noa', temperature=0.2)  # only a setting
        self.assertEqual(self.client.post('/api/v1/deployments/sorter/rollback/', format='json').status_code, 200)

        entries = self.timeline(first.model)
        self.assertEqual([entry['kind'] for entry in entries], ['live', 'live', 'live', 'made', 'made', 'created'])
        back, noa, dana = entries[:3]
        self.assertEqual([(e['how'], e['version'], (e['from'] or {}).get('version'), e['why']['code']) for e in (back, noa, dana)],
                         [('rollback', 1, 2, 'rollback'), ('deploy', 2, 1, 'chosen'), ('deploy', 1, None, 'chosen')])
        self.assertEqual((noa['who']['name'], dana['who']['name']), ('Noa', 'Dana'))
        self.assertTrue(back['who'])
        self.assertTrue(all(entry['at'] for entry in entries))

    def test_scores_are_compared_only_on_the_same_frozen_test(self):
        one, two = self.frozen(1, 'a'), self.frozen(2, 'b')
        first = self.made(30, test=one, examples=100)
        self.made(34, model=first.model, test=one, examples=130, result={'fixes': [{'id': 'f1'}, {'id': 'f2'}]})
        self.made(20, model=first.model, test=two, examples=130)
        self.made(38, model=first.model, test=None)
        unknown, other, same, start = self.kinds(first.model, 'made')
        self.assertEqual((start['score'], start['compared'], start['test_changed']), ({'passed': 30, 'cases': 40}, None, None))
        self.assertEqual((same['compared'], same['test_changed'], same['examples'], same['examples_added'], same['corrections']),
                         ({'version': 1, 'passed': 30}, None, 130, 30, 2))
        self.assertEqual((other['compared'], other['test_changed'], other['test']['version'], other['examples_added']), (None, 'yes', 2, 0))
        self.assertEqual((unknown['compared'], unknown['test_changed'], unknown['test']), (None, 'unknown', None))

    def test_a_model_without_history_starts_with_a_clear_first_entry(self):
        user = User.objects.create(email='rina@example.test', name='Rina')
        build = self.build(status='waiting', created_by=str(user.pk))
        entries = self.timeline(build.model)
        self.assertEqual([(entry['kind'], entry['who']['name']) for entry in entries], [('created', 'Rina')])
        self.assertNotIn('rina@example.test', json.dumps(entries))

    def test_the_reason_on_record_is_the_one_shown(self):
        test = self.frozen(1, 'a')
        first = self.made(35, test=test, result={'deployment': 'sorter'})
        self.live(first)
        second = self.made(12, model=first.model, test=test, result={'deployment': 'sorter', 'used_anyway': 'no_clear_difference'})
        self.live(second)
        third = self.made(39, model=first.model, test=test, result={
            'deployment': 'sorter', 'used': {'by': {'name': 'Dana', 'agent': ''}, 'at': timezone.now().isoformat(), 'outcome': 'better', 'instead_of': 2}})
        self.live(third)
        self.live(first)  # again, by hand: what the first time was for says nothing about this one
        self.assertEqual([entry['why'] for entry in self.kinds(first.model, 'live')],
                         [{'code': 'chosen'}, {'code': 'compared', 'outcome': 'better', 'against': 2},
                          {'code': 'unproven', 'outcome': 'no_clear_difference'}, {'code': 'passed'}])

    def test_who_is_a_person_a_key_or_the_agent_they_used_and_never_an_address(self):
        user = User.objects.create(email='omer@example.test', name='omer@example.test')
        key = ApiKey.objects.create(tenant=self.tenant, name='nightly job', role='owner', secret_hash='1' * 64)
        own = ApiKey.objects.create(tenant=self.tenant, name='sign-in', role='owner', secret_hash='2' * 64, created_by=user)
        first = self.made(30)
        builds = [first] + [self.made(30, model=first.model) for _ in range(4)]
        for build, actor in zip(builds, (str(key.pk), str(own.pk), 'canary', 'someone@example.test', '01a2becb-4e5c-758c-b8cf-18be97090661'), strict=True):
            self.live(build, actor)
        gone, address, trial, person, by_key = [entry['who'] for entry in self.kinds(first.model, 'live')]
        self.assertEqual((by_key, person), ({'kind': 'key', 'name': 'nightly job', 'agent': ''}, {'kind': 'person', 'name': '', 'agent': ''}))
        self.assertEqual((trial['kind'], address, gone), ('automatic', None, None))
        self.assertNotIn('@example.test', json.dumps(self.timeline(first.model)))

    def test_a_deployment_from_before_the_memory_starts_with_what_it_served(self):
        first = self.made(30, test=self.frozen(1, 'a'))
        deployment = self.live(first)
        when = timezone.now() - timedelta(days=90)
        ModelMemoryEntry.all_objects.all().delete()
        ModelDeployment.all_objects.filter(pk=deployment.pk).update(history=[{**deployment.history[0], 'at': when.isoformat()}])
        [start] = self.kinds(first.model, 'live')
        self.assertEqual((start['how'], start['why'], start['version'], start['from'], start['at'], start['who']['name']),
                         ('start', {'code': 'start'}, 1, None, when.isoformat(), 'Dana'))
        self.assertNotIn('learned', start)
        self.assertEqual(ModelMemoryEntry.all_objects.count(), 0)  # reading writes nothing

    def test_removed_text_leaves_counts_and_a_missing_score_is_not_a_gain(self):
        first = self.made(30)
        self.live(first)
        improved = ModelVersion.all_objects.create(tenant_id=self.tenant.pk, project=self.project, architecture_ref='llama', tokenizer=first.output_version.tokenizer,
                                                   model=Model.all_objects.create(tenant_id=self.tenant.pk, project=self.project, name='sorter-improved'))
        from modelanvil.runners import deployments
        deployments.deploy(tenant=self.tenant.pk, project=self.project, name='sorter', version=improved, actor='canary', action='canary')
        learned = {'source': 'self_improvement', 'fix_count': 3, 'example_count': 90, 'reasons': {'wrong': 3}}
        text = [{'reason': 'wrong', 'question': 'my-private-question', 'bad': 'my-private-answer', 'fixed': 'c'}]
        entry = ModelMemoryEntry.all_objects.filter(version_uuid=improved.model_version_id)
        for stored, scores, shown in (
                ({'fixes': text}, {'candidate_accuracy': 0.9, 'baseline_accuracy': 0.6, 'sample_count': 40}, {'after': 0.9, 'base': 0.6, 'cases': 40}),
                ({'fixes': [], 'text_expired': True}, {'candidate_accuracy': 0.9}, None), ({'fixes': [], 'text_expired': True}, {}, None)):
            entry.update(learned={**learned, **stored}, scores=scores)
            latest = self.kinds(first.model, 'live')[0]
            self.assertEqual((latest['version'], latest['name'], latest['from'], latest['why']), (None, 'sorter-improved', {'version': 1, 'name': None, 'deleted': False}, {'code': 'improved'}))
            self.assertEqual(latest['learned'], {'examples': 90, 'corrections': 3, 'scores': shown})
            self.assertNotIn('private', json.dumps(self.timeline(first.model)))

    def test_a_deleted_version_is_said_to_be_deleted_and_not_named(self):
        first = self.made(30)
        self.live(first)
        second = self.made(35, model=first.model)
        self.live(second)
        self.live(first)
        gone = second.output_version
        ModelBuild.all_objects.filter(pk=second.pk).delete()
        ModelMemoryEntry.all_objects.filter(model_version=gone).update(model_version=None)
        ModelVersion.all_objects.filter(pk=gone.pk).delete()
        deleted = {'version': None, 'name': None, 'deleted': True}
        back, middle, start = self.kinds(first.model, 'live')
        self.assertEqual((back['from'], {key: middle[key] for key in deleted}, start['version']), (deleted, deleted, 1))
        self.assertNotIn('technical-', json.dumps(self.timeline(first.model)))

    def test_more_versions_do_not_mean_more_queries(self):
        from django.db import connection
        from django.test.utils import CaptureQueriesContext
        first = self.made(30)
        self.live(first)
        counts = []
        for _ in range(2):
            with CaptureQueriesContext(connection) as seen:
                self.open(first.model)
            counts.append(len(seen))
            for _ in range(3):
                self.live(self.made(30, model=first.model))
        self.assertLessEqual(counts[1], counts[0] + 1)  # the way back is looked up once there is one
        with mock.patch('modelanvil.api.views.built_models.timeline.of', side_effect=AssertionError):
            self.assertEqual(self.client.get('/api/v1/built-models/').status_code, 200)  # the list does not read it
