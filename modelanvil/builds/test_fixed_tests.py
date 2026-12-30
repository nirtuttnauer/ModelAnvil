"""Approved blind tests as fixed versions: they never change, several builds can use one, and training never sees them."""
import uuid
from unittest.mock import patch

from django.core.exceptions import ValidationError

from modelanvil.builds import asking, fixed_tests, pipeline
from modelanvil.builds.steps import train
from modelanvil.builds.models import ModelBuild
from modelanvil.builds.test_blind_test import BlindTestCase, example
from modelanvil.builds.tests import fake_chat
from modelanvil.identity.models import Project
from modelanvil.core.tenancy import reset_context
from modelanvil.runners.models import EvaluationSuite, EvaluationSuiteVersion


class FixedTests(BlindTestCase):
    def approve(self, cases=3, **changes):
        build = self.waiting(cases)
        for case, body in changes.items():
            self.patch_case(case, body)
        response = self.client.post(f'{self.url}approve/')
        self.assertEqual(response.status_code, 200, response.content)
        reset_context()
        build.refresh_from_db()
        return build

    def ask(self, version, code=201, spec=None, **extra):
        response = self.client.post('/api/v1/model-builds/', {'spec': spec or self.spec, 'test_version': str(version), 'accept_differences': [], 'teacher_model': 'this_computer', **extra}, format='json')
        self.assertEqual(response.status_code, code, response.content)
        reset_context()
        return ModelBuild.all_objects.get(build_id=response.data['build_id']) if code == 201 else response.json()

    def test_approving_saves_the_cases_as_a_version_with_their_digest(self):
        build = self.approve(c1={'expected': 'other'})
        version = build.test_version
        self.assertEqual([(c['input_prompt'], c['expected_output'], c['author']) for c in version.cases],
                         [(c['input'], c['expected'], c['author']) for c in build.test_cases])
        self.assertEqual((version.revision_no, version.cases_count, version.digest), (1, 3, fixed_tests.digest(build.test_cases)))
        self.assertEqual(version.origin['approved_by']['name'], 'engineer')
        again = [{**case, 'expected': 'bugs'} for case in build.test_cases]
        self.assertNotEqual(fixed_tests.digest(again), version.digest)

    def test_a_version_never_changes(self):
        version = self.approve().test_version
        version.cases = version.cases[:2]
        with self.assertRaises(ValidationError):
            version.save()
        version.refresh_from_db()
        version.digest = ''
        with self.assertRaises(ValidationError):
            version.save()
        version.refresh_from_db()
        self.assertEqual(version.cases_count, 3)

    def test_the_evaluation_api_cannot_add_to_a_blind_test(self):
        version = self.approve().test_version
        response = self.client.post('/api/v1/evaluation-suite-versions/', {'suite': str(version.suite.pk), 'revision_no': 2, 'schema_id': 'x', 'scorer_type': 'exact_match',
                                    'cases': [{'case_id': 'a', 'input_prompt': 'a', 'expected_output': 'b', 'source_group_id': 'g'}]}, format='json')
        self.assertIn(response.status_code, (400, 403), response.content)
        self.assertEqual(version.suite.versions.count(), 1)

    def test_two_builds_use_the_same_version_and_an_edit_makes_the_next(self):
        first = self.approve()
        second = self.ask(first.test_version.suite_version_id)
        self.assertEqual((second.step, second.steps[0]['state']), ('approve', 'skipped'))
        self.assertIn('Uses version 1 of', second.steps[0]['note'])
        second = pipeline.advance(second.pk)
        self.assertEqual((second.status, [c['input'] for c in second.test_cases]), ('waiting', [c['input'] for c in first.test_cases]))
        self.client.post(f'/api/v1/model-builds/{second.build_id}/approve/')
        second.refresh_from_db()
        self.assertEqual(second.test_version, first.test_version)

        third = self.ask(first.test_version.suite_version_id)
        third = pipeline.advance(third.pk)
        self.url = f'/api/v1/model-builds/{third.build_id}/'
        self.patch_case('c1', {'expected': 'other'})
        self.client.post(f'{self.url}approve/')
        third.refresh_from_db()
        self.assertEqual((third.test_version.suite, third.test_version.revision_no), (first.test_version.suite, 2))
        first.test_version.refresh_from_db()
        self.assertEqual(first.test_version.cases[0]['expected_output'], 'bugs')
        self.assertEqual(EvaluationSuite.all_objects.count(), 1)

    def test_a_new_test_never_joins_another_models_suite(self):
        borrowed = self.approve().test_version
        build = self.ask(borrowed.suite_version_id, spec={**self.spec, 'name': 'model-b'})
        self.assertEqual(build.test_version, borrowed)
        own = self.waiting()
        ModelBuild.all_objects.filter(pk=own.pk).update(name='model-b')
        self.patch_case('c1', {'input': 'model-b asks something of its own'})
        self.client.post(f'{self.url}approve/')
        own.refresh_from_db()
        self.assertEqual((own.test_version.suite.name, own.test_version.revision_no), ('Blind test of model-b', 1))
        self.assertEqual(borrowed.suite.versions.count(), 1)
        self.assertIn('question 1 about topic1', fixed_tests.kept_apart(own))  # the borrowed test still stays out of its training

    def test_without_a_check_the_earlier_approval_counts(self):
        version = self.approve().test_version
        with patch.object(pipeline, 'pick_teacher', return_value=('teacher', '')), patch.object(asking, 'chat_with', return_value=fake_chat()):
            build = self.run_until(self.ask(version.suite_version_id, review='skip').build_id, step='train')
        self.assertEqual(([s['state'] for s in build.steps][:3], build.approved_at), (['skipped', 'skipped', 'done'], None))
        self.assertIn('approved before', build.steps[1]['note'])
        self.assertEqual([s for s in build.plan['steps'] if s['id'] == 'test'][0]['title'], 'Use an approved blind test')
        self.assertEqual(build.plan['writing']['test'], 0)

    def test_a_version_that_does_not_fit_the_job_is_refused(self):
        version = self.approve().test_version
        other = self.ask(version.suite_version_id, 400, spec={**self.spec, 'labels': ['billing', 'praise']})
        self.assertIn('billing, bugs, other', str(other))
        self.ask(uuid.uuid4(), 400)
        self.ask('not-an-id', 400)
        elsewhere = Project.all_objects.create(tenant_id=version.tenant_id, team_id=version.project.team_id, name='Elsewhere', slug='elsewhere')
        EvaluationSuiteVersion.all_objects.filter(pk=version.pk).update(project=elsewhere)
        self.assertIn('not in this project', str(self.ask(version.suite_version_id, 400)))
        self.assertEqual(ModelBuild.all_objects.count(), 1)

    def test_a_planted_copy_of_an_earlier_test_is_dropped_and_counted(self):
        self.approve()
        build = self.waiting()  # a new build of the same model, with a test of its own
        build.test_cases = [{**case, 'input': f'something else entirely, number {case["id"]}'} for case in build.test_cases]
        build.examples = [example(f'example {n} says thing{n} about matter{n}') for n in range(12)] + [example('question 2 about topic2'), example('about topic3: question 3')]
        self.assertEqual(train.keep_test_apart(build), 2)
        self.assertEqual(sum(e['split'] == 'train' for e in build.examples), 12)
        stranger = ModelBuild(tenant_id=build.tenant_id, project=build.project, name='Another model', spec=build.spec, test_cases=[])
        self.assertEqual(fixed_tests.kept_apart(stranger), [])

    def test_the_use_count_and_the_advice_after_five_models(self):
        build = self.approve()
        version = build.test_version
        self.assertEqual(fixed_tests.times_used(version), 0)
        for n in range(5):
            self.assertFalse(fixed_tests.view(version)['add_fresh_cases'])
            ModelBuild.all_objects.create(tenant_id=build.tenant_id, project=build.project, name=f'm{n}', spec=build.spec, plan=build.plan, steps=[], step='deploy', status='completed',
                                          test_version=version, result={'evaluation': {'outcome': 'better'}})
        listed = self.client.get('/api/v1/model-builds/test-versions/').data['results']
        self.assertEqual([(row['version'], row['used'], row['add_fresh_cases']) for row in listed], [(1, 5, True)])
        changed = self.ask(version.suite_version_id)
        ModelBuild.all_objects.filter(pk=changed.pk).update(status='waiting')
        self.url = f'/api/v1/model-builds/{changed.build_id}/'
        self.patch_case('c1', {'expected': 'other'})
        data = self.client.post(f'{self.url}approve/').data['test_version']
        self.assertEqual((data['version'], data['used'], data['add_fresh_cases']), (2, 0, False))
