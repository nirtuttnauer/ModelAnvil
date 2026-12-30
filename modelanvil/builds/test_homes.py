"""One home for each model: numbering, old builds, names, joining, deployments, roles and project separation."""
import threading
import uuid

from django.apps import apps
from django.db import connection, connections
from django.db.migrations.executor import MigrationExecutor
from django.test import TransactionTestCase, override_settings, tag
from django.test.utils import CaptureQueriesContext
from django.utils import timezone
from rest_framework.test import APIClient

from modelanvil.artifacts.models import Dataset, DatasetRevision
from modelanvil.builds import homes, pipeline, progress, verdicts
from modelanvil.builds.steps import deploy
from modelanvil.builds.models import BuiltModel, ModelBuild
from modelanvil.builds.test_blind_test import BlindTestCase
from modelanvil.core.models import AuditEvent
from modelanvil.core.tenancy import reset_context
from modelanvil.identity.models import ApiKey, Project, Role, Team, Tenant, generate_api_key
from modelanvil.runners import deployments
from modelanvil.runners.models import Model, ModelDeployment, ModelVersion, TokenizerVersion, TrainingRun

URL = '/api/v1/built-models/'
SPEC = {'task': 'classification', 'metric': 'label', 'labels': ['billing', 'bugs', 'other'], 'description': 'Sort support tickets'}


class HomesCase(BlindTestCase):
    def build(self, name='sorter', *, project=None, status='completed', passed=(1, 0), **extra):
        """A finished build; ``passed`` is how the trained and the base model did on its one case."""
        project = project or self.project
        cases = [{'id': 'c1', 'input': 'Hi', 'expected': 'other', 'trained_passed': bool(passed[0]), 'base_passed': bool(passed[1])}]
        result = {'evaluation': verdicts.verdict(cases), 'cases': cases} if status == 'completed' else {}
        return ModelBuild.all_objects.create(**{'tenant_id': project.tenant_id, 'project': project, 'name': name, 'spec': SPEC, 'steps': [], 'step': 'deploy',
                                                'status': status, 'result': result, **extra})

    def trained(self, label, project=None):
        """A registered model with the training run that made it."""
        project = project or self.project
        ids = {'tenant_id': project.tenant_id, 'project': project}
        tokenizer, _ = TokenizerVersion.all_objects.get_or_create(tenant_id=project.tenant_id, name='tok', defaults={'project': project})
        version = ModelVersion.all_objects.create(**ids, model=Model.all_objects.create(**ids, name=label), architecture_ref='llama', tokenizer=tokenizer)
        run = TrainingRun.all_objects.create(**ids, recipe_type='full_sft', status='completed', tokenizer_version=tokenizer, output_model_version=version)
        return version, run

    def deploy(self, version, name, **extra):
        return deployments.deploy(tenant=self.tenant.pk, project=self.project, name=name, version=version, actor='Nir', **extra)[0]

    def open(self, model, client=None):
        response = (client or self.client).get(f'{URL}{model.model_id}/')
        self.assertEqual(response.status_code, 200, response.content)
        reset_context()
        return response.json()

    def client_as(self, role):
        secret, hashed = generate_api_key()
        ApiKey.objects.create(tenant=self.tenant, name=role, role=role, secret_hash=hashed)
        client = type(self.client)()
        client.credentials(HTTP_AUTHORIZATION=f'Bearer {secret}', HTTP_X_PROJECT_ID=str(self.project.pk))
        return client


class NumberingTests(HomesCase):
    def test_every_build_belongs_to_one_model_with_a_number(self):
        first = self.build()
        # Both were prepared before either was saved, as two requests at the same moment do.
        waiting = [ModelBuild(tenant_id=self.tenant.pk, project=self.project, name='sorter', spec=SPEC, steps=[],
                              model=BuiltModel.all_objects.get(pk=first.model_id)) for _ in range(2)]
        for build in waiting:
            build.save()
        self.assertEqual([first.version, *(build.version for build in waiting)], [1, 2, 3])
        self.assertEqual({build.model_id for build in waiting}, {first.model_id})

    def test_a_failed_build_keeps_its_number_and_a_deleted_number_is_not_used_again(self):
        first = self.build(status='failed')
        second = self.build(model=first.model)
        second.delete()
        self.assertEqual(self.build(model=first.model).version, 3)
        first.status = 'running'
        first.save()
        self.assertEqual(first.version, 1)

    def test_a_shared_name_does_not_join_two_builds(self):
        first, second = self.build(), self.build()
        self.assertNotEqual(first.model_id, second.model_id)
        self.assertEqual((first.model.app_name, second.model.app_name), ('sorter', 'sorter-2'))
        self.assertEqual([item['model_id'] for item in self.open(first.model)['same_name']], [str(second.model.model_id)])

    def test_a_long_name_still_gets_a_valid_name_for_apps(self):
        names = [self.build(name='a' * 48).model.app_name for _ in range(2)]
        self.assertEqual(names, ['a' * 48, 'a' * 46 + '-2'])
        for name in names:
            deployments.validate_name(name)

    def test_a_version_has_the_same_job_and_project_as_its_model(self):
        model = self.build().model
        with self.assertRaisesRegex(homes.HomeError, 'another kind of job'):
            self.build(model=model, spec={**SPEC, 'task': 'chat'})
        with self.assertRaisesRegex(homes.HomeError, 'another project'):
            self.build(model=model, project=self.other_project())
        self.assertEqual(ModelBuild.all_objects.count(), 1)

    def other_project(self):
        return Project.all_objects.create(tenant_id=self.tenant.pk, team=self.project.team, name='Other', slug='other')

    def test_starting_a_build_makes_a_model_or_the_next_version_of_one(self):
        first = self.start(review='skip')
        self.assertEqual((first['model']['name'], first['model']['version']), (first['name'], 1))
        reset_context()
        BuiltModel.all_objects.update(name='Ticket sorter')
        second = self.start(review='skip', model=first['model']['id'], spec={**self.spec, 'name': 'something-else'})
        self.assertEqual(second['model'], {'id': first['model']['id'], 'name': 'Ticket sorter', 'version': 2})
        self.assertEqual(second['name'], first['name'])  # its tests are recognised by this name
        reset_context()
        apart = self.start(review='skip')
        self.assertEqual(apart['model']['version'], 1)
        self.assertNotEqual(apart['model']['id'], first['model']['id'])

    def test_starting_a_version_of_an_unknown_model_or_another_job_is_refused(self):
        chat = self.build(spec={**SPEC, 'task': 'chat'}).model
        elsewhere = self.build(project=self.other_project()).model
        for wanted, said in ((uuid.uuid4(), 'not in this project'), ('nonsense', 'not in this project'), (elsewhere.model_id, 'not in this project'),
                             (chat.model_id, 'another kind of job')):
            response = self.client.post('/api/v1/model-builds/', {'spec': self.spec, 'teacher_model': 'this_computer', 'model': str(wanted)}, format='json')
            reset_context()
            self.assertEqual(response.status_code, 400)
            self.assertIn(said, response.content.decode())
        self.assertEqual(ModelBuild.all_objects.count(), 2)


@tag('pg')
class TogetherTests(TransactionTestCase):
    def test_two_builds_started_together_get_different_numbers(self):
        tenant = Tenant.objects.create(name='T', slug='t')
        team = Team.all_objects.create(tenant_id=tenant.pk, name='T', slug='t')
        project = Project.all_objects.create(tenant_id=tenant.pk, team=team, name='P', slug='p')
        make = lambda **extra: ModelBuild.all_objects.create(tenant_id=tenant.pk, project=project, name='sorter', spec=SPEC, steps=[], **extra)  # noqa: E731
        model, gate, failed = make().model, threading.Barrier(8), []

        def start(extra):
            try:
                gate.wait(10)
                make(**extra)
            except Exception as exc:  # noqa: BLE001 - reported by the assertion below
                failed.append(exc)
            finally:
                connections.close_all()
        threads = [threading.Thread(target=start, args=({'model': BuiltModel.all_objects.get(pk=model.pk)} if n % 2 else {},)) for n in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(failed, [])
        self.assertEqual(sorted(model.versions.values_list('version', flat=True)), [1, 2, 3, 4, 5])
        self.assertEqual(sorted(BuiltModel.all_objects.values_list('app_name', flat=True)), ['sorter', *(f'sorter-{n}' for n in range(2, 6))])


class OldBuildsTests(TransactionTestCase):
    """Migration 0013 on a database from before models had a home."""
    before, after = [('builds', '0012_built_model')], [('builds', '0014_every_build_has_a_home')]

    def setUp(self):
        self.addCleanup(self.move, None)
        self.old = self.move(self.before)
        self.tenant = self.make('identity', 'Tenant', name='T', slug='t')
        team = self.make('identity', 'Team', tenant_id=self.tenant.pk, name='T', slug='t')
        self.project = self.make('identity', 'Project', tenant_id=self.tenant.pk, team=team, name='P', slug='p')
        self.tokenizer = self.make('runners', 'TokenizerVersion', tenant_id=self.tenant.pk, name='tok')

    def move(self, targets):
        """Migrate, and return the models as they are there. ``None`` is the newest state."""
        executor = MigrationExecutor(connection)
        targets = targets or executor.loader.graph.leaf_nodes()
        executor.migrate(targets)
        return MigrationExecutor(connection).loader.project_state(targets).apps

    def make(self, app, name_of_model, /, **values):
        return self.old.get_model(app, name_of_model)._base_manager.create(**values)

    def version(self, label):
        ids = {'tenant_id': self.tenant.pk, 'project': self.project}
        return self.make('runners', 'ModelVersion', **ids, model=self.make('runners', 'Model', **ids, name=label), architecture_ref='llama', tokenizer=self.tokenizer)

    def build(self, name='sorter', trained=None, **extra):
        cases = [{'id': 'c1', 'input': 'Hi', 'expected': 'other', 'trained_passed': True, 'base_passed': False}]
        result = {'evaluation': verdicts.verdict(cases), 'cases': cases, **extra.pop('result', {})}
        if trained:
            result['trained_model'] = str(trained.model_version_id)
        return self.make('builds', 'ModelBuild', **{'tenant_id': self.tenant.pk, 'project': self.project, 'name': name, 'spec': SPEC, 'steps': [],
                                                    'step': 'deploy', 'status': 'completed', 'result': result, **extra})

    def deployment(self, name, version):
        return self.make('runners', 'ModelDeployment', tenant_id=self.tenant.pk, project=self.project, name=name, model_version=version,
                         history=[{'model_version_id': str(version.model_version_id), 'action': 'deploy', 'at': timezone.now().isoformat()}])

    def test_every_old_build_gets_a_home_and_keeps_its_score_and_deployment(self):
        first, second, by_run, other = (self.version(label) for label in ('one', 'two', 'three', 'imported'))
        run = self.make('runners', 'TrainingRun', tenant_id=self.tenant.pk, project=self.project, recipe_type='full_sft', status='completed',
                        tokenizer_version=self.tokenizer, output_model_version=by_run)
        builds = {
            'replaced': self.build(trained=first, result={'deployment': 'sorter'}),
            'live': self.build(trained=second, result={'deployment': 'sorter'}),
            'by_run': self.build('router', training_run=str(run.run_id)),
            'missing': self.build('router', training_run=str(uuid.uuid4()), result={'trained_model': str(uuid.uuid4())}),
            'failed': self.build('broken', status='failed', result={'evaluation': None}),
            'moved': self.build('mover', result={'deployment': 'mover'}),
        }
        self.deployment('sorter', second)
        self.deployment('hand-made', by_run)
        self.deployment('mover', other)  # pointed at an imported model by hand
        self.move(self.after)
        self.move(None)  # the checks below read the records as they are today
        homes.give_homes(apps)  # a second run
        self.assertEqual(BuiltModel.all_objects.count(), len(builds))
        found = {key: ModelBuild.all_objects.select_related('model__deployment').get(pk=build.pk) for key, build in builds.items()}
        self.assertEqual({key: (build.version, build.model.last_version, build.model.task) for key, build in found.items()},
                         dict.fromkeys(builds, (1, 1, 'classification')))
        self.assertEqual({key: (build.model.app_name, build.model.deployment.name if build.model.deployment else None) for key, build in found.items()}, {
            'replaced': ('sorter-2', None), 'live': ('sorter', 'sorter'), 'by_run': ('hand-made', 'hand-made'), 'missing': ('router', None),
            'failed': ('broken', None), 'moved': ('mover', 'mover')})
        self.assertEqual({key: build.output_version_id for key, build in found.items()},
                         {'replaced': first.pk, 'live': second.pk, 'by_run': by_run.pk, 'missing': None, 'failed': None, 'moved': None})
        for key, build in builds.items():
            self.assertEqual(found[key].result, build.result)
        self.open_everything(found)

    def open_everything(self, found):
        """Every old build and its model open, also when its training data is gone."""
        secret, hashed = generate_api_key()
        ApiKey.objects.create(tenant_id=self.tenant.pk, name='viewer', role=Role.VIEWER, secret_hash=hashed)
        client = APIClient()
        client.credentials(HTTP_AUTHORIZATION=f'Bearer {secret}', HTTP_X_PROJECT_ID=str(self.project.pk))
        with override_settings(ALLOWED_HOSTS=['testserver']):
            shown = {key: client.get(f'{URL}{build.model.model_id}/').json() for key, build in found.items()}
            for build in found.values():
                self.assertEqual(client.get(f'/api/v1/model-builds/{build.build_id}/').status_code, 200)
        reset_context()
        self.assertEqual(shown['missing']['versions'][0]['evaluation']['trained_passed'], 1)
        self.assertIsNone(shown['missing']['versions'][0]['model_version_id'])
        self.assertEqual((shown['live']['live']['version'], shown['replaced']['live']), (1, None))
        self.assertEqual([item['model_id'] for item in shown['live']['same_name']], [shown['replaced']['model_id']])
        self.assertEqual((shown['moved']['live']['version'], shown['moved']['live']['model_name']), (None, 'imported'))


class LiveTests(HomesCase):
    def trained_build(self, label, **extra):
        version, run = self.trained(label)
        return self.build(output_version=version, training_run=str(run.run_id), **extra)

    def test_the_first_deployment_is_the_main_one_and_a_rename_leaves_it_alone(self):
        one = self.trained_build('run-1')
        two = self.trained_build('run-2', model=one.model)
        deployment = self.deploy(one.output_version, homes.serving_name(one.model))
        self.deploy(two.output_version, homes.serving_name(two.model))
        self.assertEqual(ModelDeployment.all_objects.count(), 1)
        shown = self.open(one.model)
        self.assertEqual((shown['live']['name'], shown['live']['version'], shown['live']['previous']['version']), ('sorter', 2, 1))
        self.assertEqual([(v['version'], v['live']) for v in shown['versions']], [(2, True), (1, False)])
        renamed = self.client.patch(f'{URL}{one.model.model_id}/', {'name': '  Ticket   sorter '}, format='json')
        self.assertEqual(renamed.status_code, 200, renamed.content)
        self.assertEqual((renamed.json()['name'], renamed.json()['app_name'], renamed.json()['live']['name']), ('Ticket sorter', 'sorter', 'sorter'))
        reset_context()
        deployment.refresh_from_db()
        self.assertEqual((deployment.name, deployments.resolve('sorter', tenant=self.tenant.pk, project=self.project)), ('sorter', deployment))
        one.refresh_from_db()
        self.assertEqual(one.name, 'sorter')
        self.assertEqual(AuditEvent.all_objects.filter(action='built_model.rename').count(), 1)
        for bad in ('', ' ', 'x' * 81, 'a\u0007b', None, 5):
            self.assertEqual(self.client.patch(f'{URL}{one.model.model_id}/', {'name': bad}, format='json').status_code, 400, bad)

    def test_rolling_back_changes_the_live_version_and_no_number(self):
        one = self.trained_build('run-1')
        two = self.trained_build('run-2', model=one.model)
        deployment = self.deploy(one.output_version, 'sorter')
        self.deploy(two.output_version, 'sorter')
        deployment.refresh_from_db()
        deployments.rollback(deployment, actor='Nir', resolve_version=lambda uid: ModelVersion.all_objects.get(model_version_id=uid))
        shown = self.open(one.model)
        self.assertEqual((shown['live']['version'], shown['current']['version'], shown['latest']['version']), (1, 1, 2))
        self.assertTrue(homes.is_live(one))
        self.assertFalse(homes.is_live(two))

    def test_a_failed_version_does_not_hide_the_live_one(self):
        one = self.trained_build('run-1')
        self.deploy(one.output_version, 'sorter')
        self.build(model=one.model, status='failed')
        shown = self.open(one.model)
        self.assertEqual((shown['live']['version'], shown['current']['version'], shown['latest']['status']), (1, 1, 'failed'))

    def test_a_deployment_and_a_trained_model_lead_to_their_model(self):
        one = self.trained_build('run-1')
        plain, _ = self.trained('plain-run')
        main, second, stranger = self.deploy(one.output_version, 'sorter'), self.deploy(one.output_version, 'also'), self.deploy(plain, 'plain')
        self.assertEqual([homes.model_of_deployment(item) for item in (main, second, stranger)], [one.model, one.model, None])
        self.assertEqual((homes.build_of_version(one.output_version), homes.build_of_version(plain)), (one, None))
        one.model.refresh_from_db()
        self.assertEqual(one.model.deployment, main)
        self.deploy(plain, 'sorter')  # by hand, at a model that is no version of this one
        self.assertEqual((self.open(one.model)['live']['version'], self.open(one.model)['live']['model_name']), (None, 'plain-run'))

    def test_a_model_first_deployed_by_hand_answers_to_that_name(self):
        one = self.trained_build('run-1')
        self.deploy(one.output_version, 'tickets')
        one.model.refresh_from_db()
        self.assertEqual((one.model.app_name, homes.serving_name(one.model)), ('tickets', 'tickets'))

    def test_a_name_another_model_answers_to_is_never_taken_over(self):
        one = self.trained_build('run-1')
        plain, _ = self.trained('plain-run')
        self.deploy(plain, 'sorter')
        with self.assertRaises(homes.NameTaken):
            homes.serving_name(one.model)
        one.result = {**one.result, 'trained_model': str(one.output_version.model_version_id)}
        one.steps = pipeline.initial_steps('classification')
        one.step = 'deploy'
        better = [{'id': f'c{n}', 'input': 'Hi', 'expected': 'other', 'trained_passed': True, 'base_passed': False} for n in range(30)]
        one.result.update(cases=better, evaluation=verdicts.verdict(better))
        deploy.Deploy().run(one, None)
        self.assertIn('already answers to "sorter"', progress.step_of(one, 'deploy')['note'])
        self.assertEqual((one.status, ModelDeployment.all_objects.get().model_version), ('completed', plain))

    def test_the_test_in_use_is_the_one_approved_last(self):
        build = self.waiting()
        self.client.post(f'{self.url}approve/')
        reset_context()
        build.refresh_from_db()
        self.assertIsNotNone(build.test_version)
        self.assertEqual(build.model.test_version, build.test_version)
        shown = self.open(build.model)
        self.assertEqual((shown['test_version'], shown['versions'][0]['test_version']['cases']), (shown['versions'][0]['test_version'], 3))


class JoinTests(HomesCase):
    def join(self, model, other, code=200):
        response = self.client.post(f'{URL}{model.model_id}/join/', {'model': str(other.model_id)}, format='json')
        self.assertEqual(response.status_code, code, response.content)
        reset_context()
        return response.json()

    def test_joining_numbers_the_versions_by_age_and_keeps_scores_and_deployment(self):
        version, _ = self.trained('run-1')
        first, second = self.build(output_version=version), self.build(passed=(0, 1))
        third = self.build(model=first.model)
        self.deploy(version, 'sorter')
        joined = self.join(second.model, first.model)
        self.assertEqual([(v['version'], v['build_id']) for v in joined['versions']],
                         [(3, str(third.build_id)), (2, str(second.build_id)), (1, str(first.build_id))])
        self.assertEqual([v['evaluation']['trained_passed'] for v in joined['versions']], [1, 0, 1])
        self.assertEqual((joined['live']['version'], joined['app_name'], joined['same_name']), (1, 'sorter', []))
        self.assertFalse(BuiltModel.all_objects.filter(pk=first.model_id).exists())
        self.assertEqual(self.build(model=BuiltModel.all_objects.get()).version, 4)
        self.assertEqual(AuditEvent.all_objects.filter(action='built_model.join').count(), 1)

    def test_two_live_models_keep_both_names_answering(self):
        versions = [self.trained(f'run-{n}')[0] for n in (1, 2)]
        first, second = (self.build(output_version=version) for version in versions)
        self.deploy(versions[0], 'sorter')
        self.deploy(versions[1], 'sorter-2')
        self.assertEqual(self.join(first.model, second.model)['live']['name'], 'sorter')
        other = ModelDeployment.all_objects.get(name='sorter-2')
        self.assertEqual((other.model_version, homes.model_of_deployment(other)), (versions[1], first.model))

    def test_joining_is_refused_while_building_or_for_another_job_project_or_itself(self):
        model = self.build().model
        other_project = Project.all_objects.create(tenant_id=self.tenant.pk, team=self.project.team, name='Other', slug='other')
        self.assertIn('being built', str(self.join(model, self.build(status='running').model, 400)))
        self.assertIn('different kinds', str(self.join(model, self.build(spec={**SPEC, 'task': 'chat'}).model, 400)))
        self.assertIn('two different', str(self.join(model, model, 400)))
        self.join(model, self.build(project=other_project).model, 404)
        self.assertEqual(self.client.post(f'{URL}{model.model_id}/join/', {'model': 'x'}, format='json').status_code, 400)
        self.assertEqual(BuiltModel.all_objects.count(), 4)

    def test_deleting_one_version_leaves_the_others_as_they_were(self):
        examples = Dataset.all_objects.create(tenant_id=self.tenant.pk, project=self.project, name='Ticket examples')
        shared = DatasetRevision.all_objects.create(tenant_id=self.tenant.pk, project=self.project, dataset=examples, revision_no=1, manifest_digest='0' * 64)
        (one, _), (two, _), (three, _) = (self.trained(f'run-{n}') for n in (1, 2, 3))
        first = self.build(output_version=one, dataset_revision=shared.pk, examples=[{'input': 'Hi'}])
        gone = self.build(model=first.model, output_version=two, dataset_revision=shared.pk, passed=(0, 1))
        self.build(model=first.model, output_version=three, dataset_revision=shared.pk)
        self.deploy(one, 'sorter')
        before = self.open(first.model)
        gone.delete()
        after = self.open(first.model)
        self.assertEqual(after['versions'], [version for version in before['versions'] if version['version'] != 2])
        self.assertEqual((after['live'], after['current']), (before['live'], before['current']))
        first.refresh_from_db()
        self.assertEqual(first.examples, [{'input': 'Hi'}])
        self.assertEqual(ModelVersion.all_objects.filter(pk__in=(one.pk, three.pk)).count(), 2)
        self.assertTrue(DatasetRevision.all_objects.filter(pk=shared.pk).exists())

    def test_only_an_empty_model_without_a_deployment_is_removed(self):
        version, _ = self.trained('run-1')
        first = self.build(output_version=version)
        self.build(model=first.model)
        self.assertFalse(homes.remove_if_empty(first.model_id))
        first.model.versions.all().delete()
        self.assertTrue(homes.remove_if_empty(first.model_id))
        kept = self.build(output_version=version)
        self.deploy(version, 'sorter')
        kept.delete()
        self.assertFalse(homes.remove_if_empty(kept.model_id))


class ReadingTests(HomesCase):
    def queries(self):
        reset_context()
        with CaptureQueriesContext(connection) as caught:
            response = self.client.get(URL)
        self.assertEqual(response.status_code, 200, response.content)
        reset_context()
        return len(caught), response.json()

    def fill(self, count):
        for _ in range(count):
            version, _ = self.trained(f'run-{uuid.uuid4()}')
            first = self.build(f'model-{uuid.uuid4().hex[:8]}', output_version=version)
            self.build(first.name, model=first.model, status='failed')
            self.deploy(version, homes.serving_name(first.model))

    def test_listing_50_models_takes_as_many_queries_as_listing_2(self):
        self.fill(2)
        self.queries()  # the first request also records when the key was last used
        few, _ = self.queries()
        self.fill(48)
        many, listed = self.queries()
        self.assertEqual((len(listed['results']), listed['more_available']), (50, False))
        self.assertEqual(many, few)
        self.assertEqual({(m['live']['version'], m['current']['evaluation']['cases'], m['latest']['status'], m['versions_count']) for m in listed['results']},
                         {(1, 1, 'failed', 2)})
        self.build('one-more')
        _, listed = self.queries()
        self.assertEqual((len(listed['results']), listed['more_available']), (50, True))

    def test_the_answers_hold_no_example_or_question(self):
        build = self.build(examples=[{'input': 'SECRET-ROW'}], test_cases=[{'id': 'c1', 'input': 'SECRET-CASE', 'expected': 'other'}])
        build.result['cases'][0]['input'] = 'SECRET-ANSWER'
        build.save()
        self.assertNotIn('SECRET', str(self.open(build.model)) + str(self.queries()[1]))

    def test_the_page_names_the_exact_examples_a_version_learned_from(self):
        examples = Dataset.all_objects.create(tenant_id=self.tenant.pk, project=self.project, name='Ticket examples')
        used = DatasetRevision.all_objects.create(tenant_id=self.tenant.pk, project=self.project, dataset=examples, revision_no=3, manifest_digest='0' * 64)
        one = self.build(dataset_revision=used.pk)
        self.build(model=one.model, status='failed', dataset_revision=999_999)  # deleted since
        self.assertEqual([version['dataset_version'] for version in self.open(one.model)['versions']],
                         [None, {'id': str(used.revision_id), 'name': 'Ticket examples', 'version': 3}])

    def test_a_finished_version_says_how_its_blind_test_asked_it(self):
        cases = [{'id': 'c1', 'input': 'Charged twice', 'expected': 'billing'}, {'id': 'c2', 'input': 'My refund is late', 'expected': 'a' * 150}]
        one = self.build(status='completed', test_cases=cases)
        self.build(model=one.model, status='failed', test_cases=cases)
        self.assertEqual([version['request'] for version in self.open(one.model)['versions']],
                         [None, {'temperature': 0.0, 'max_tokens': 100}])

    def test_the_model_registry_says_which_models_a_build_made(self):
        made, _ = self.trained('made-by-a-build')
        self.trained('plain-run')
        self.build(output_version=made)
        listed = self.client.get('/api/v1/models/').json()['results']
        self.assertEqual({model['name']: model['built'] for model in listed}, {'made-by-a-build': True, 'plain-run': False})

    def test_records_of_another_project_never_appear(self):
        other = Project.all_objects.create(tenant_id=self.tenant.pk, team=self.project.team, name='Other', slug='other')
        mine, theirs = self.build(), self.build(project=other)
        _, listed = self.queries()
        self.assertEqual([m['model_id'] for m in listed['results']], [str(mine.model.model_id)])
        self.assertEqual(listed['results'][0]['same_name'], [])
        for call in (lambda url: self.client.get(url), lambda url: self.client.patch(url, {'name': 'x'}, format='json'),
                     lambda url: self.client.post(f'{url}join/', {'model': str(mine.model.model_id)}, format='json')):
            self.assertEqual(call(f'{URL}{theirs.model.model_id}/').status_code, 404)

    def test_viewers_and_reviewers_read_and_only_engineers_change(self):
        one, two = self.build(), self.build()
        url = f'{URL}{one.model.model_id}/'
        for role, code in ((Role.VIEWER, 403), (Role.REVIEWER, 403), (Role.ENGINEER, 200)):
            with self.subTest(role=role):
                client = self.client_as(role)
                self.assertEqual((client.get(URL).status_code, client.get(url).status_code), (200, 200))
                self.assertEqual(client.patch(url, {'name': 'New name'}, format='json').status_code, code)
                self.assertEqual(client.post(f'{url}join/', {'model': str(two.model.model_id)}, format='json').status_code, code)
                reset_context()
