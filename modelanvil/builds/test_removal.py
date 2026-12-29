"""Deleting a build with everything it made: what goes, what stays and why, stopping halfway, roles and leftovers."""
import io
import logging
import tempfile
from datetime import timedelta
from pathlib import Path
from unittest import mock

from django.apps import apps
from django.conf import settings
from django.db import models
from django.test import override_settings
from django.utils import timezone

from modelanvil.artifacts.models import Artifact, Dataset, DatasetRevision, LineageEdge
from modelanvil.artifacts.storage import LocalArtifactStorage, artifact_storage_backend
from modelanvil.artifacts.transfers import upload_staged_artifact
from modelanvil.builds import fixed_tests, homes, pipeline, removal
from modelanvil.builds.models import BuiltModel, ModelBuild
from modelanvil.builds.test_homes import SPEC, HomesCase
from modelanvil.core.models import AuditEvent, Deletion, IdempotencyKey
from modelanvil.core.tenancy import reset_context
from modelanvil.identity.models import ApiKey, Project, Role
from modelanvil.jobs.models import Job, JobAttempt, WorkerPool
from modelanvil.ops import cleanup, deletion
from modelanvil.runners.models import (DeploymentCanary, EvaluationRun, EvaluationSuite, EvaluationSuiteVersion, Model, ModelDeployment, ModelVersion,
                                       TrainingCheckpoint, TrainingRun)

MARKER = 'zebra-crossing-7731'


class RemovalCase(HomesCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(); self.addCleanup(folder.cleanup)
        self.storage = Path(folder.name)
        override = override_settings(MODELANVIL={**settings.MODELANVIL, 'artifact_backend': 'filesystem', 'artifact_root': folder.name})
        override.enable(); self.addCleanup(override.disable)
        super().setUp()
        self.base = self.trained('base')[0]

    def file(self, key, text=MARKER, **extra):
        import hashlib
        data = text.encode()
        artifact = Artifact.all_objects.create(tenant_id=self.tenant.pk, project=self.project, storage_location_id='local', object_key=key, byte_size=len(data),
                                               sha256=hashlib.sha256(data).hexdigest(), media_type='application/json', **extra)
        upload_staged_artifact(artifact, io.BytesIO(data), backend=artifact_storage_backend())
        artifact.refresh_from_db()
        return artifact

    def dataset(self, name):
        dataset = Dataset.all_objects.create(tenant_id=self.tenant.pk, project=self.project, name=name)
        uploaded = self.file(f'uploads/{dataset.dataset_id}/inputs/a.jsonl')
        manifest = self.file(f'datasets/{dataset.dataset_id}/b.json', metadata={'kind': 'prepared_dataset', 'input_artifact_id': str(uploaded.artifact_id)})
        revision = DatasetRevision.all_objects.create(tenant_id=self.tenant.pk, project=self.project, dataset=dataset, revision_no=1, manifest_digest=manifest.sha256,
                                                      manifest_artifact=manifest, row_count=12, state='published', metadata={'input_artifact_id': str(uploaded.artifact_id)})
        LineageEdge.all_objects.create(tenant_id=self.tenant.pk, parent_artifact=uploaded, child_artifact=manifest, relation='derived_dataset')
        return revision

    def training(self, revision, status='completed', output=None):
        """A run with its job, a checkpoint and its files, as the training service leaves them."""
        pool, _ = WorkerPool.all_objects.get_or_create(tenant_id=self.tenant.pk, name='pool', defaults={'queue_name': 'pool'})
        job = Job.all_objects.create(tenant_id=self.tenant.pk, project=self.project, name='train', pool=pool, status='succeeded' if status == 'completed' else 'failed')
        JobAttempt.all_objects.create(tenant_id=self.tenant.pk, job=job, fencing_token='t')
        run = TrainingRun.all_objects.create(tenant_id=self.tenant.pk, project=self.project, recipe_type='full_sft', status=status, job=job, dataset_revision=revision,
                                             tokenizer_version=self.base.tokenizer, base_model_version=self.base, output_model_version=output, current_step=8)
        weights = self.file(f'gpu-training/{run.run_id}/1/8/model.safetensors')
        TrainingCheckpoint.all_objects.create(tenant_id=self.tenant.pk, training_run=run, step=8, state_digest='d',
                                              weights_manifest={'files': {'model.safetensors': {'artifact_id': str(weights.artifact_id)}}})
        return run

    def made(self, name='sorter', **extra):
        """A finished build with everything a real one leaves behind."""
        build = self.build(name, **extra)
        revision = self.dataset(f'{name} (teacher examples, build {build.build_id.hex[-8:]}-abc)')
        version = ModelVersion.all_objects.create(tenant_id=self.tenant.pk, project=self.project, architecture_ref='llama', tokenizer=self.base.tokenizer,
                                                  model=Model.all_objects.create(tenant_id=self.tenant.pk, project=self.project, name=f'sft-{build.pk}'))
        run = self.training(revision, output=version)
        suite = EvaluationSuite.all_objects.create(tenant_id=self.tenant.pk, project=self.project, name=f'Blind test {build.pk}')
        test = EvaluationSuiteVersion.all_objects.create(tenant_id=self.tenant.pk, project=self.project, suite=suite, digest='sha256:1', schema_id='blind_test_v1',
                                                         cases=[{'case_id': 'c1', 'input_prompt': MARKER, 'expected_output': 'other'}], origin={'model': name, 'approved_by': {}, 'approved_at': None, **{key: SPEC[key] for key in ('task', 'metric', 'labels')}})
        key = pipeline.issue_key(build)
        build.examples, build.error, build.dataset_revision, build.training_run = [{'input': MARKER}], MARKER, revision.pk, str(run.run_id)
        build.output_version, build.test_version, build.agent_key = version, test, key
        build.save()
        BuiltModel.all_objects.filter(pk=build.model_id).update(test_version=test)
        return build

    def url(self, build):
        return f'/api/v1/model-builds/{build.build_id}/deletion/'

    def preview(self, build, source=False, client=None):
        response = (client or self.client).get(self.url(build), {'source': '1'} if source else {})
        self.assertEqual(response.status_code, 200, response.content)
        reset_context()
        return response.json()

    def delete(self, build, source=False, code=202, digest=None):
        body = {'digest': digest or self.preview(build, source)['digest'], 'source': source}
        response = self.client.post(self.url(build), body, format='json')
        self.assertEqual(response.status_code, code, response.content)
        reset_context()
        return response.json()

    def files(self):
        return sorted(str(path.relative_to(self.storage)) for path in self.storage.rglob('*') if path.is_file())

    def leftovers(self, words):
        """Every table and stored file that still holds any of these words."""
        found = set()
        for table in apps.get_models():
            columns = [item.name for item in table._meta.concrete_fields if isinstance(item, (models.CharField, models.TextField, models.JSONField))]
            for values in table._base_manager.values_list(*columns) if columns else ():
                found |= {table._meta.label for word in words if word in repr(values)}
        for path in self.storage.rglob('*'):
            if path.is_file() and any(word.encode() in path.read_bytes() for word in words):
                found.add(path.name)
        return found


class BelongsTests(RemovalCase):
    def kinds(self, items):
        return sorted(item['kind'] for item in items)

    def test_a_version_that_was_improved_goes_and_the_next_one_keeps_working(self):
        first = self.made('sorter')
        named = {'compared': {'kind': 'live', 'model': str(first.output_version.model_version_id), 'version': 1}, 'rows': [{'input': MARKER}]}
        second = self.made('sorter-2', model=first.model, previous=first)
        ModelBuild.all_objects.filter(pk=second.pk).update(result=named)
        shown = self.preview(first)
        self.assertEqual((shown['taught'], [item for item in shown['kept'] if item['kind'] != 'test']), ([2], []))
        ModelBuild.all_objects.filter(pk=second.pk).update(status='failed')
        self.assertIn('model', [item['kind'] for item in self.preview(first)['kept']], 'it can be carried on, and is compared with the first')
        ModelBuild.all_objects.filter(pk=second.pk).update(status='completed')
        self.assertEqual(self.delete(first)['state'], 'done')
        second.refresh_from_db()
        self.assertEqual((second.previous, second.result), (None, named))
        self.assertTrue(ModelVersion.all_objects.filter(pk=second.output_version_id).exists())
        self.assertFalse(ModelVersion.all_objects.filter(pk=first.output_version_id).exists())

    def test_a_build_something_still_needs_is_refused_and_never_reported_as_deleted(self):
        first = self.made('sorter')
        second = self.made('sorter-2', model=first.model, previous=first)
        ModelBuild.all_objects.filter(pk=second.pk).update(status='running')
        shown = self.preview(first)
        self.assertNotIn('build', self.kinds(shown['removed']))
        self.assertEqual([item['used_by'] for item in shown['kept'] if item['kind'] == 'build'], [[{'kind': 'build', 'name': 'sorter 2'}]])
        self.delete(first, code=400)
        self.assertFalse(Deletion.all_objects.exists() or AuditEvent.all_objects.filter(action='model_build.delete').exists())
        self.assertTrue(ApiKey.objects.get(pk=first.agent_key_id).is_active)
        # The same when it is needed only after the click.
        deletion.run(deletion.start(removal.KIND, first.build_id, first.project, {}).pk)
        found = Deletion.all_objects.get()
        self.assertEqual((found.state, found.summary), ('refused', {'code': 'needed', 'count': 1}))
        self.assertTrue(ApiKey.objects.get(pk=first.agent_key_id).is_active)
        self.assertIsNone(self.preview(first)['state'])

    def test_a_deletion_once_marked_as_done_that_removed_nothing_can_be_asked_for_again(self):
        build = self.made()
        Deletion.all_objects.create(tenant_id=self.tenant.pk, project=self.project, kind=removal.KIND, target=build.build_id, state='done', summary={'files': 0}, finished_at=timezone.now())
        self.assertIn('build', self.kinds(self.preview(build)['removed']))
        self.assertEqual(self.delete(build)['state'], 'done')
        self.assertFalse(ModelBuild.all_objects.exists())
        self.assertEqual(self.client.get(self.url(build)).json()['state'], 'done')

    def test_everything_a_build_made_goes_and_the_base_model_stays(self):
        build = self.made()
        self.file(f'managed-models/{self.base.model_version_id}/weights', 'base weights')
        shown = self.preview(build)
        self.assertEqual((self.kinds(shown['removed']), shown['kept'], shown['serving']), (['build', 'examples', 'model', 'test', 'training'], [], []))
        self.assertEqual((shown['files'], shown['bytes']), (3, 3 * len(MARKER)))
        logging.getLogger('django.db.backends').setLevel(logging.INFO)
        with self.assertLogs('modelanvil', 'DEBUG') as ours, self.assertLogs('django', 'DEBUG') as web:
            logging.getLogger('modelanvil').info('deleting'), logging.getLogger('django').info('deleting')
            self.assertEqual(self.delete(build)['state'], 'done')
        self.assertNotIn(MARKER, str([vars(record) for record in ours.records + web.records]))
        self.assertEqual(self.leftovers([MARKER, str(build.build_id), build.build_id.hex[-8:]]), set())
        self.assertTrue(ModelVersion.all_objects.filter(pk=self.base.pk).exists())
        self.assertEqual(len(self.files()), 1)  # the base model's file
        self.assertFalse(BuiltModel.all_objects.exists())
        self.assertFalse(Job.all_objects.exists())

    def test_examples_another_training_uses_stay_with_the_reason(self):
        build = self.made()
        other = self.training(DatasetRevision.all_objects.get(pk=build.dataset_revision), output=self.trained('by hand')[0])
        shown = self.preview(build)
        self.assertEqual([(item['kind'], item['used_by'][0]['kind']) for item in shown['kept']], [('examples', 'training')])
        self.delete(build)
        other.refresh_from_db()
        self.assertEqual(other.dataset_revision_id, build.dataset_revision)
        self.assertFalse(ModelBuild.all_objects.exists())
        self.assertFalse(TrainingRun.all_objects.filter(run_id=build.training_run).exists())
        self.assertEqual(sum('datasets' in name or 'uploads' in name for name in self.files()), 2)

    def test_a_model_another_training_started_from_stays_with_what_it_needs(self):
        build = self.made()
        TrainingRun.all_objects.create(tenant_id=self.tenant.pk, project=self.project, recipe_type='full_sft', tokenizer_version=self.base.tokenizer,
                                       base_model_version=build.output_version)
        shown = self.preview(build)
        self.assertEqual(self.kinds(shown['kept']), ['model'])
        self.delete(build)
        self.assertTrue(ModelVersion.all_objects.filter(pk=build.output_version_id).exists())

    def test_a_record_that_only_names_a_file_in_its_json_keeps_it(self):
        build = self.made()
        weights = Artifact.all_objects.get(object_key__startswith='gpu-training')
        ModelVersion.all_objects.filter(pk=self.base.pk).update(metadata={'files': {'adapter': str(weights.artifact_id)}})
        self.assertEqual(self.kinds(self.preview(build)['kept']), ['examples', 'model', 'training'])
        self.delete(build)
        self.assertEqual(sum('gpu-training' in name for name in self.files()), 1)

    def test_versions_of_one_model(self):
        first = self.made()
        second = self.made(model=first.model)
        ModelBuild.all_objects.filter(pk=second.pk).update(test_version=first.test_version)
        BuiltModel.all_objects.update(test_version=first.test_version)
        shown = self.preview(first)
        self.assertEqual([(item['kind'], item['used_by']) for item in shown['kept']], [('test', [{'kind': 'build', 'name': 'sorter 2'}])])
        self.delete(first)
        second.refresh_from_db()
        self.assertEqual((second.version, second.test_version_id, second.output_version_id is not None), (2, first.test_version_id, True))
        third = self.made(model=first.model)
        self.assertEqual(third.version, 3)
        self.delete(third)
        self.assertEqual(BuiltModel.all_objects.get().test_version_id, first.test_version_id)  # its own test is gone, the older one is used again
        self.delete(second)
        self.assertFalse(BuiltModel.all_objects.exists())
        self.assertFalse(EvaluationSuite.all_objects.filter(pk=first.test_version.suite_id).exists())

    def test_the_next_test_joins_the_suite_after_its_first_version_is_deleted(self):
        first = self.made()
        suite, cases = first.test_version.suite, [{'input': 'Hi', 'expected': 'other', 'target': 'other'}]
        second = self.build(model=first.model, status='waiting', test_cases=cases, test_version=first.test_version)
        fixed_tests.freeze(second); second.save()
        self.delete(first)
        third = self.build(model=first.model, status='waiting', test_cases=[{**cases[0], 'input': 'Hello'}])
        self.assertEqual((fixed_tests.freeze(third).suite_id, third.test_version.revision_no), (suite.pk, 3))

    def test_a_test_another_model_was_scored_on_stays(self):
        build = self.made()
        EvaluationRun.all_objects.create(tenant_id=self.tenant.pk, project=self.project, suite_version=build.test_version, candidate_model_version=self.base, status='completed')
        self.assertEqual([(item['kind'], item['used_by'][0]['kind']) for item in self.preview(build)['kept']], [('test', 'evaluation')])
        self.delete(build)
        self.assertTrue(EvaluationRun.all_objects.exists())

    def test_what_a_failed_build_left_goes_with_its_failed_attempts(self):
        build = self.build(status='failed')
        revision = self.dataset(f'sorter (teacher examples, build {build.build_id.hex[-8:]}-abc)')
        first, last = self.training(revision, 'failed'), self.training(revision, 'cancelled')
        ModelBuild.all_objects.filter(pk=build.pk).update(training_run=str(last.run_id), dataset_revision=revision.pk, agent_key=pipeline.issue_key(build))
        old, older = pipeline.issue_key(build), pipeline.issue_key(build)  # from before it was carried on
        ApiKey.objects.filter(pk=old.pk).update(is_active=False)
        ApiKey.objects.filter(pk=older.pk).update(is_active=False, name=f'Model build {build.name}')
        self.assertEqual(self.kinds(self.preview(build)['removed']), ['build', 'examples', 'training', 'training'])
        self.delete(build)
        self.assertFalse(TrainingRun.all_objects.filter(pk__in=(first.pk, last.pk)).exists())
        self.assertFalse(ApiKey.objects.filter(name__startswith='Model build').exists())
        self.assertEqual(self.files(), [])

    def test_your_own_data_stays_unless_you_tick_it(self):
        source = self.dataset('my tickets')
        build, other = self.made(source_revision=source), self.made('second', source_revision=source)
        shown = self.preview(build)
        self.assertEqual([(item['kind'], item['name'], item['reason']) for item in shown['kept']], [('source', 'my tickets', 'yours')])
        ticked = self.preview(build, source=True)
        self.assertEqual([(item['kind'], item['reason'], item['used_by']) for item in ticked['kept']], [('source', 'in_use', [{'kind': 'build', 'name': 'second 1'}])])
        self.delete(build)
        self.assertTrue(DatasetRevision.all_objects.filter(pk=source.pk).exists())
        self.assertIn('source', self.kinds(self.preview(other, source=True)['removed']))
        self.delete(other, source=True)
        self.assertFalse(Dataset.all_objects.exists())
        self.assertEqual(self.files(), [])


class InUseTests(RemovalCase):
    def test_a_live_model_is_refused_until_it_is_out_of_use(self):
        build = self.made()
        self.deploy(build.output_version, 'sorter')
        shown = self.preview(build)
        self.assertEqual((shown['serving'], shown['kept'], len(shown['removed'])), (['sorter'], [], 5))  # the list as it is once it's free
        self.assertIn('in use as', str(self.delete(build, code=400)))
        self.assertTrue(ApiKey.objects.get(pk=build.agent_key_id).is_active)
        ModelDeployment.all_objects.all().delete()
        self.assertEqual(self.delete(build)['state'], 'done')

    def test_a_model_on_trial_is_refused(self):
        live, build = self.made('live'), self.made()
        deployment = self.deploy(live.output_version, 'sorter')
        DeploymentCanary.all_objects.create(tenant_id=self.tenant.pk, project=self.project, deployment=deployment, stable_version=live.output_version,
                                            candidate_version=build.output_version, status='running')
        shown = self.preview(build)
        self.assertEqual((shown['serving'], shown['trying'], shown['kept']), ([], ['sorter'], []))
        self.delete(build, code=400)
        self.assertTrue(ModelVersion.all_objects.filter(pk=build.output_version_id).exists())
        self.assertEqual(self.preview(live)['serving'], ['sorter'])

    def test_a_model_that_went_live_after_the_click_is_not_removed(self):
        build = self.made()
        with mock.patch.object(deletion, 'run'):
            self.delete(build)
        self.deploy(build.output_version, 'sorter')
        found = deletion.run(Deletion.all_objects.get().pk)
        self.assertEqual((found.state, found.summary), ('refused', {'code': 'in_use', 'count': 1}))
        self.assertTrue(ModelBuild.all_objects.filter(pk=build.pk).exists())
        ModelDeployment.all_objects.all().delete()
        self.assertEqual(self.delete(build)['state'], 'done')  # and it can be asked for again

    def test_rolling_back_cannot_choose_a_deleted_version(self):
        first = self.made()
        second, third = self.made(model=first.model), self.made(model=first.model)
        for build in (first, second, third):
            self.deploy(build.output_version, 'sorter')
        self.delete(second)
        response = self.client.post('/api/v1/deployments/sorter/rollback/', format='json')
        self.assertEqual(response.status_code, 200, response.content)
        self.assertEqual(ModelDeployment.all_objects.get().model_version_id, first.output_version_id)

    def test_something_new_on_the_list_is_shown_before_anything_goes(self):
        build = self.made()
        digest = self.preview(build)['digest']
        TrainingRun.all_objects.create(tenant_id=self.tenant.pk, project=self.project, recipe_type='full_sft', tokenizer_version=self.base.tokenizer,
                                       base_model_version=build.output_version)
        answer = self.delete(build, code=409, digest=digest)
        self.assertEqual((answer['changed'], [item['kind'] for item in answer['kept']]), (True, ['model']))
        self.assertFalse(Deletion.all_objects.exists())


class StepTests(RemovalCase):
    def test_the_key_stops_at_once_and_a_working_build_is_waited_for(self):
        build = self.made(status='running')
        ModelBuild.all_objects.filter(pk=build.pk).update(claimed_until=timezone.now() + timedelta(minutes=5))
        self.assertTrue(self.preview(build)['working'])
        self.assertEqual(self.delete(build)['state'], 'stopping')
        self.assertFalse(ApiKey.objects.get(pk=build.agent_key_id).is_active)
        build.refresh_from_db()
        self.assertEqual(build.status, 'cancelled')
        listed = self.client.get('/api/v1/model-builds/').json()
        self.assertTrue(listed['results'][0]['deleting'], listed)
        reset_context()
        ModelBuild.all_objects.filter(pk=build.pk).update(claimed_until=None)
        Deletion.all_objects.update(next_at=timezone.now())
        self.assertEqual(self.client.get(self.url(build)).json()['state'], 'done')  # looking at it carries it on

    def test_a_stop_at_any_file_leaves_nothing_after_a_retry(self):
        total = 3
        for stop_at in range(total):
            with self.subTest(stop_at=stop_at):
                build, seen = self.made(), []

                def breaking(backend, tenant, key, stop_at=stop_at, seen=seen, real=LocalArtifactStorage.delete):
                    if len(seen) == stop_at:
                        raise OSError(MARKER)
                    seen.append(key)
                    real(backend, tenant, key)
                with mock.patch.object(LocalArtifactStorage, 'delete', breaking), self.assertLogs(deletion.logger, 'ERROR') as said:
                    answer = self.delete(build)
                self.assertEqual((answer['state'], answer['error'], answer['files_left']), ('files', True, total))
                self.assertNotIn(MARKER, str(said.output))
                self.assertEqual(Deletion.all_objects.get(target=build.build_id).error, 'OSError')
                self.assertEqual(self.client.post(self.url(build), {'digest': ''}, format='json').json()['state'], 'done')  # "Try again"
                reset_context()
                self.assertEqual(self.files(), [])

    def test_a_stop_while_records_go_changes_nothing_and_the_clean_up_finishes_it(self):
        build, before = self.made(), None
        before = self.files()
        with mock.patch.object(homes, 'remove_if_empty', side_effect=RuntimeError(MARKER)), self.assertLogs(deletion.logger, 'ERROR'):
            self.assertEqual(self.delete(build)['state'], 'stopping')
        self.assertTrue(DatasetRevision.all_objects.filter(pk=build.dataset_revision).exists())
        self.assertEqual(self.files(), before)
        with mock.patch('django.utils.timezone.now', return_value=timezone.now() + timedelta(minutes=2)):
            cleanup.run_due()
        self.assertEqual(Deletion.all_objects.get().state, 'done')
        self.assertEqual(self.files(), [])

    def test_a_process_that_died_is_taken_over(self):
        build = self.made()
        with mock.patch.object(deletion, 'run'):
            self.delete(build)
        now = timezone.now()
        Deletion.all_objects.update(claim='00000000-0000-7000-8000-000000000000', claimed_until=now + deletion.CLAIM)
        pk = Deletion.all_objects.get().pk
        self.assertIsNone(deletion.run(pk))
        with mock.patch('django.utils.timezone.now', return_value=now + deletion.CLAIM):
            self.assertEqual(deletion.run(pk).state, 'done')


class WhoTests(RemovalCase):
    def test_only_people_who_can_change_the_project_delete(self):
        build = self.made()
        digest = self.preview(build, client=self.client_as(Role.VIEWER))['digest']
        for role in (Role.VIEWER, Role.REVIEWER):
            self.assertEqual(self.client_as(role).post(self.url(build), {'digest': digest}, format='json').status_code, 403)
            reset_context()
        self.assertTrue(ApiKey.objects.get(pk=build.agent_key_id).is_active)

    def test_another_project_gets_not_found(self):
        other = Project.all_objects.create(tenant_id=self.tenant.pk, team=self.project.team, name='Other', slug='other')
        build = self.made()
        self.client.credentials(**{**self.client._credentials, 'HTTP_X_PROJECT_ID': str(other.pk)})
        for _ in range(2):
            self.assertEqual(self.client.get(self.url(build)).status_code, 404)
            self.assertEqual(self.client.post(self.url(build), {'digest': 'x'}, format='json').status_code, 404)
            reset_context()
            Deletion.all_objects.get_or_create(tenant_id=self.tenant.pk, project=self.project, kind=removal.KIND, target=build.build_id)

    def test_one_event_without_text_says_who_asked(self):
        build = self.made(name=MARKER)
        IdempotencyKey.all_objects.create(tenant_id=self.tenant.pk, key='k', http_method='POST', path='/x', response_body={'build': str(build.build_id), 'text': MARKER})
        AuditEvent.objects.all()
        before = set(AuditEvent.all_objects.values_list('pk', flat=True))
        self.delete(build)
        event = AuditEvent.all_objects.exclude(pk__in=before).get()
        self.assertEqual((event.action, str(event.resource_id)), ('model_build.delete', str(build.build_id)))
        self.assertIsNotNone(event.actor_id)
        self.assertEqual(self.leftovers([MARKER]), set())
