"""What each way of deleting leaves behind: a unique word is searched for in every table and every stored file."""
import uuid
from unittest import mock

from django.test import tag
from django.utils import timezone

from modelanvil.annotation.models import LabelingCampaign, LabelSchema, RubricRevision
from modelanvil.artifacts.models import Artifact, Dataset, DatasetRevision, TransferSession
from modelanvil.artifacts.storage import LocalArtifactStorage
from modelanvil.artifacts.transfers import add_transfer_part
from modelanvil.builds.test_removal import MARKER, RemovalCase
from modelanvil.core.models import AuditEvent, Deletion, IdempotencyKey
from modelanvil.core.tenancy import reset_context
from modelanvil.identity.models import ApiKey, Project, ProjectGrant, Role, generate_api_key
from modelanvil.jobs.models import Job, WorkerPool
from modelanvil.live.models import LiveChange
from modelanvil.ops import cleanup, deletion
from modelanvil.runners.models import (CapturedExchange, ChatComparison, ChatConversation, ChatExample, ConversationTestSet, FailureReport, InferenceRequest,
                                       ModelDeployment, TokenizerVersion, TrainingCheckpoint, TrainingRun)

TURNS = [{'role': 'user', 'content': MARKER}, {'role': 'assistant', 'content': MARKER}]


class LeftoverCase(RemovalCase):
    def clean(self):
        reset_context()
        self.assertEqual((self.leftovers([MARKER]), self.files()), (set(), []))

    def gone(self, address, code=204):
        response = self.client.delete(address)
        self.assertEqual(response.status_code, code, response.content)
        reset_context()
        return response.json() if response.content else None

    def chat(self, **extra):
        return ChatConversation.all_objects.create(tenant_id=self.tenant.pk, project=self.project, title=MARKER, messages=TURNS, **extra)

    def compare(self, chat, **extra):
        pair = [InferenceRequest.all_objects.create(tenant_id=self.tenant.pk, project=self.project, model_version=self.base, principal_id='p', input_digest='a' * 64) for _ in range(2)]
        return ChatComparison.all_objects.create(tenant_id=self.tenant.pk, project=self.project, conversation=chat, first_request=pair[0], second_request=pair[1],
                                                 first_text=MARKER, second_text=MARKER, first_is_a=True, messages=TURNS, **extra)

    def campaign(self, project=None):
        schema = LabelSchema.all_objects.create(tenant_id=self.tenant.pk, name=f'schema {uuid.uuid4()}', specification={'help': MARKER})
        rubric = RubricRevision.all_objects.create(tenant_id=self.tenant.pk, name=f'rubric {uuid.uuid4()}', guidelines_text=MARKER)
        return LabelingCampaign.all_objects.create(tenant_id=self.tenant.pk, project=project or self.project, name='Which answer is better', label_schema=schema, rubric=rubric)


@tag('postgresql')
class SmallThingsTests(LeftoverCase):
    def test_a_chat_goes_with_its_comparisons_and_pictures(self):
        picture = self.file('uploads/one/photo.png')
        chat = self.chat(configuration={'image_artifact': str(picture.artifact_id)})
        self.compare(chat)
        self.gone(f'/api/v1/chat-conversations/{chat.conversation_id}/')
        self.clean()

    def test_a_picture_another_chat_shows_stays(self):
        picture = self.file('uploads/one/photo.png')
        first, second = (self.chat(configuration={'image_artifact': str(picture.artifact_id)}) for _ in range(2))
        self.gone(f'/api/v1/chat-conversations/{first.conversation_id}/')
        self.assertEqual(len(self.files()), 1)
        self.gone(f'/api/v1/chat-conversations/{second.conversation_id}/')
        self.clean()

    def test_a_comparison_in_a_review_stays_and_the_answer_says_so(self):
        chat = self.chat()
        kept = self.compare(chat, review_campaign=self.campaign())
        answer = self.gone(f'/api/v1/chat-conversations/{chat.conversation_id}/', 200)
        self.assertEqual(answer, {'kept_in_reviews': ['Which answer is better']})
        self.assertEqual(list(ChatComparison.all_objects.values_list('pk', 'conversation')), [(kept.pk, None)])

    def test_an_example_saved_from_a_chat_is_its_own_copy(self):
        chat = self.chat()
        example = ChatExample.all_objects.create(tenant_id=self.tenant.pk, project=self.project, messages=TURNS, conversation=chat)
        self.gone(f'/api/v1/chat-conversations/{chat.conversation_id}/')
        self.assertEqual(self.leftovers([MARKER]), {'runners.ChatExample'})
        self.gone(f'/api/v1/chat-examples/{example.example_id}/')
        self.clean()

    def test_a_recorded_request_and_a_test_set(self):
        request = CapturedExchange.all_objects.create(tenant_id=self.tenant.pk, project=self.project, model_ref='x', messages=TURNS, reply=MARKER)
        tests = ConversationTestSet.all_objects.create(tenant_id=self.tenant.pk, project=self.project, name=MARKER, job=MARKER, cases=[MARKER])
        self.gone(f'/api/v1/captured-exchanges/{request.exchange_id}/')
        self.gone(f'/api/v1/conversation-test-sets/{tests.set_id}/')
        self.clean()

    def test_an_uploaded_file(self):
        file = self.file('uploads/one/notes.txt')
        self.gone(f'/api/v1/artifacts/{file.artifact_id}/')
        self.clean()
        self.assertEqual(AuditEvent.all_objects.filter(action='file.delete').count(), 1)

    def test_a_file_another_item_uses_is_kept(self):
        revision = self.dataset('mine')
        answer = self.gone(f'/api/v1/artifacts/{revision.manifest_artifact.artifact_id}/', 409)
        self.assertEqual(answer['used_by'], [{'kind': 'dataset', 'name': 'mine'}])
        # The upload is also named by the copy that was prepared from it. The person is told of the examples, not of that copy.
        answer = self.gone(f'/api/v1/artifacts/{revision.metadata["input_artifact_id"]}/', 409)
        self.assertEqual(answer['used_by'], [{'kind': 'dataset', 'name': 'mine'}])
        self.assertEqual(len(self.files()), 2)

    def test_a_file_only_another_file_names_says_which(self):
        source = self.file('uploads/one/talk.wav')
        self.file('uploads/two/talk.txt', metadata={'made_from': str(source.artifact_id)})
        answer = self.gone(f'/api/v1/artifacts/{source.artifact_id}/', 409)
        self.assertEqual(answer['used_by'], [{'kind': 'file', 'name': 'talk.txt'}])

    def test_an_upload_waits_for_a_copy_that_is_still_being_deleted(self):
        revision = self.dataset('mine')
        DatasetRevision.all_objects.filter(pk=revision.pk).update(state='draft')
        copy = Deletion.all_objects.create(tenant_id=self.tenant.pk, project=self.project, kind='file', target=revision.manifest_artifact.artifact_id,
                                           claim=uuid.uuid4(), claimed_until=timezone.now() + deletion.CLAIM)  # another process has it
        self.gone(f'/api/v1/dataset-revisions/{revision.revision_id}/')
        self.assertEqual(len(self.files()), 2)
        Deletion.all_objects.filter(pk=copy.pk).update(claim=None, claimed_until=None)
        for _ in range(2):
            Deletion.all_objects.update(next_at=timezone.now())
            deletion.run_open()
        self.clean()

    def test_a_file_named_by_an_id_is_called_a_file(self):
        source = self.file('uploads/one/talk.wav')
        self.file(f'uploads/two/{uuid.uuid4()}.json', metadata={'made_from': str(source.artifact_id)})
        self.assertEqual(self.gone(f'/api/v1/artifacts/{source.artifact_id}/', 409)['used_by'], [{'kind': 'file', 'name': ''}])

    def test_names_stored_by_an_earlier_version_are_removed(self):
        from importlib import import_module
        from django.apps import apps
        Deletion.all_objects.create(tenant_id=self.tenant.pk, project=self.project, kind='file', target=uuid.uuid4(), state='refused',
                                    summary={'code': 'in_use', 'names': [MARKER]})
        import_module('modelanvil.core.migrations.0014_deletion_without_names').count(apps, None)
        self.assertEqual(Deletion.all_objects.get().summary, {'code': 'in_use', 'count': 1})

    def test_a_refusal_does_not_keep_the_name_of_what_was_in_the_way(self):
        picture = self.file('uploads/one/photo.png')
        chat = self.chat(configuration={'image_artifact': str(picture.artifact_id)})
        answer = self.gone(f'/api/v1/artifacts/{picture.artifact_id}/', 409)
        self.assertEqual(answer['used_by'], [{'kind': 'chat', 'name': MARKER}])
        self.gone(f'/api/v1/chat-conversations/{chat.conversation_id}/')
        self.clean()

    def test_the_s3_store_loses_only_the_deleted_file(self):
        import io
        from modelanvil.artifacts.storage import S3ArtifactStorage
        from modelanvil.artifacts.test_storage import S3ArtifactStorageTests
        first = self.file('uploads/one/notes.txt')
        second = self.file('uploads/two/notes.txt')
        client = S3ArtifactStorageTests.FakeS3()
        store = S3ArtifactStorage(bucket='artifacts', client=client)
        for file in (first, second):
            store.put(self.tenant.pk, file.object_key, io.BytesIO(MARKER.encode()))
        with mock.patch('modelanvil.artifacts.storage.artifact_storage_backend', return_value=store):
            self.gone(f'/api/v1/artifacts/{first.artifact_id}/')
        self.assertEqual(list(client.objects), [('artifacts', f'{self.tenant.pk}/uploads/two/notes.txt')])

    def test_an_upload_that_never_finished_takes_its_parts_along(self):
        import hashlib
        import io
        from modelanvil.artifacts.storage import artifact_storage_backend
        data = MARKER.encode()
        file = Artifact.all_objects.create(tenant_id=self.tenant.pk, project=self.project, storage_location_id='local', object_key='uploads/one/half.txt',
                                           sha256='a' * 64, byte_size=2 * len(data), media_type='text/plain')
        transfer = TransferSession.all_objects.create(tenant_id=self.tenant.pk, artifact=file)
        add_transfer_part(transfer, 1, io.BytesIO(data), expected_sha256=hashlib.sha256(data).hexdigest(), expected_size=len(data), backend=artifact_storage_backend())
        self.assertEqual(len(self.files()), 1)
        self.gone(f'/api/v1/artifacts/{file.artifact_id}/')
        self.clean()

    def test_a_draft_version_of_a_dataset(self):
        revision = self.dataset('mine')
        self.gone(f'/api/v1/dataset-revisions/{revision.revision_id}/', 409)
        DatasetRevision.all_objects.filter(pk=revision.pk).update(state='draft')
        self.gone(f'/api/v1/dataset-revisions/{revision.revision_id}/')
        self.clean()


@tag('postgresql')
class DatasetTests(LeftoverCase):
    def url(self, revision):
        return f'/api/v1/datasets/{revision.dataset.dataset_id}/'

    def shown(self, revision, code=200):
        response = self.client.get(self.url(revision) + 'deletion/')
        self.assertEqual(response.status_code, code, response.content)
        reset_context()
        return response.json()

    def confirm(self, revision, code=202, **answer):
        response = self.client.post(self.url(revision) + 'deletion/', {'digest': self.shown(revision)['digest'], **answer}, format='json')
        self.assertEqual(response.status_code, code, response.content)
        reset_context()
        return response.json()

    def test_a_dataset_nothing_was_made_from_goes_at_once(self):
        self.gone(self.url(self.dataset(MARKER)))
        self.clean()

    def test_the_list_says_what_goes(self):
        shown = self.shown(self.dataset('mine'))
        self.assertEqual((shown['name'], shown['versions'], shown['rows'], shown['files'], shown['learned'], shown['needed']), ('mine', 1, 12, 2, [], []))

    def test_data_a_model_learned_from_needs_an_answer_and_the_model_stays(self):
        revision = self.dataset('mine')
        run = self.training(revision, output=self.base)
        # A real checkpoint names the data its training used.
        TrainingCheckpoint.all_objects.update_or_create(tenant_id=self.tenant.pk, training_run=run, step=9, defaults={
            'state_digest': 'a' * 64, 'weights_manifest': {'pins': {'dataset_id': str(revision.revision_id)}}})
        answer = self.gone(self.url(revision), 409)
        self.assertEqual(([item['kind'] for item in answer['learned']], answer['needed']), (['training'], []))
        self.confirm(revision, 400)
        self.assertEqual(Dataset.all_objects.count(), 1)
        self.assertEqual(self.confirm(revision, models_stay=True)['state'], 'done')
        run.refresh_from_db()
        self.assertEqual((run.dataset_revision, run.output_model_version), (None, self.base))
        self.assertEqual([name for name in self.files() if 'gpu-training' not in name], [])

    def test_a_build_that_learned_from_it_is_named_and_a_waiting_one_keeps_it(self):
        revision = self.dataset('mine')
        build = self.build('sorter')
        type(build).all_objects.filter(pk=build.pk).update(dataset_revision=revision.pk, status='waiting')
        self.assertEqual([item['kind'] for item in self.shown(revision)['needed']], ['build'])
        self.confirm(revision, 400, models_stay=True)
        type(build).all_objects.filter(pk=build.pk).update(status='completed')
        self.assertEqual([item['kind'] for item in self.shown(revision)['learned']], ['build'])
        self.confirm(revision, models_stay=True)
        self.assertIsNone(type(build).all_objects.get(pk=build.pk).dataset_revision)

    def test_a_model_that_checks_its_text_collection_at_each_load_keeps_it(self):
        revision = self.dataset('mine')
        run = self.training(revision, output=self.base)
        TrainingRun.all_objects.filter(pk=run.pk).update(recipe_type='continued_pretraining')
        self.assertEqual(self.shown(revision)['needed'][0]['kind'], 'training')

    def test_training_that_is_going_on_keeps_its_data(self):
        revision = self.dataset('mine')
        self.training(revision, status='running')
        self.assertEqual(self.shown(revision)['needed'][0]['kind'], 'training')
        self.confirm(revision, 400, models_stay=True)
        self.assertEqual(Dataset.all_objects.count(), 1)

    def test_a_training_that_began_after_the_list_was_shown_is_noticed(self):
        revision = self.dataset('mine')
        digest = self.shown(revision)['digest']
        self.training(revision)
        response = self.client.post(self.url(revision) + 'deletion/', {'digest': digest, 'models_stay': True}, format='json')
        self.assertEqual((response.status_code, response.json()['changed']), (409, True))

    def test_viewers_and_other_projects_cannot(self):
        revision = self.dataset('mine')
        with mock.patch('modelanvil.identity.auth.role_at_least', return_value=False):
            self.assertEqual(self.client.post(self.url(revision) + 'deletion/', {'digest': ''}, format='json').status_code, 403)
        reset_context()
        Dataset.all_objects.update(project=Project.all_objects.create(tenant_id=self.tenant.pk, team=self.project.team, slug='other', name='Other'))
        self.shown(revision, 404)


@tag('postgresql')
class ProjectTests(LeftoverCase):
    def setUp(self):
        super().setUp()
        self.other = Project.all_objects.create(tenant_id=self.tenant.pk, team=self.project.team, slug='other', name='Other')
        self.owner = self.client_as(Role.OWNER)

    def client_as(self, role):
        """Without a project, like the app asks about a project that may be gone."""
        secret, hashed = generate_api_key()
        ApiKey.objects.create(tenant=self.tenant, name=str(role), secret_hash=hashed, role=role)
        client = type(self.client)()
        client.credentials(HTTP_AUTHORIZATION=f'Bearer {secret}')
        return client

    def url(self, project=None):
        return f'/api/v1/projects/{(project or self.project).pk}/deletion/'

    def shown(self, client=None, code=200):
        response = (client or self.owner).get(self.url())
        self.assertEqual(response.status_code, code, response.content)
        reset_context()
        return response.json()

    def confirm(self, code=202, **answer):
        response = self.owner.post(self.url(), {'digest': self.shown()['digest'], 'name': self.project.name, **answer}, format='json')
        self.assertEqual(response.status_code, code, response.content)
        reset_context()
        return response.json()

    def fill(self):
        """A bit of everything, each with the word that is searched for afterwards."""
        self.made()
        chat = self.chat()
        self.compare(chat, review_campaign=self.campaign())
        ChatExample.all_objects.create(tenant_id=self.tenant.pk, project=self.project, messages=TURNS, conversation=chat)
        CapturedExchange.all_objects.create(tenant_id=self.tenant.pk, project=self.project, model_ref='x', messages=TURNS, reply=MARKER)
        FailureReport.all_objects.create(tenant_id=self.tenant.pk, project=self.project, deployment_name='sorter', messages=TURNS, reply=MARKER, expires_at=timezone.now())
        LiveChange.objects.create(tenant_id=self.tenant.pk, project_id=self.project.pk)
        IdempotencyKey.all_objects.create(tenant_id=self.tenant.pk, principal='p', http_method='POST', path='/x', key='k', request_hash='h',
                                          response_body={'id': str(chat.conversation_id), 'title': MARKER})
        self.file('uploads/one/notes.txt')

    def test_nothing_of_it_is_left_and_the_other_project_is_unchanged(self):
        mine, self.project = self.project, self.other
        self.dataset('theirs')
        theirs = self.files()
        before = self.snapshot(self.other)
        self.project = mine
        self.fill()
        key = ApiKey.objects.create(tenant=self.tenant, project=self.project, name='of the project', secret_hash='x', role=Role.ENGINEER)
        self.assertEqual(self.confirm()['state'], 'done')
        self.assertFalse(Project.all_objects.filter(pk=self.project.pk).exists())
        self.assertFalse(ApiKey.objects.filter(pk=key.pk).exists())
        self.assertEqual(self.files(), theirs)
        self.assertEqual({name for name in self.leftovers([MARKER]) if '.json' not in name}, set())
        self.assertEqual(self.snapshot(self.other), before)
        event = AuditEvent.all_objects.get(action='project.delete')
        self.assertNotIn(MARKER, repr(event.input_snapshot))
        self.assertEqual(event.input_snapshot['builds'], 1)

    def snapshot(self, project):
        from django.apps import apps
        found = {}
        for table in apps.get_models():
            names = {item.name for item in table._meta.concrete_fields}
            if 'project' in names:
                found[table._meta.label] = list(table._base_manager.filter(project=project).order_by('pk').values())
        return found

    def test_the_list_names_every_kind_and_what_apps_lose(self):
        self.fill()
        ModelDeployment.all_objects.create(tenant_id=self.tenant.pk, project=self.project, name='sorter', model_version=self.base)
        shown = self.shown()
        self.assertEqual((shown['name'], shown['live'], shown['needed'], shown['only_one']), (self.project.name, ['sorter'], [], False))
        self.assertLessEqual({'builds', 'datasets', 'conversations', 'examples', 'captured', 'failures', 'labels', 'models'}, {item['kind'] for item in shown['kinds']})
        self.assertGreater(shown['files'], 3)

    def test_every_table_is_deleted_before_what_it_protects(self):
        from django.apps import apps
        from django.db import models
        place = {label: index for index, label in enumerate(deletion.order())}
        for table in apps.get_models():
            for item in table._meta.concrete_fields:
                label, target = table._meta.label, item.is_relation and item.related_model._meta.label
                if target and target != label and item.remote_field.on_delete is not models.SET_NULL and item.name not in deletion.LET_GO.get(label, ()):
                    self.assertLess(place[label], place[target], item)

    def test_it_asks_for_the_name(self):
        self.confirm(400, name='something else')
        self.confirm(400, name='')
        self.assertTrue(Project.all_objects.filter(pk=self.project.pk).exists())

    def test_something_another_project_uses_is_in_the_way(self):
        ModelDeployment.all_objects.create(tenant_id=self.tenant.pk, project=self.other, name='their-app', model_version=self.base)
        self.assertEqual(self.shown()['needed'], [{'kind': 'deployment', 'name': 'their-app', 'project': 'Other'}])
        self.confirm(400)

    def test_a_training_in_another_project_that_names_a_file_here_is_in_the_way(self):
        file = self.file('uploads/one/notes.txt')
        mine, self.project = self.project, self.other
        tokenizer = TokenizerVersion.all_objects.create(tenant_id=self.tenant.pk, project=self.other, name='theirs')
        TrainingRun.all_objects.filter(pk=self.training(None).pk).update(tokenizer_version=tokenizer, base_model_version=None, hyperparameters={'file': str(file.artifact_id)})
        self.project = mine
        self.assertEqual([item['kind'] for item in self.shown()['needed']], ['training'])

    def test_sharing_alone_is_not_in_the_way(self):
        ProjectGrant.all_objects.create(tenant_id=self.tenant.pk, project=self.project, granted_to_project=self.other, resource_type='all')
        self.assertEqual(self.confirm()['state'], 'done')
        self.assertEqual(ProjectGrant.all_objects.count(), 0)

    def test_the_last_project_stays(self):
        self.other.delete()
        self.assertTrue(self.shown()['only_one'])
        self.confirm(400)

    def test_only_an_owner(self):
        self.shown(self.client_as(Role.ADMIN), 403)
        self.assertEqual(self.client_as(Role.ADMIN).post(self.url(), {'digest': '', 'name': self.project.name}, format='json').status_code, 403)
        reset_context()
        self.assertEqual(self.owner.delete(f'/api/v1/projects/{self.project.pk}/').status_code, 409)
        self.assertTrue(Project.all_objects.filter(pk=self.project.pk).exists())

    def test_running_work_is_stopped_and_waited_for(self):
        pool = WorkerPool.all_objects.create(tenant_id=self.tenant.pk, name='pool', queue_name='pool')
        waiting, running = (Job.all_objects.create(tenant_id=self.tenant.pk, project=self.project, name=name, pool=pool, status=name) for name in ('queued', 'running'))
        self.assertEqual(self.confirm()['state'], 'stopping')
        waiting.refresh_from_db(); running.refresh_from_db()
        self.assertEqual((waiting.status, running.status, running.desired_action), ('cancelled', 'running', 'cancel'))
        Job.all_objects.filter(pk=running.pk).update(status='cancelled')
        Deletion.all_objects.update(next_at='2020-01-01T00:00Z')
        deletion.run_open()  # what the clean-up service does, with nobody watching
        self.assertFalse(Project.all_objects.filter(pk=self.project.pk).exists())

    def test_a_stop_while_files_go_is_carried_on(self):
        self.fill()
        with mock.patch.object(LocalArtifactStorage, 'delete', side_effect=OSError(MARKER)):
            found = self.confirm()
        self.assertEqual((found['state'], found['error']), ('files', True))
        Deletion.all_objects.update(next_at='2020-01-01T00:00Z')
        cleanup.run_due()
        self.clean()
