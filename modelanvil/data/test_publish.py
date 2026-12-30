"""Publishing data without the web API: the service itself refuses, publishes and records."""
import hashlib
import io
import json
import tempfile
from unittest.mock import patch

from django.conf import settings
from django.test import TestCase, override_settings
from rest_framework.exceptions import PermissionDenied

from modelanvil.artifacts.models import Artifact, Dataset, DatasetRevision
from modelanvil.artifacts.storage import artifact_storage_backend, upload_staged_artifact
from modelanvil.core.models import AuditEvent
from modelanvil.core.tenancy import reset_context, set_active_project, set_active_tenant
from modelanvil.data import mixing, publish
from modelanvil.data.prepared import prepared_manifest
from modelanvil.identity.callers import Caller
from modelanvil.identity.models import ApiKey, Project, Role, Team, Tenant, generate_api_key


class PublishTests(TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        storage = override_settings(MODELANVIL={**settings.MODELANVIL, 'artifact_backend': 'filesystem', 'artifact_root': root.name})
        storage.enable()
        self.addCleanup(storage.disable)
        self.tenant = Tenant.objects.create(slug='data-org', name='Data Org')
        team = Team.objects.create(tenant_id=self.tenant.pk, slug='data', name='Data')
        self.project = Project.objects.create(tenant_id=self.tenant.pk, team=team, slug='mine', name='Mine')
        self.other = Project.objects.create(tenant_id=self.tenant.pk, team=team, slug='other', name='Other')
        self.key = ApiKey.objects.create(tenant=self.tenant, name='key', secret_hash=generate_api_key()[1], role=Role.ENGINEER)
        self.addCleanup(reset_context)
        set_active_tenant(self.tenant.pk)
        set_active_project(self.project.pk)

    def caller(self, role=Role.ENGINEER):
        return Caller(kind='api_key', id=self.key.pk, role=role)

    def dataset(self, name='Mail', project=None):
        return Dataset.all_objects.create(tenant_id=self.tenant.pk, project=project or self.project, name=name)

    def file(self, topic='mail', project=None, uploaded=True):
        raw = b''.join(json.dumps({'prompt': f'{topic} question {n}', 'response': f'{topic} answer {n}'}).encode() + b'\n' for n in range(8))
        artifact = Artifact.all_objects.create(tenant_id=self.tenant.pk, project=project or self.project, storage_location_id='local',
            object_key=f'inputs/{topic}.jsonl', sha256=hashlib.sha256(raw).hexdigest(), byte_size=len(raw), media_type='application/x-ndjson')
        if uploaded:
            upload_staged_artifact(artifact, io.BytesIO(raw), backend=artifact_storage_backend())
        return artifact

    def publish(self, dataset, file, caller=None):
        return publish.publish_file(caller or self.caller(), dataset, file.artifact_id, source_format='training',
                                    validation_percent=0, test_percent=0)

    def refused(self, error, work):
        with self.assertRaises(error):
            work()
        self.assertFalse(DatasetRevision.all_objects.filter(state='published').exists())
        self.assertFalse(AuditEvent.all_objects.filter(action='dataset.publish').exists())

    def test_a_file_becomes_a_version_and_the_event_holds_no_text(self):
        dataset, file = self.dataset(), self.file()
        revision = self.publish(dataset, file)
        event = AuditEvent.all_objects.get(action='dataset.publish')
        self.assertEqual((event.resource_id, event.actor_id, event.project_id), (revision.revision_id, self.key.pk, self.project.pk))
        self.assertEqual(event.input_snapshot, {'dataset': str(dataset.dataset_id), 'version': 1, 'rows': 8, 'file': str(file.artifact_id)})

    def test_only_an_engineer_publishes(self):
        dataset, file = self.dataset(), self.file()
        for role in (Role.VIEWER, None):
            self.refused(PermissionDenied, lambda role=role: self.publish(dataset, file, self.caller(role)))

    def test_another_projects_data_is_not_found(self):
        self.refused(publish.NotFound, lambda: self.publish(self.dataset(), self.file(project=self.other)))
        self.refused(publish.NotFound, lambda: self.publish(self.dataset('Theirs', self.other), self.file('ours')))

    def test_a_file_without_its_bytes_is_refused(self):
        self.refused(publish.NotUploaded, lambda: self.publish(self.dataset(), self.file(uploaded=False)))

    def test_nothing_is_published_when_the_event_cannot_be_saved(self):
        dataset, file = self.dataset(), self.file()
        with patch('modelanvil.data.publish.record_audit', side_effect=RuntimeError('disk full')):
            self.refused(RuntimeError, lambda: self.publish(dataset, file))

    def test_a_mixture_names_its_sources(self):
        sources = [self.publish(self.dataset(topic), self.file(topic)) for topic in ('mail', 'chat')]
        prepared, _ = mixing.build_mixture([{'label': str(s.revision_id), 'name': s.dataset.name, 'weight': 1, 'prepared': prepared_manifest(s),
                                             'manifest_sha256': s.manifest_digest} for s in sources])
        with self.assertRaises(PermissionDenied):
            publish.publish_mixture(self.caller(Role.VIEWER), name='Both', sources=sources, prepared=prepared)
        mixed = publish.publish_mixture(self.caller(), name='Both', sources=sources, prepared=prepared)
        event = AuditEvent.all_objects.get(action='dataset.publish', resource_id=mixed.revision_id)
        self.assertEqual(event.input_snapshot['mixed_from'], [str(s.revision_id) for s in sources])

    def test_a_draft_is_published_once(self):
        draft = DatasetRevision.all_objects.create(tenant_id=self.tenant.pk, project=self.project, dataset=self.dataset(), revision_no=1,
                                                      manifest_digest='a' * 64, recipe_digest='b' * 64)
        seen_before = DatasetRevision.all_objects.get(pk=draft.pk)  # a second click that read the draft before the first one finished
        publish.publish_draft(self.caller(), draft)
        with self.assertRaises(ValueError):
            publish.publish_draft(self.caller(), seen_before)
        self.assertEqual(AuditEvent.all_objects.filter(action='dataset.publish').count(), 1)
