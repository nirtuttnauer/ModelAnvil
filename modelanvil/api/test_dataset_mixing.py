import hashlib
import io
import json

from django.test import TestCase
from rest_framework.test import APIClient

from modelanvil.artifacts.models import Artifact, Dataset, DatasetRevision, LineageEdge
from modelanvil.data.test_mixing import manifest
from modelanvil.identity.models import ApiKey, Membership, Project, Role, Team, Tenant, User, generate_api_key
from modelanvil.runners.model_catalog import _store


class DatasetMixingApiTests(TestCase):
    url = '/api/v1/dataset-revisions/mix/'

    def setUp(self):
        self.tenant = Tenant.objects.create(slug='mix-org', name='Mix Org')
        team = Team.all_objects.create(tenant_id=self.tenant.pk, name='Team', slug='team')
        self.project = Project.all_objects.create(tenant_id=self.tenant.pk, team=team, name='Mix project', slug='mix')
        user = User.objects.create_user(email='admin@mix.test', password='testpassword123')
        Membership.objects.create(tenant=self.tenant, user=user, role=Role.ADMIN)
        secret, secret_hash = generate_api_key()
        ApiKey.objects.create(tenant=self.tenant, name='key', secret_hash=secret_hash, role=Role.ADMIN)
        self.client = APIClient()
        self.client.credentials(HTTP_AUTHORIZATION=f'Bearer {secret}', HTTP_X_PROJECT_ID=str(self.project.pk))
        self.task = self.revision('Support', manifest([f'task {i}' for i in range(40)], held=['task v', 'task t']))
        self.general = self.revision('General chat', manifest([f'general {i}' for i in range(100)], held=['general v']))

    def revision(self, name, prepared):
        raw = json.dumps(prepared).encode()
        ref = _store(io.BytesIO(raw), tenant=self.tenant.tenant_id, project=self.project.pk, name='prepared.json',
                     media_type='application/json', metadata={'kind': 'prepared_dataset'})
        artifact = Artifact.all_objects.get(artifact_id=ref['artifact_id'])
        dataset = Dataset.all_objects.create(tenant_id=self.tenant.tenant_id, project=self.project, name=name)
        return DatasetRevision.all_objects.create(tenant_id=self.tenant.tenant_id, project=self.project, dataset=dataset, revision_no=1,
            manifest_digest=hashlib.sha256(raw).hexdigest(), manifest_artifact=artifact, row_count=len(prepared['rows']),
            state=DatasetRevision.State.PUBLISHED)

    def body(self, **extra):
        return {'components': [{'dataset_revision': self.task.pk, 'weight': 3}, {'dataset_revision': self.general.pk, 'weight': 1}],
                'total_train': 40, **extra}

    def test_preview_reports_shares_without_publishing(self):
        response = self.client.post(self.url, self.body(), format='json')
        self.assertEqual(response.status_code, 200, response.content)
        report = response.json()['report']
        self.assertEqual(report['train_rows'], 40)
        self.assertEqual([s['used'] for s in report['sources']], [30, 10])
        self.assertEqual(report['validation_rows'] + report['test_rows'], 3)
        self.assertEqual(len(response.json()['preview']), 6)
        self.assertEqual(Dataset.all_objects.count(), 2)

    def test_confirm_publishes_an_inspectable_revision_with_lineage(self):
        response = self.client.post(self.url, self.body(name='Support + general', confirm=True, curriculum='short_to_long'), format='json')
        self.assertEqual(response.status_code, 201, response.content)
        revision = DatasetRevision.all_objects.get(pk=response.json()['revision']['id'])
        self.assertEqual(revision.state, 'published')
        self.assertEqual(revision.metadata['split_counts']['train'], 40)
        self.assertEqual(revision.metadata['recipe']['curriculum'], 'short_to_long')
        self.assertEqual(LineageEdge.all_objects.filter(child_artifact=revision.manifest_artifact, relation='mixture_component').count(), 2)
        inspected = self.client.get(f'/api/v1/dataset-revisions/{revision.revision_id}/inspect/')
        self.assertEqual(inspected.status_code, 200, inspected.content)

    def test_rejects_single_component_and_unknown_fields(self):
        self.assertEqual(self.client.post(self.url, {'components': [{'dataset_revision': self.task.pk, 'weight': 1}]}, format='json').status_code, 400)
        self.assertEqual(self.client.post(self.url, self.body(surprise=True), format='json').status_code, 400)
        self.assertEqual(self.client.post(self.url, self.body(curriculum='random'), format='json').status_code, 400)

    def test_other_tenants_revision_is_invisible(self):
        other = Tenant.objects.create(slug='other-mix', name='Other')
        dataset = Dataset.all_objects.create(tenant_id=other.tenant_id, name='secret')
        hidden = DatasetRevision.all_objects.create(tenant_id=other.tenant_id, dataset=dataset, revision_no=1, manifest_digest='a' * 64, state='published')
        body = {'components': [{'dataset_revision': self.task.pk, 'weight': 1}, {'dataset_revision': hidden.pk, 'weight': 1}]}
        self.assertEqual(self.client.post(self.url, body, format='json').status_code, 400)
