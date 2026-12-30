"""Making a model live without the web API: the service itself refuses, serves and records."""
from unittest.mock import patch

from django.test import TestCase
from rest_framework.exceptions import PermissionDenied

from modelanvil.core.models import AuditEvent
from modelanvil.core.tenancy import reset_context, set_active_project, set_active_tenant
from modelanvil.identity.callers import Caller
from modelanvil.identity.models import ApiKey, Project, Role, Team, Tenant, generate_api_key
from modelanvil.runners.go_live import NotLive, go_back, go_live
from modelanvil.runners.models import Model, ModelDeployment, ModelVersion, TokenizerVersion


def chat(**more):
    return patch('modelanvil.runners.capabilities.model_capabilities', return_value={'chat': {'eligible': True, 'reason': '', **more}})


class GoLiveTests(TestCase):
    def setUp(self):
        self.tenant = Tenant.objects.create(slug='live-org', name='Live Org')
        team = Team.objects.create(tenant_id=self.tenant.pk, slug='live', name='Live')
        self.project = Project.objects.create(tenant_id=self.tenant.pk, team=team, slug='mine', name='Mine')
        self.other = Project.objects.create(tenant_id=self.tenant.pk, team=team, slug='other', name='Other')
        self.key = ApiKey.objects.create(tenant=self.tenant, name='key', secret_hash=generate_api_key()[1], role=Role.ENGINEER)
        self.addCleanup(reset_context)
        set_active_tenant(self.tenant.tenant_id)
        set_active_project(self.project.pk)
        self.tokenizer = TokenizerVersion.objects.create(tenant_id=self.tenant.tenant_id, name='tok', vocabulary_size=1000)

    def version(self, project=None, number=1):
        project = project or self.project
        model, _ = Model.objects.get_or_create(tenant_id=self.tenant.tenant_id, project=project, name='bot', defaults={'intended_tasks': ['chat']})
        return ModelVersion.objects.create(tenant_id=self.tenant.tenant_id, project=project, model=model, revision_no=number,
            architecture_ref='transformer', tokenizer=self.tokenizer, state=ModelVersion.State.QUALIFIED)

    def caller(self, role=Role.ENGINEER, **more):
        return Caller(kind='api_key', id=self.key.pk, role=role, **more)

    def refused(self, error, version, caller=None, **settings):
        with self.assertRaises(error) as caught:
            go_live(caller or self.caller(), project=self.project, name='bot', version=version, **settings)
        self.assertFalse(ModelDeployment.all_objects.exists())
        self.assertFalse(AuditEvent.all_objects.filter(action='deployment.deploy').exists())
        return caught.exception

    def test_it_serves_and_records_then_goes_back_and_records(self):
        first, second = self.version(), self.version(number=2)
        with chat():
            item, created = go_live(self.caller(), project=self.project, name='bot', version=first)
            again, created_again = go_live(self.caller(), project=self.project, name='bot', version=second, record={'outcome': 'better'})
        self.assertEqual((created, created_again, again.pk, again.model_version), (True, False, item.pk, second))
        events = AuditEvent.all_objects.filter(action='deployment.deploy').order_by('pk')
        self.assertEqual([(e.resource_id, e.actor_id, e.input_snapshot['model_version']) for e in events],
                         [(item.deployment_id, self.key.pk, str(v.model_version_id)) for v in (first, second)])
        self.assertEqual(events[1].input_snapshot['outcome'], 'better')
        go_back(self.caller(), again)
        self.assertEqual(ModelDeployment.all_objects.get().model_version, first)
        self.assertEqual(AuditEvent.all_objects.get(action='deployment.rollback').input_snapshot, {'model_version': str(first.model_version_id)})

    def test_only_an_engineer_changes_what_is_live(self):
        version = self.version()
        with chat():
            for role in (Role.VIEWER, None):
                self.refused(PermissionDenied, version, self.caller(role))
            item, _ = go_live(self.caller(), project=self.project, name='bot', version=version)
        with self.assertRaises(PermissionDenied):
            go_back(self.caller(Role.VIEWER), item)

    def test_a_model_of_another_project_is_refused(self):
        with chat():
            self.assertEqual(self.refused(NotLive, self.version(self.other)).field, 'model_version')

    def test_a_model_that_cannot_answer_is_refused(self):
        with chat(eligible=False, reason='No weights.'):
            self.assertIn('No weights.', str(self.refused(NotLive, self.version())))
        with chat(format='cpu-reference'):
            self.assertEqual(self.refused(NotLive, self.version(number=2), system_prompt='Be kind').field, 'system_prompt')

    def test_an_agent_does_not_choose_a_next_version(self):
        with chat(), patch('modelanvil.builds.homes.is_next_version', return_value=True):
            self.assertIn('a person chooses', str(self.refused(NotLive, self.version(), self.caller(agent=True))))
            go_live(self.caller(), project=self.project, name='bot', version=self.version(number=2))

    def test_nothing_goes_live_when_the_event_cannot_be_saved(self):
        with chat(), patch('modelanvil.runners.go_live.record_audit', side_effect=RuntimeError('disk full')):
            self.refused(RuntimeError, self.version())
