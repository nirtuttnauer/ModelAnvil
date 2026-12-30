"""Starting a training run without the web API: the service itself refuses, records and queues."""
from django.test import TestCase
from rest_framework.exceptions import PermissionDenied, ValidationError

from modelanvil.core.models import AuditEvent
from modelanvil.core.tenancy import reset_context, set_active_project, set_active_tenant
from modelanvil.identity.callers import Caller
from modelanvil.identity.models import ApiKey, Project, Role, Team, Tenant, generate_api_key
from modelanvil.runners.models import Model, ModelVersion, TokenizerVersion, TrainingRun
from modelanvil.runners.training.launch import launch


class LaunchTests(TestCase):
    def setUp(self):
        self.tenant = Tenant.objects.create(slug='launch-org', name='Launch Org')
        team = Team.objects.create(tenant_id=self.tenant.pk, slug='launch', name='Launch')
        self.project = Project.objects.create(tenant_id=self.tenant.pk, team=team, slug='mine', name='Mine')
        self.other = Project.objects.create(tenant_id=self.tenant.pk, team=team, slug='other', name='Other')
        self.key = ApiKey.objects.create(tenant=self.tenant, name='key', secret_hash=generate_api_key()[1], role=Role.ENGINEER)
        self.addCleanup(reset_context)
        set_active_tenant(self.tenant.tenant_id)
        set_active_project(self.project.pk)

    def caller(self, role=Role.ENGINEER):
        return Caller(kind='api_key', id=self.key.pk, role=role)

    def choices(self, project=None, **extra):
        project = project or self.project
        tokenizer = TokenizerVersion.objects.create(tenant_id=self.tenant.tenant_id, name=f'tok {project.slug}', vocabulary_size=1000)
        model = Model.objects.create(tenant_id=self.tenant.tenant_id, project=project, name='base', intended_tasks=['chat'])
        version = ModelVersion.objects.create(tenant_id=self.tenant.tenant_id, project=project, model=model, revision_no=1,
            architecture_ref='transformer', tokenizer=tokenizer, state=ModelVersion.State.QUALIFIED)
        return {'execution_mode': 'simulation', 'recipe_type': 'lora_adapter', 'base_model_version': version,
                'tokenizer_version': tokenizer, 'total_steps': 5, **extra}

    def assert_nothing_started(self):
        self.assertFalse(TrainingRun.all_objects.exists())
        self.assertFalse(AuditEvent.objects.filter(action='training.launch').exists())

    def test_a_launch_belongs_to_the_active_project_and_names_who_asked(self):
        run = launch(self.caller(), **self.choices())
        self.assertEqual((run.tenant_id, run.project_id, run.total_steps), (self.tenant.tenant_id, self.project.pk, 5))
        event = AuditEvent.objects.get(action='training.launch')
        self.assertEqual((event.resource_id, event.actor_id), (run.run_id, self.key.pk))

    def test_a_viewer_cannot_launch(self):
        with self.assertRaises(PermissionDenied):
            launch(self.caller(Role.VIEWER), **self.choices())
        self.assert_nothing_started()

    def test_a_caller_without_a_role_cannot_launch(self):
        with self.assertRaises(PermissionDenied):
            launch(self.caller(None), **self.choices())
        self.assert_nothing_started()

    def test_a_model_of_another_project_is_refused(self):
        with self.assertRaises(ValidationError) as refused:
            launch(self.caller(), **self.choices(self.other))
        self.assertIn('base_model_version', refused.exception.detail)
        self.assert_nothing_started()

    def test_choices_that_cannot_train_together_are_refused(self):
        with self.assertRaises(ValidationError) as refused:
            launch(self.caller(), **self.choices(recipe_type='qlora_adapter'))
        self.assertIn('execution_mode', refused.exception.detail)
        self.assert_nothing_started()

    def test_real_training_needs_an_approved_check(self):
        with self.assertRaises(ValidationError) as refused:
            launch(self.caller(), **self.choices(execution_mode='worker'))
        self.assertIn('preflight', refused.exception.detail)
        self.assert_nothing_started()
