"""The name people see for a trained model: its owner's name and the version, the same in every answer."""
import uuid
from datetime import timedelta

from django.db import connection
from django.test.utils import CaptureQueriesContext

from django.utils import timezone

from modelanvil.builds import names
from modelanvil.builds.models import BuiltModel
from modelanvil.builds.test_homes import HomesCase
from modelanvil.core.tenancy import reset_context, set_active_project, set_active_tenant
from modelanvil.runners import canary, model_memory, passport
from modelanvil.runners.models import EvaluationRun, EvaluationSuite, EvaluationSuiteVersion, FailureReport, Model
from modelanvil.runners.training import run_report

TECHNICAL = 'smollm2-gpu-sft-a83fc687-c592-44bf-a7ff-dc114baa4773'


class NamesTests(HomesCase):
    def version(self, label=None, *, name='support-sorter', **extra):
        """(model version, its run, the build that made it)."""
        label = label or (TECHNICAL if not Model.all_objects.filter(name=TECHNICAL).exists() else f'smollm2-gpu-sft-{uuid.uuid4()}')
        trained, run = self.trained(label)
        return trained, run, self.build(name=name, output_version=trained, training_run=str(run.run_id), **extra)

    def get(self, path):
        response = self.client.get(f'/api/v1/{path}')
        self.assertEqual(response.status_code, 200, response.content)
        reset_context()
        return response.json()

    def rename(self, build, name):
        response = self.client.patch(f'/api/v1/built-models/{build.model.model_id}/', {'name': name}, format='json')
        self.assertEqual(response.status_code, 200, response.content)
        reset_context()

    def test_a_built_model_has_its_owners_name_and_a_plain_run_keeps_the_technical_one(self):
        first, _, build = self.version()
        second, _, _ = self.version(model=build.model)
        plain, _ = self.trained('my-own-run')
        self.assertEqual([names.display_name(one) for one in (first, second, plain)],
                         ['support-sorter, version 1', 'support-sorter, version 2', 'my-own-run'])
        self.assertIsNone(names.built(plain))
        self.assertEqual(names.display_name(None), '')

    def test_two_models_with_one_name_also_say_when_they_were_made(self):
        first, _, _ = self.version()
        self.assertIsNone(names.built(first)['made_at'])
        second, _, build = self.version(name='support-sorter')
        first = type(first).all_objects.get(pk=first.pk)
        self.assertTrue(names.built(first)['made_at'] and names.built(second)['made_at'])
        self.assertIn(f"version 1, made {build.created_at:%Y-%m-%d %H:%M} UTC", names.display_name(second))

    def test_models_evaluations_reports_deployments_and_the_inbox_say_the_same(self):
        trained, run, build = self.version()
        base, _ = self.trained('SmolLM2-135M')
        ids = {'tenant_id': self.tenant.pk, 'project': self.project}
        suite = EvaluationSuiteVersion.all_objects.create(**ids, suite=EvaluationSuite.all_objects.create(**ids, name='t'), revision_no=1, cases_count=1)
        EvaluationRun.all_objects.create(**ids, suite_version=suite, candidate_model_version=trained, baseline_model_version=base, status='completed')
        live = self.deploy(trained, 'support-sorter')
        FailureReport.all_objects.create(**ids, deployment=live, deployment_name=live.name, model_version=trained, model_name=TECHNICAL,
                                         source='app', reason='wrong', messages=[{'role': 'user', 'content': 'Hi'}], reply='bugs',
                                         expires_at=timezone.now() + timedelta(days=5))
        for name in ('support-sorter', 'Ticket sorter'):
            self.rename(build, name)
            shown, built = f'{name}, version 1', {'name': name, 'version': 1, 'made_at': None}
            row = next(one for one in self.get('model-versions/')['results'] if one['model_version_id'] == str(trained.model_version_id))
            self.assertEqual((row['model_name'], row['display_name'], row['built_version']), (TECHNICAL, shown, built))
            row = self.get('evaluation-runs/')['results'][0]
            self.assertEqual((row['candidate_name'], row['candidate_display_name'], row['candidate_built_version']), (TECHNICAL, shown, built))
            self.assertEqual((row['baseline_display_name'], row['baseline_built_version']), ('SmolLM2-135M', None))
            row = self.get('failures/')['results'][0]
            self.assertEqual((row['deployment_name'], row['display_name'], row['built_version']), ('support-sorter', shown, built))
            row = self.get('deployments/')['results'][0]
            self.assertEqual((row['name'], row['model_name'], row['display_name'], row['built_version']), ('support-sorter', TECHNICAL, shown, built))
            self.assertEqual((row['history'][0]['model_name'], row['history'][0]['built_version']), (TECHNICAL, built))
            set_active_tenant(self.tenant.pk)
            set_active_project(self.project.pk)
            report = run_report.report(type(run).all_objects.get(pk=run.pk), [])
            self.assertEqual((report['output_model']['name'], report['output_model']['display_name']), (TECHNICAL, shown))
            self.assertEqual(report['evaluation']['candidate_display_name'], shown)
            reset_context()

    def test_a_canary_and_the_record_of_a_live_model_carry_the_name(self):
        first, _, build = self.version()
        second, _, _ = self.version(model=build.model)
        live = self.deploy(first, 'support-sorter')
        from modelanvil.runners.models import DeploymentCanary, ModelMemoryEntry
        trial = DeploymentCanary.all_objects.create(tenant_id=self.tenant.pk, project=self.project, deployment=live, candidate_version=second,
                                                    percent=10, min_requests=5, minutes=5, candidate_label='x')
        self.assertEqual(canary.as_json(trial)['built_version']['version'], 2)
        ModelMemoryEntry.all_objects.create(tenant_id=self.tenant.pk, project=self.project, deployment=live, sequence=1, model_version=first,
                                            version_uuid=first.model_version_id, model_name=TECHNICAL, revision_no=1, how='deploy')
        self.assertEqual(model_memory.summary(live)['entries'][0]['built_version']['version'], 1)

    def test_a_rename_leaves_the_deployment_and_a_signed_passport_alone(self):
        trained, run, build = self.version()
        live = self.deploy(trained, 'support-sorter')
        run.refresh_from_db()
        card = passport.build(run)
        self.assertEqual((card['model']['name'], card['model']['display_name']), (TECHNICAL, 'support-sorter, version 1'))
        self.assertEqual(card['lineage'][0]['display_name'], 'support-sorter, version 1')
        text = passport.markdown(card)
        self.assertIn('# support-sorter, version 1\n', text)
        self.assertIn(f'Technical name: `{TECHNICAL}`, version 1.', text)
        self.rename(build, 'Ticket sorter')
        self.assertTrue(passport.verify(card)['valid'])
        live.refresh_from_db()
        self.assertEqual((live.name, live.model_version_id), ('support-sorter', trained.pk))
        trained.model.refresh_from_db()
        self.assertEqual(trained.model.name, TECHNICAL)
        self.assertEqual(BuiltModel.all_objects.get().app_name, 'support-sorter')

    def test_a_passport_from_before_these_names_still_reads_and_verifies(self):
        _, run, _ = self.version()
        card = passport.build(run)
        body = {key: value for key, value in card.items() if key not in ('digest', 'signature')}
        body['model'] = {key: value for key, value in body['model'].items() if key != 'display_name'}
        old = passport.sign(body)
        self.assertTrue(passport.verify(old)['valid'])
        self.assertIn(f'# {TECHNICAL} · version 1', passport.markdown(old))

    def test_a_longer_list_of_models_takes_no_more_queries(self):
        def queries(path):
            self.get(path)
            with CaptureQueriesContext(connection) as seen:
                self.get(path)
            return [q['sql'] for q in seen.captured_queries if 'builds_' in q['sql']]
        self.version()
        live = self.deploy(self.version()[0], 'one')
        few = {path: len(queries(path)) for path in ('model-versions/', 'deployments/')}
        for number in range(6):
            self.deploy(self.version()[0], 'one')
            self.deploy(self.version()[0], f'more-{number}')
        self.assertEqual({path: len(queries(path)) for path in few}, few)
        self.assertTrue(all(0 < count <= 2 for count in few.values()), (few, live.name))
