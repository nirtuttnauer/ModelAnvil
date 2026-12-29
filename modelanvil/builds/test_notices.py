"""Notices: one for each build that ends or waits for someone, with nothing private in it, and only in the desktop app."""
import importlib
import json
import tempfile
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

from django.apps import apps
from django.db import DatabaseError
from django.test import SimpleTestCase, TestCase, override_settings
from django.utils import timezone
from rest_framework.test import APIClient

from modelanvil.builds import notices, pipeline, progress, verdicts
from modelanvil.builds.models import STEPS, ModelBuild
from modelanvil.core.tenancy import reset_context
from modelanvil.identity.models import ApiKey, Project, Role, Team, Tenant, generate_api_key

SECRET = 'my-secret-label'


class NoticeTests(TestCase):
    def setUp(self):
        reset_context()
        home = tempfile.TemporaryDirectory()
        self.addCleanup(home.cleanup)
        self.home = Path(home.name)
        settings = override_settings(MODELANVIL_HOME=self.home, MODELANVIL_DESKTOP=True)
        settings.enable()
        self.addCleanup(settings.disable)
        self.tenant = Tenant.objects.create(name='Notices', slug='notices')
        team = Team.all_objects.create(tenant_id=self.tenant.pk, name='Notices', slug='notices')
        self.project = Project.all_objects.create(tenant_id=self.tenant.pk, team=team, name='Notices', slug='notices')

    def build(self, status='running', step='write', **fields):
        return ModelBuild.all_objects.create(
            tenant_id=self.tenant.pk, project=self.project, name='support-tickets', spec={'labels': [SECRET]}, status=status, step=step,
            steps=[{'id': s, 'state': 'pending', 'note': '', 'started_at': None, 'finished_at': None} for s in STEPS],
            finished_at=timezone.now() if status in ('completed', 'failed', 'cancelled') else None, **fields)

    def waiting(self):
        """The notices the shell would show now; reading them takes them away, as the shell does."""
        found = []
        for path in sorted((self.home / 'notices').glob('build-*.json')):
            found.append(json.loads(path.read_text(encoding='utf-8')))
            path.unlink()
        return found

    def test_each_state_that_needs_someone_is_announced_once(self):
        cases = [
            (self.build('waiting', 'approve'), 'Waiting for you: check the blind test so it can train.'),
            (self.build('failed', 'train', error=f'The label {SECRET} has no examples.'), f'Stopped at "{pipeline.KINDS["train"].title}". Open it to see why and carry on.'),
            (self.build('completed', 'deploy'), 'Finished. Compare the answers of both models.'),
        ]
        for build, words in cases:
            with self.subTest(status=build.status):
                self.assertTrue(notices.announce(build))
                self.assertFalse(notices.announce(build))
                self.assertFalse(notices.announce(ModelBuild.all_objects.get(pk=build.pk)))
                self.assertEqual(self.waiting(), [{'title': 'support-tickets, version 1', 'body': words, 'open': f'#model?build={build.build_id}'}])
        self.assertEqual(notices.catch_up(), 0)
        self.assertEqual(self.waiting(), [])

    def test_a_finished_build_says_how_it_went(self):
        for outcome, words in notices.FINISHED.items():
            with self.subTest(outcome=outcome), patch.object(verdicts, 'evaluation_of', return_value={'outcome': outcome}):
                notices.announce(self.build('completed', 'deploy'))
                expected = f'{words} {notices.CHOOSE}' if outcome == 'better' else words
                self.assertEqual([n['body'] for n in self.waiting()], [expected])

    def test_a_better_model_that_is_live_asks_for_nothing(self):
        with patch.object(verdicts, 'evaluation_of', return_value={'outcome': 'better'}):
            notices.announce(self.build('completed', 'deploy', result={'deployment': 'support-tickets'}))
        self.assertEqual([n['body'] for n in self.waiting()], [notices.FINISHED['better']])

    def test_working_and_cancelled_builds_say_nothing(self):
        for status in ('queued', 'running', 'cancelled'):
            self.assertFalse(notices.announce(self.build(status)))
        self.assertEqual(self.waiting(), [])

    def test_a_notice_never_holds_labels_examples_or_errors(self):
        text = f'example {SECRET}'
        for status, step in (('waiting', 'approve'), ('failed', 'write'), ('completed', 'deploy')):
            notices.announce(self.build(status, step, error=text, examples=[{'text': text}], test_cases=[{'input': text, 'expected': SECRET}],
                                        result={'preview': {'cases': 1}, 'cases': [{'input': text, 'trained_answer': text}]}))
        found = self.waiting()
        self.assertEqual(len(found), 3)
        self.assertNotIn(SECRET, json.dumps(found))

    def test_the_runner_announces_a_stop_and_a_second_stop_after_carrying_on(self):
        build = self.build('running')
        with patch.object(pipeline.KINDS['write'], 'run', self.fail_step):
            pipeline.run_due()
            self.assertEqual(len(self.waiting()), 1)
            pipeline.run_due()
            self.assertEqual(self.waiting(), [])
            ModelBuild.all_objects.filter(pk=build.pk).update(status='running', finished_at=None, error='', claimed_until=None)
            pipeline.run_due()
        self.assertEqual(len(self.waiting()), 1)

    @staticmethod
    def fail_step(build, ctx):
        raise progress.StepError('No teacher answered.')

    def test_a_stop_between_saving_and_announcing_is_made_up_for_once(self):
        self.build('completed', 'deploy')  # saved, then the process ended before the notice
        pipeline.run_due()
        self.assertEqual(len(self.waiting()), 1)
        pipeline.run_due()
        self.assertEqual(self.waiting(), [])

    def test_a_notice_that_cannot_be_written_is_tried_again_and_never_stops_the_build(self):
        build = self.build('completed', 'deploy')
        with patch.object(notices, '_write', side_effect=OSError('disk full')), self.assertLogs('modelanvil.builds.notices', 'WARNING'):
            self.assertFalse(notices.announce(build))
        self.assertEqual(notices.catch_up(), 1)
        self.assertEqual(len(self.waiting()), 1)

    def test_a_notice_that_breaks_never_breaks_the_build(self):
        build = self.build('waiting', 'approve')
        with patch.object(notices, 'body', side_effect=DatabaseError('connection lost')), self.assertLogs('modelanvil.builds.notices', 'ERROR'):
            self.assertFalse(notices.announce(build))
        self.assertEqual(notices.catch_up(), 1)
        self.assertEqual(len(self.waiting()), 1)

    def test_builds_from_before_the_upgrade_stay_quiet_until_they_do_something_new(self):
        ended, working = self.build('failed', 'train'), self.build('running')
        importlib.import_module('modelanvil.builds.migrations.0009_notices').leave_old_builds_alone(apps, None)
        self.assertEqual(notices.catch_up(), 0)
        working.refresh_from_db()
        self.assertEqual(working.noticed, '')
        ended.refresh_from_db()
        ended.status, ended.finished_at = 'running', None
        ended.save()
        notices.announce(ended)
        ended.status, ended.finished_at = 'completed', timezone.now() + timedelta(seconds=5)
        ended.save()
        self.assertTrue(notices.announce(ended))
        self.assertEqual(len(self.waiting()), 1)

    def test_switched_off_means_no_files_and_no_backlog_when_switched_on_again(self):
        notices.announce(self.build('waiting', 'approve'))
        notices.set_enabled(False)
        self.assertEqual(self.waiting(), [])
        notices.announce(self.build('failed', 'train'))
        self.assertEqual(self.waiting(), [])
        notices.set_enabled(True)
        self.assertEqual(notices.catch_up(), 0)
        self.assertEqual(self.waiting(), [])

    @override_settings(MODELANVIL_DESKTOP=False)
    def test_a_server_writes_nothing(self):
        notices.announce(self.build('completed', 'deploy'))
        pipeline.run_due()
        self.assertFalse((self.home / 'notices').exists())

    def client_for(self, role):
        secret, hashed = generate_api_key()
        ApiKey.objects.create(tenant=self.tenant, name=role, role=role, secret_hash=hashed)
        client = APIClient()
        client.credentials(HTTP_AUTHORIZATION=f'Bearer {secret}', HTTP_X_PROJECT_ID=str(self.project.pk))
        return client

    def test_the_switch(self):
        url = '/api/v1/build-notices/'
        viewer, engineer = self.client_for(Role.VIEWER), self.client_for(Role.ENGINEER)
        self.assertEqual(APIClient().get(url).status_code, 401)
        self.assertEqual(viewer.get(url).json(), {'available': True, 'enabled': True})
        self.assertEqual(viewer.put(url, {'enabled': False}, format='json').status_code, 403)
        for wrong in ({}, {'enabled': 'no'}, {'enabled': 0}, {'enabled': True, 'more': 1}, [True]):
            self.assertEqual(engineer.put(url, wrong, format='json').status_code, 400, wrong)
        self.assertEqual(engineer.put(url, {'enabled': False}, format='json').json(), {'available': True, 'enabled': False})
        self.assertFalse(notices.enabled())
        with override_settings(MODELANVIL_DESKTOP=False):
            self.assertEqual(viewer.get(url).json(), {'available': False, 'enabled': False})
            self.assertEqual(engineer.put(url, {'enabled': True}, format='json').status_code, 404)


class AddressTests(SimpleTestCase):
    def test_the_address_is_the_one_the_web_app_opens(self):
        source = (Path(__file__).resolve().parents[2] / 'web/src/api/model-builds.ts').read_text(encoding='utf-8')
        self.assertIn("`#model?build=${encodeURIComponent(id)}`", source)
