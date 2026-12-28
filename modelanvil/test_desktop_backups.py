"""Backups in the desktop app: who may use them, folders only from the computer's own window, and the weekly schedule."""
from __future__ import annotations

import json
import shutil
import threading
import time
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

from django.test import TestCase, override_settings
from django.utils import timezone

from modelanvil import desktop_backups, desktop_restore
from modelanvil.builds.models import ModelBuild
from modelanvil.core.models import AuditEvent
from modelanvil.identity.models import ApiKey, Project, Role, Team, Tenant, User, generate_api_key
from modelanvil.jobs.models import Job, WorkerPool
from modelanvil.ops.test_workspace_backup import PASSWORD, WorkspaceCase

URL = '/api/v1/desktop/backup/'


class DesktopBackupCase(WorkspaceCase, TestCase):
    def setUp(self):
        super().setUp()
        self.tenant = Tenant.objects.create(name='Night shop', slug='night-shop')
        team = Team.all_objects.create(tenant_id=self.tenant.pk, name='T', slug='t')
        self.project = Project.all_objects.create(tenant_id=self.tenant.pk, team=team, name='P', slug='p')
        self.person = User.objects.create(email='owner@example.test')
        self.drive = self.root / 'drive'
        self.drive.mkdir()
        desktop = override_settings(MODELANVIL_DESKTOP=True)
        desktop.enable()
        self.addCleanup(desktop.disable)
        self.addCleanup(setattr, desktop_backups, '_current', None)
        self.addCleanup(self.finish)
        self.headers = self.key(Role.OWNER)

    def key(self, role, project=None):
        secret, hashed = generate_api_key()
        ApiKey.objects.create(tenant=self.tenant, name=str(role), role=role, secret_hash=hashed, project=project)
        return {'HTTP_AUTHORIZATION': f'Bearer {secret}'}

    def post(self, expect=202, headers=None, **body):
        response = self.client.post(URL, json.dumps(body), content_type='application/json', **(headers or self.headers))
        self.assertEqual(response.status_code, expect, response.content)
        return response.json()

    def look(self):
        return self.client.get(URL, **self.headers).json()

    def finish(self):
        operation = desktop_backups.current()
        if operation and operation.thread:
            if operation.state == 'running':
                operation.cancelled.set()
            operation.thread.join(60)

    def wait(self):
        desktop_backups.current().thread.join(60)
        return self.look()

    def shell(self, path):
        """What the desktop shell does when the person picks a folder, or closes the window."""
        def answer():
            request = self.home / 'backups' / 'request.json'
            for _ in range(500):
                try:
                    asked = json.loads(request.read_text())
                    break
                except (FileNotFoundError, ValueError):
                    time.sleep(0.01)
            request.unlink()
            (self.home / 'backups' / 'choice.json').write_text(json.dumps({'id': asked['id'], 'path': path and str(path)}))
        thread = threading.Thread(target=answer)
        thread.start()
        self.addCleanup(thread.join)

    def back_up(self, **extra):
        self.shell(self.drive)
        self.post(action='backup', **extra)
        return self.wait()


class EndpointTests(DesktopBackupCase):
    def test_it_is_absent_on_servers(self):
        with override_settings(MODELANVIL_DESKTOP=False):
            self.assertEqual(self.client.get(URL, **self.headers).status_code, 404)
            self.post(404, action='backup')

    def test_viewers_and_engineers_are_refused(self):
        for role in (Role.VIEWER, Role.ENGINEER):
            headers = self.key(role)
            self.assertEqual(self.client.get(URL, **headers).status_code, 403)
            for action in ('backup', 'restore', 'cancel', 'choose_folder'):
                self.post(403, headers, action=action)
        self.assertEqual(self.client.get(URL, **self.key(Role.ADMIN)).status_code, 200)
        self.assertEqual(self.client.get(URL).status_code, 401)

    def test_only_an_owner_can_replace_the_workspace(self):
        backup_id = self.back_up()['backups'][0]['backup_id']
        admin = self.key(Role.ADMIN)
        self.assertEqual((self.client.get(URL, **admin).json()['can_restore'], self.look()['can_restore']), (False, True))
        for body in ({'action': 'restore', 'backup_id': backup_id, 'replace': 'Night shop'}, {'action': 'restart'},
                     {'action': 'cancel_restore'}, {'action': 'remove_previous', 'name': 'x'}):
            self.post(403, admin, **body)
        self.post(202, admin, action='check', backup_id=backup_id)
        self.assertEqual(self.wait()['operation']['state'], 'done')

    def test_a_key_for_one_project_is_refused(self):
        headers = self.key(Role.OWNER, self.project)
        self.assertEqual(self.client.get(URL, **headers).status_code, 403)
        self.post(403, headers, action='backup')

    def test_a_backup_asks_for_the_folder_once(self):
        found = self.back_up()
        self.assertEqual((found['operation']['state'], found['folder'], found['workspace']), ('done', str(self.drive), 'Night shop'))
        self.assertEqual(found['operation']['result']['summary']['models'], 2)
        self.assertEqual([entry['protected'] for entry in found['backups']], [False])
        self.assertIs(found['same_disk'], True)
        self.post(action='backup')  # nobody answers a folder window this time
        found = self.wait()
        self.assertEqual((found['operation']['state'], len(found['backups'])), ('done', 2))

    def test_a_folder_sent_by_the_page_is_not_accepted(self):
        for extra in ({'folder': str(self.drive)}, {'path': str(self.drive)}):
            for action in ('backup', 'choose_folder', 'check', 'restore'):
                self.assertIn('window that ModelAnvil opens', json.dumps(self.post(400, action=action, **extra)))
        self.assertIsNone(desktop_backups.current())
        self.post(400, action='backup', password=['x' * 20])
        self.post(400, action='format')
        for backup_id in ('../../x', str(self.drive), ''):
            self.post(400, action='check', backup_id=backup_id)

    def test_an_answer_to_another_question_is_ignored(self):
        self.post(action='choose_folder', purpose='backup')
        deadline = time.monotonic() + 30
        while not (self.home / 'backups' / 'request.json').exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        (self.home / 'backups' / 'choice.json').write_text(json.dumps({'id': 'older', 'path': str(self.drive)}))
        time.sleep(0.6)
        self.assertEqual(self.look()['operation']['stage'], 'choosing')
        self.assertIn('still running', json.dumps(self.post(409, action='backup')))
        self.post(action='cancel')
        found = self.wait()
        self.assertEqual((found['operation']['state'], found['folder']), ('cancelled', None))

    def test_closing_the_window_changes_nothing(self):
        self.shell(None)
        self.post(action='backup')
        found = self.wait()
        self.assertEqual((found['operation']['state'], found['folder'], found['error']), ('cancelled', None, None))

    def test_a_folder_inside_the_apps_own_data_is_refused(self):
        self.shell(self.home / 'storage')
        self.post(action='backup')
        self.assertIn('own data', self.wait()['operation']['error'])

    def test_every_action_is_recorded_with_the_person(self):
        ApiKey.objects.update(created_by=self.person)
        from modelanvil.identity.models import Membership
        Membership.objects.create(tenant=self.tenant, user=self.person, role=Role.OWNER)
        backup_id = self.back_up(password=PASSWORD)['backups'][0]['backup_id']
        self.post(action='check', backup_id=backup_id, password=PASSWORD)
        self.wait()
        self.post(action='cancel')
        events = list(AuditEvent.all_objects.filter(resource_type='workspace_backup').order_by('pk'))
        self.assertEqual([event.input_snapshot['operation'] for event in events], ['backup', 'check', 'cancel'])
        self.assertEqual({(event.actor_id, event.actor_type, event.person_name) for event in events}, {(self.person.pk, 'person', self.person.name)})
        self.assertNotIn(PASSWORD, json.dumps([event.input_snapshot for event in events]))

    def test_the_password_is_not_kept(self):
        self.back_up(password=PASSWORD)
        for path in (self.home / 'backups').rglob('*'):
            self.assertNotIn(PASSWORD, path.read_text())
        self.assertNotIn('sealed', json.dumps(self.look()))
        self.post(400, action='backup', password='short')
        self.post(action='backup', password='another password')
        operation = self.wait()['operation']
        self.assertEqual((operation['state'], operation['wrong_password']), ('failed', True))
        self.assertIsNone(self.look()['error'])

    def test_a_restore_names_the_workspace_it_replaces(self):
        backup_id = self.back_up()['backups'][0]['backup_id']
        self.post(400, action='restore', backup_id=backup_id)
        self.post(400, action='restore', backup_id=backup_id, replace='Another shop')
        self.post(400, action='restart')
        self.post(action='restore', backup_id=backup_id, replace='Night shop')
        found = self.wait()
        self.assertEqual(found['operation']['state'], 'done', found['operation'])
        self.assertEqual(found['restore_ready']['backup_id'], backup_id)
        self.post(action='restart')
        self.assertEqual(json.loads((self.home / 'backups' / 'request.json').read_text())['action'], 'restart')
        desktop_restore.apply(self.home)
        self.post(409, action='backup')  # not while the switch is unfinished
        desktop_restore.started(self.home)
        found = self.look()
        self.assertEqual((found['outcome']['result'], len(found['previous_workspaces'])), ('restored', 1))
        self.assertGreater(found['previous_workspaces'][0]['bytes'], 1_000_000)
        self.post(action='dismiss', what='outcome')
        self.post(400, action='remove_previous', name='..')
        found = self.post(action='remove_previous', name=found['previous_workspaces'][0]['name'])
        self.assertEqual((found['outcome'], found['previous_workspaces']), (None, []))

    def test_a_restore_can_be_dropped_before_the_restart(self):
        backup_id = self.back_up()['backups'][0]['backup_id']
        self.post(action='restore', backup_id=backup_id, replace='Night shop')
        self.wait()
        self.assertIsNone(self.post(action='cancel_restore')['restore_ready'])
        self.assertFalse((self.home / 'restore' / 'ready').exists())

    def test_a_backup_from_another_computer_is_found_without_moving_the_own_folder(self):
        self.back_up()
        other = self.root / 'other-drive'
        shutil.copytree(self.drive, other)
        self.post(action='backup')
        self.wait()
        self.shell(other)
        self.post(action='choose_folder', purpose='restore')
        found = self.wait()
        self.assertEqual((found['folder'], found['restore_folder'], len(found['backups'])), (str(self.drive), str(other), 1))
        self.shell(other / 'ModelAnvil backups')  # picking the inner folder works too
        self.post(action='choose_folder', purpose='restore')
        self.assertEqual(len(self.wait()['backups']), 1)


class ScheduleTests(DesktopBackupCase):
    def build(self, **fields):
        return ModelBuild.all_objects.create(tenant_id=self.tenant.pk, project_id=self.project.pk, spec={}, **fields)

    def later(self, days):
        return time.time() + days * 24 * 60 * 60

    def run_due(self, days):
        operation = desktop_backups.run_due(self.later(days))
        if operation:
            operation.thread.join(60)
        return operation

    def test_it_runs_weekly_and_waits_for_a_quiet_moment(self):
        self.post(400, action='weekly', on=True)  # there is no folder yet
        self.back_up()
        self.assertIsNone(self.run_due(8))
        self.assertTrue(self.post(action='weekly', on=True)['weekly'])
        self.assertIsNone(self.run_due(6))
        build = self.build(name='b', status='running', step='train')
        self.assertIsNone(self.run_due(8))
        with patch('time.time', return_value=self.later(9)):
            found = self.look()
        self.assertEqual((found['overdue'], found['waiting_for']), (True, 'A build is working.'))
        ModelBuild.all_objects.filter(pk=build.pk).update(status='completed')
        self.assertEqual(self.run_due(9).state, 'done')
        found = self.look()
        self.assertEqual((found['last']['scheduled'], len(found['backups']), found['overdue']), (True, 2, False))

    def test_running_training_holds_it_back(self):
        self.back_up()
        self.post(action='weekly', on=True)
        pool = WorkerPool.all_objects.create(tenant_id=self.tenant.pk, name='p', queue_name='q')
        Job.all_objects.create(tenant_id=self.tenant.pk, name='j', pool=pool, status='running')
        self.assertIsNone(self.run_due(8))

    def test_a_failed_weekly_backup_says_why_and_tries_again_later(self):
        self.back_up()
        self.post(action='weekly', on=True)
        self.drive.rename(self.root / 'unplugged')
        self.assertEqual(self.run_due(8).state, 'failed')
        found = self.look()
        self.assertTrue(found['error']['scheduled'])
        self.assertIn('is not connected', found['error']['reason'])
        self.assertIn('is not connected', found['backups_problem'])
        with patch.object(desktop_backups, 'WEEK', -10 ** 9):
            self.assertIsNone(desktop_backups.run_due())  # tried less than an hour ago
        (self.root / 'unplugged').rename(self.drive)
        self.assertEqual(self.run_due(8.1).state, 'done')
        self.assertIsNone(self.look()['error'])

    def test_a_protected_folder_goes_on_without_the_password(self):
        self.back_up(password=PASSWORD)
        self.post(action='weekly', on=True)
        self.assertEqual(self.run_due(8).state, 'done')
        found = self.look()
        self.assertEqual([entry['protected'] for entry in found['backups']], [True, True])
        self.post(action='check', backup_id=found['last']['backup_id'], password=PASSWORD)
        self.assertEqual(self.wait()['operation']['state'], 'done')
        # After a restore without the old secret key, the stored key can't be opened any more.
        with override_settings(SECRET_KEY='a-new-key-of-a-restored-workspace-0123456789'):
            self.assertEqual(self.run_due(16).state, 'failed')
        self.assertIn('needs the password once more', self.look()['error']['reason'])

    def test_the_reminder_comes_after_the_first_build_and_never_again(self):
        self.assertFalse(self.look()['reminder'])
        self.build(name='b', status='failed', step='train')
        self.assertFalse(self.look()['reminder'])
        ModelBuild.all_objects.update(status='completed', finished_at=timezone.now() - timedelta(minutes=1))
        self.assertTrue(self.look()['reminder'])
        self.assertFalse(self.post(action='dismiss', what='reminder')['reminder'])
        self.build(name='c', status='completed', step='deploy')
        self.assertFalse(self.look()['reminder'])

    def test_a_backup_also_ends_the_reminder(self):
        self.build(name='b', status='completed', step='deploy')
        self.assertFalse(self.back_up()['reminder'])
        shutil.rmtree(self.drive)
        self.assertFalse(self.look()['reminder'])
        self.assertIsInstance(Path(self.look()['folder']), Path)
