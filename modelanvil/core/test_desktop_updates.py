"""The desktop update hand-off: state from the shell, requests from the web app, database snapshots."""
from __future__ import annotations

import json
import os
import shutil
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from django.test import SimpleTestCase, TestCase, override_settings
from rest_framework.test import APIClient

from modelanvil import desktop_updates, version
from modelanvil.core.tenancy import set_active_tenant
from modelanvil.identity.models import ApiKey, Role, Tenant, generate_api_key
from scripts import upgrade_sample


class HandOffTests(SimpleTestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.data = Path(self.temp.name)
        self.folder = self.data / 'updates'

    def write(self, name, value):
        self.folder.mkdir(exist_ok=True)
        (self.folder / name).write_text(json.dumps(value) if isinstance(value, dict) else value)

    def test_nothing_from_the_shell_means_nothing_to_show(self):
        status = desktop_updates.status(self.data)
        self.assertEqual((status['state'], status['available'], status['version']), ('idle', False, None))
        self.assertNotIn('outcome', status)
        self.write('state.json', 'not json')
        self.assertEqual(desktop_updates.status(self.data)['state'], 'idle')

    def test_ready_update_is_reported_and_unknown_values_are_dropped(self):
        self.write('state.json', {'state': 'ready', 'version': '0.3.0', 'notes': 'Faster chat', 'updated_at': 100,
                                  'downloaded': 10, 'total': 10, 'configured': True, 'automatic': False, 'extra': 'x'})
        status = desktop_updates.status(self.data, now=200)
        self.assertEqual((status['state'], status['version'], status['notes'], status['automatic'], status['available']),
                         ('ready', '0.3.0', 'Faster chat', False, True))
        self.write('state.json', {'state': 'rm -rf', 'updated_at': 100})
        self.assertEqual(desktop_updates.status(self.data, now=200)['state'], 'idle')

    def test_the_update_key_is_shown_as_the_docs_show_it(self):
        self.write('state.json', {'state': 'idle', 'updated_at': 100, 'public_key': (
            'dW50cnVzdGVkIGNvbW1lbnQ6IG1pbmlzaWduIHB1YmxpYyBrZXk6IDM2NDlCREJGMzVERjVGOUUKUldTZVg5ODF2NzFKTnFEUFR2VGg2Rno2'
            'Q2hlREtCMTNhUHN6akJsOVhLNnpLS1lZaDBoMHJ4SjEK')})
        key = desktop_updates.status(self.data, now=200)['key']
        self.assertEqual(key['id'], '3649BDBF35DF5F9E')
        docs = Path(__file__).resolve().parents[2].joinpath('desktop', 'README.md').read_text()
        self.assertIn(key['id'], docs)
        self.assertIn(key['fingerprint'], docs)
        for broken in (None, 7, 'not a key', 'bm90IGEga2V5'):
            self.assertIsNone(desktop_updates.update_key(broken))

    def test_a_download_the_shell_stopped_reporting_is_not_shown_forever(self):
        self.write('state.json', {'state': 'downloading', 'version': '0.3.0', 'updated_at': 100})
        self.assertEqual(desktop_updates.status(self.data, now=200)['state'], 'downloading')
        self.assertEqual(desktop_updates.status(self.data, now=100 + 2 * 24 * 3600)['state'], 'idle')

    def test_requests_are_limited_to_known_actions(self):
        desktop_updates.request(self.data, 'install', now=5)
        self.assertEqual(json.loads((self.folder / 'request.json').read_text()), {'action': 'install', 'at': 5})
        self.assertEqual(desktop_updates.status(self.data, now=10)['requested'], 'install')
        # Never picked up by the shell: not shown as installing forever.
        self.assertIsNone(desktop_updates.status(self.data, now=5 + desktop_updates.REQUEST_TTL + 1)['requested'])
        with self.assertRaises(ValueError):
            desktop_updates.request(self.data, 'run-this')

    def test_outcome_is_shown_until_dismissed(self):
        self.write('outcome.json', {'result': 'rolled_back', 'version': '0.2.1', 'failed_version': '0.3.0', 'reason': 'did not start'})
        outcome = desktop_updates.status(self.data)['outcome']
        self.assertEqual((outcome['result'], outcome['version'], outcome['failed_version']), ('rolled_back', '0.2.1', '0.3.0'))
        desktop_updates.dismiss_outcome(self.data)
        self.assertNotIn('outcome', desktop_updates.status(self.data))
        desktop_updates.dismiss_outcome(self.data)

    def test_database_is_copied_once_before_a_new_version_migrates_it(self):
        database = self.data / 'modelanvil.db'
        with sqlite3.connect(database) as connection:
            connection.execute('create table kept (value text)')
            connection.execute("insert into kept values ('before the update')")
        desktop_updates.record_migrated(self.data, '0.2.1')
        self.assertIsNone(desktop_updates.snapshot_before_migrate(self.data, '0.2.1', database))
        snapshot = desktop_updates.snapshot_before_migrate(self.data, '0.3.0', database)
        self.assertEqual((snapshot['from'], snapshot['to']), ('0.2.1', '0.3.0'))
        copy = self.folder / 'rollback' / 'modelanvil.db'
        with sqlite3.connect(copy) as connection:
            self.assertEqual(connection.execute('select value from kept').fetchall(), [('before the update',)])
        self.assertEqual(json.loads((self.folder / 'rollback' / 'snapshot.json').read_text())['to'], '0.3.0')
        desktop_updates.record_migrated(self.data, '0.3.0')
        self.assertIsNone(desktop_updates.snapshot_before_migrate(self.data, '0.3.0', database))

    def test_a_retried_migration_keeps_the_snapshot_from_before_the_first_attempt(self):
        database = self.data / 'modelanvil.db'
        with sqlite3.connect(database) as connection:
            connection.execute('create table kept (value text)')
            connection.execute("insert into kept values ('before the update')")
        desktop_updates.record_migrated(self.data, '0.2.1')
        desktop_updates.snapshot_before_migrate(self.data, '0.3.0', database)
        # The migration to 0.3.0 failed part-way; db-version still says 0.2.1 because it is
        # only written after migrate succeeds.
        with sqlite3.connect(database) as connection:
            connection.execute('alter table kept add column half_migrated text')
        self.assertIsNone(desktop_updates.snapshot_before_migrate(self.data, '0.3.0', database))
        copy = self.folder / 'rollback' / 'modelanvil.db'
        with sqlite3.connect(copy) as connection:
            self.assertEqual([row[1] for row in connection.execute('pragma table_info(kept)')], ['value'])
            self.assertEqual(connection.execute('select value from kept').fetchall(), [('before the update',)])
        snapshot = json.loads((self.folder / 'rollback' / 'snapshot.json').read_text())
        self.assertEqual((snapshot['from'], snapshot['to']), ('0.2.1', '0.3.0'))
        # After 0.3.0 did migrate, the next version still gets a fresh copy.
        desktop_updates.record_migrated(self.data, '0.3.0')
        snapshot = desktop_updates.snapshot_before_migrate(self.data, '0.4.0', database)
        self.assertEqual((snapshot['from'], snapshot['to']), ('0.3.0', '0.4.0'))

    def test_first_launch_has_no_database_to_copy(self):
        self.assertIsNone(desktop_updates.snapshot_before_migrate(self.data, '0.3.0', self.data / 'modelanvil.db'))


class RollbackWithDataTests(SimpleTestCase):
    """A workspace made by the released 0.2.1, an update that fails to start, and the way back."""

    def test_every_record_of_the_older_version_is_back(self):
        sample = Path(__file__).resolve().parents[2] / 'testdata' / 'releases' / '0.2.1' / 'sqlite'
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ):
            for name in [name for name in os.environ if name.startswith('DATABASE_')]:
                del os.environ[name]
            data = Path(folder)
            facts = upgrade_sample.unpack(sample, data)
            database = data / 'modelanvil.db'
            before = self.contents(database)
            desktop_updates.record_migrated(data, '0.2.1')
            desktop_updates.snapshot_before_migrate(data, '9.9.9', database)
            # The new version changes the database, loses something and never gets ready.
            self.assertEqual(upgrade_sample.migrate(data), {'migrated': True})
            with closing(sqlite3.connect(database)) as connection, connection:
                connection.execute('delete from runners_trainingcheckpoint')
            self.assertNotEqual(self.contents(database), before)
            # What the desktop shell does before it starts the older version again (restore_database in updater.rs).
            for suffix in ('-wal', '-shm'):
                Path(f'{database}{suffix}').unlink(missing_ok=True)
            shutil.copyfile(data / 'updates' / 'rollback' / 'modelanvil.db', database)
            after = self.contents(database)
            self.assertEqual(after, before)
            self.assertEqual({table: len(rows) for table, rows in after.items()},
                             {table: count for table, count in facts['row_counts'].items() if table in after})
            # And the next attempt at the update finds everything too.
            result = upgrade_sample.look(data, facts)
            self.assertEqual(result['problems'], [])

    @staticmethod
    def contents(database):
        with closing(sqlite3.connect(database)) as connection:
            tables = [name for name, in connection.execute("select name from sqlite_master where type = 'table' and name not like 'sqlite_%'")]
            return {name: sorted(map(repr, connection.execute(f'select * from "{name}"'))) for name in tables}


@override_settings(ALLOWED_HOSTS=['testserver'], MODELANVIL_OFFLINE=True)
class DesktopUpdateEndpointTests(TestCase):
    def setUp(self):
        version.clear_cache()
        self.addCleanup(version.clear_cache)
        self.addCleanup(set_active_tenant, None)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.data = Path(self.temp.name)
        tenant = Tenant.objects.create(slug='desktop-updates', name='Desktop')
        secret, hashed = generate_api_key()
        ApiKey.objects.create(tenant=tenant, name='desktop', role=Role.OWNER, secret_hash=hashed)
        self.client = APIClient()
        self.client.credentials(HTTP_AUTHORIZATION=f'Bearer {secret}')

    def test_server_installs_have_no_desktop_block_or_install_action(self):
        with override_settings(MODELANVIL_DESKTOP=False):
            self.assertNotIn('desktop', self.client.get('/api/v1/updates/').json())
            self.assertEqual(self.client.post('/api/v1/updates/desktop/', {'action': 'install'}, format='json').status_code, 404)

    def test_restart_now_is_passed_to_the_shell_only_when_an_update_is_ready(self):
        with override_settings(MODELANVIL_DESKTOP=True, MODELANVIL_HOME=self.data):
            self.assertEqual(self.client.get('/api/v1/updates/').json()['desktop']['state'], 'idle')
            self.assertEqual(self.client.post('/api/v1/updates/desktop/', {'action': 'install'}, format='json').status_code, 409)
            (self.data / 'updates').mkdir()
            (self.data / 'updates' / 'state.json').write_text(json.dumps({'state': 'ready', 'version': '9.0.0', 'updated_at': 1}))
            body = self.client.get('/api/v1/updates/').json()['desktop']
            self.assertEqual((body['state'], body['version'], body['running_jobs']), ('ready', '9.0.0', 0))
            response = self.client.post('/api/v1/updates/desktop/', {'action': 'install'}, format='json')
            self.assertEqual(response.status_code, 202)
            self.assertEqual(json.loads((self.data / 'updates' / 'request.json').read_text())['action'], 'install')
            self.assertEqual(self.client.post('/api/v1/updates/desktop/', {'action': 'shell'}, format='json').status_code, 400)

    def test_signed_out_requests_are_refused(self):
        with override_settings(MODELANVIL_DESKTOP=True, MODELANVIL_HOME=self.data):
            self.assertIn(APIClient().post('/api/v1/updates/desktop/', {'action': 'check'}, format='json').status_code, (401, 403))
        self.assertFalse((self.data / 'updates' / 'request.json').exists())
