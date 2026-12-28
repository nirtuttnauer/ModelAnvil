"""Full workspace backups: complete, checked, resumable, and silent about secrets unless a password protects them."""
from __future__ import annotations

import io
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import tracemalloc
from contextlib import closing
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

from django.conf import settings
from django.test import SimpleTestCase, override_settings

from modelanvil.ops.workspace_backup import BackupCancelled, BackupError, WrongPassword, create, crypto
from modelanvil.ops.workspace_backup.store import PARTIAL, READ_AGAIN_SECONDS, Store
from scripts import upgrade_sample

ROOT = Path(__file__).resolve().parents[2]
PASSWORD = 'correct horse battery'
SECRET = 'the-secret-key-of-this-test-workspace-0123456789abcdef'
_kept: list = []


@lru_cache(maxsize=1)
def sample() -> tuple[Path, dict]:
    """One real installation for this test process: a trained model, a build, a deployment and more."""
    folder = tempfile.TemporaryDirectory(prefix='modelanvil-backup-tests-')
    _kept.append(folder)
    home = Path(folder.name) / 'home'
    home.mkdir()
    (home / 'secret-key').write_text(SECRET)
    with patch.dict(os.environ):
        os.environ.pop('DJANGO_SECRET_KEY', None)  # the test runner's own; the sample keeps its secret in a file
        return home, upgrade_sample.build(ROOT, home, steps=20)


class WorkspaceCase(SimpleTestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        source, self.facts = sample()
        self.home = self.root / 'home'
        shutil.copytree(source, self.home)
        self.database = self.home / 'modelanvil.db'
        self.artifacts = self.home / 'storage' / 'artifacts'
        override = override_settings(MODELANVIL_HOME=self.home, SECRET_KEY=SECRET, MODELANVIL_SECRETS_KEY='',
                                     MODELANVIL={**settings.MODELANVIL, 'artifact_backend': 'filesystem', 'artifact_root': str(self.artifacts)})
        override.enable()
        self.addCleanup(override.disable)
        source_patch = patch.object(create, 'database_source', return_value=self.database.as_uri() + '?mode=ro')
        source_patch.start()
        self.addCleanup(source_patch.stop)
        self.folder = self.root / 'backups'

    def sql(self, statement, values=()):
        with closing(sqlite3.connect(self.database)) as connection, connection:
            return connection.execute(statement, values).fetchall()

    def backup(self, password=None, **extra):
        return create.create_backup(self.folder, password=password, home=self.home, **extra)

    def everything(self, folder=None):
        return {path.relative_to(folder or self.folder).as_posix(): path.read_bytes()
                for path in (folder or self.folder).rglob('*') if path.is_file()}


class CreateTests(WorkspaceCase):
    def test_the_backup_holds_every_row_and_every_stored_file(self):
        result = self.backup()
        self.assertEqual({key: result['summary'][key] for key in ('models', 'builds', 'deployments', 'training_runs', 'failure_reports')},
                         {'models': 2, 'builds': 1, 'deployments': 1, 'training_runs': 1, 'failure_reports': 1})
        store = Store.open(self.folder)
        manifest = store.read_manifest(result['backup_id'])
        self.assertEqual(manifest['row_counts'], self.facts['row_counts'])
        recorded = self.sql("SELECT sha256, byte_size FROM artifacts_artifact WHERE state = 'committed'")
        self.assertEqual({(entry['sha256'], entry['size']) for entry in manifest['files']}, set(recorded))
        for entry in manifest['files']:
            self.assertEqual(store.object_path(entry['sha256']).read_bytes(), (self.artifacts / entry['path']).read_bytes())
        self.assertFalse(list(self.home.glob('.backup-*')))

    def test_a_changed_stored_file_stops_the_backup_and_is_named(self):
        self.backup()
        before = self.everything()
        path = max((p for p in self.artifacts.rglob('*') if p.is_file()), key=lambda p: p.stat().st_size)
        raw = bytearray(path.read_bytes())
        raw[len(raw) // 2] ^= 1
        path.write_bytes(raw)
        name = path.relative_to(self.artifacts).as_posix()
        other = self.root / 'other'
        with self.assertRaisesMessage(BackupError, name):
            create.create_backup(other, home=self.home)
        self.assertEqual([p for p in self.everything(other) if 'backups/' in p or PARTIAL in p], [])
        path.unlink()
        with self.assertRaisesMessage(BackupError, f'{name} is missing'):
            create.create_backup(other, home=self.home)
        self.assertEqual(self.everything(), before)
        self.backup()  # the good copy from before is still there, so this folder can go on

    def test_an_unprotected_backup_has_no_secret_and_says_so(self):
        project, tenant = self.sql('SELECT id, tenant_id FROM identity_project LIMIT 1')[0]
        self.sql("INSERT INTO runners_hubcredential (tenant_id, created_at, updated_at, project_id, token_ciphertext, token_hint, username, token_name, "
                 "token_role, organizations, connected_by) VALUES (?, '2026-01-01', '2026-01-01', ?, 'sealed-token', '', 'sample-person', '', '', '[]', '')", (tenant, project))
        (self.home / 'desktop-key').write_text('mkv_the-key-of-the-desktop-app')
        (self.home / 'storage' / 'opencode-sealing-key').write_text('an-older-sealing-key')
        result = self.backup()
        self.assertTrue(result['not_included']['secret_key'])
        self.assertEqual(result['reconnect'], [{'kind': 'Hugging Face account', 'name': 'sample-person'}])
        for name, raw in self.everything().items():
            for secret in (SECRET, 'mkv_the-key-of-the-desktop-app', 'an-older-sealing-key'):
                self.assertNotIn(secret.encode(), raw, name)
        self.assertEqual([name for name in self.everything() if 'key' in name], [])

        self.folder = self.root / 'protected'
        result = self.backup(PASSWORD)
        self.assertEqual((result['not_included']['secret_key'], result['reconnect']), (False, []))
        store = Store.open(self.folder, PASSWORD)
        path = store.backup_dir(result['backup_id']) / 'secret-key.enc'
        self.assertEqual(b''.join(store.read(path, 'secret-key', 'key')), SECRET.encode())

    def test_every_kind_of_sealed_sign_in_is_known(self):
        from modelanvil.core.management.commands.replace_example_secret import stores
        self.assertEqual({(rows.model._meta.db_table, field) for _, rows, field, _, _ in stores()},
                         {(table, column) for _, table, column, _ in create.CONNECTIONS})

    def test_nothing_in_a_protected_backup_is_readable(self):
        self.backup(PASSWORD)
        text = '\n'.join(self.everything()) + ''.join(raw.decode('latin-1') for raw in self.everything().values())
        for word in ('SQLite format', 'Household', 'sample-build', SECRET, PASSWORD, *[e['sha256'] for e in Store.open(self.folder, PASSWORD).read_manifest(
                Store.open(self.folder, PASSWORD).list()[0])['files']]):
            self.assertNotIn(word, text)

    def test_a_wrong_password_writes_nothing(self):
        self.backup(PASSWORD)
        before = self.everything()
        for password, error in (('another password', WrongPassword), (None, BackupError)):
            with self.assertRaises(error):
                self.backup(password)
        self.assertEqual(self.everything(), before)
        self.folder = self.root / 'short'
        with self.assertRaisesMessage(BackupError, 'at least'):
            self.backup('short')
        self.assertFalse(self.folder.exists())

    def test_the_password_is_in_no_file_and_no_log(self):
        with self.assertLogs(level='DEBUG') as logs:
            import logging
            logging.getLogger('test').debug('start')
            self.backup(PASSWORD)
        self.assertNotIn(PASSWORD, '\n'.join(logs.output))
        for root in (self.folder, self.home):
            for name, raw in self.everything(root).items():
                self.assertNotIn(PASSWORD.encode(), raw, name)

    def test_a_second_backup_copies_only_new_files(self):
        first = self.backup()
        self.assertGreater(first['copied_files'], 0)
        with patch('modelanvil.artifacts.storage.LocalArtifactStorage.open', side_effect=AssertionError('read again')):
            second = self.backup()
        self.assertEqual((second['copied_files'], second['reused_files']), (0, first['copied_files']))
        self.assertEqual(Store.open(self.folder).list(), sorted((first['backup_id'], second['backup_id']), reverse=True))

    def test_a_file_that_went_bad_in_the_folder_is_found_after_a_month_and_repaired(self):
        self.backup()
        store = Store.open(self.folder)
        good = {path: path.read_bytes() for path in (self.folder / 'objects').rglob('*') if path.is_file()}
        bad = max(good, key=lambda path: len(good[path]))
        bad.write_bytes(good[bad][:-1] + bytes([good[bad][-1] ^ 1]))  # the same size
        self.assertEqual(self.backup()['repaired_files'], 0)  # not read again yet
        long_ago = time.time() - READ_AGAIN_SECONDS - 60
        for path in good:
            os.utime(path, (long_ago, long_ago))
        everything = {path: path.read_bytes() for path in good}
        database = self.database.stat().st_size
        # Room for the database and the largest damaged file is enough, however many are damaged.
        for path in good:
            path.write_bytes(good[path][:-1] + bytes([good[path][-1] ^ 1]))
            os.utime(path, (long_ago, long_ago))
        tight = type('Usage', (), {'free': database + len(good[bad])})()
        with patch.object(shutil, 'disk_usage', return_value=tight):
            self.assertEqual(self.backup()['repaired_files'], len(good))
        for path, raw in everything.items():
            path.write_bytes(raw)
            os.utime(path, (long_ago, long_ago))
        stages = []
        result = self.backup(progress=lambda stage, done, total: stages.append(stage))
        self.assertEqual((result['repaired_files'], result['copied_files'], result['reused_files']), (1, 1, len(good) - 1))
        self.assertIn('check', stages)
        self.assertEqual({path: path.read_bytes() for path in good}, good)
        self.assertFalse(any(store.due_again(path.name) for path in good))

    def test_only_the_owner_can_open_the_folders(self):
        self.addCleanup(os.umask, os.umask(0o022))
        self.folder = self.root / 'new' / 'backups'
        self.backup()
        for path in [self.folder.parent, self.folder, *self.folder.rglob('*')]:
            self.assertEqual(path.stat().st_mode & 0o077, 0, path)

    def test_stopping_leaves_no_half_backup_and_keeps_finished_files(self):
        total = self.backup()['copied_files']
        shutil.rmtree(self.folder)
        seen = []
        with self.assertRaises(BackupCancelled):
            self.backup(progress=lambda stage, done, size: seen.append(done), stop=lambda: len(seen) > 3)
        self.assertEqual(Store.open(self.folder).list(), [])
        self.assertFalse([name for name in self.everything() if PARTIAL in name])
        kept = len([name for name in self.everything() if name.startswith('objects/')])
        self.assertEqual(self.backup()['copied_files'], total - kept)

    def test_running_work_is_listed_as_not_included(self):
        self.sql("UPDATE jobs_job SET status = 'running'")
        self.sql("UPDATE builds_modelbuild SET status = 'running', step = 'train'")
        left_out = self.backup()['not_included']
        self.assertEqual([job['status'] for job in left_out['running_jobs']], ['running'])
        self.assertEqual(left_out['running_builds'], [{'name': 'sample-build', 'status': 'running', 'step': 'train'}])

    def test_it_works_while_the_app_writes(self):
        self.sql('CREATE TABLE busy (a INTEGER, b INTEGER)')
        stop, errors = threading.Event(), []

        def write():
            try:
                with closing(sqlite3.connect(self.database, timeout=30)) as connection:
                    number = 0
                    while not stop.is_set():
                        number += 1
                        with connection:  # both rows or neither
                            connection.execute('INSERT INTO busy VALUES (?, 1)', (number,))
                            connection.execute('INSERT INTO busy VALUES (?, 2)', (number,))
            except Exception as error:  # noqa: BLE001 - reported below
                errors.append(error)

        writer = threading.Thread(target=write)
        writer.start()
        try:
            results = [self.backup() for _ in range(5)]
        finally:
            stop.set()
            writer.join()
        self.assertEqual(errors, [])
        for result in results:
            store = Store.open(self.folder)
            with closing(sqlite3.connect(store.backup_dir(result['backup_id']) / create.DATABASE)) as copy:
                self.assertEqual(copy.execute('PRAGMA integrity_check').fetchone(), ('ok',))
                self.assertEqual(copy.execute('SELECT COUNT(*) FROM (SELECT a FROM busy GROUP BY a HAVING COUNT(*) <> 2)').fetchone(), (0,))

    def test_a_file_deleted_during_the_backup_is_not_an_error(self):
        path, entry = next((p, p.relative_to(self.artifacts).as_posix()) for p in self.artifacts.rglob('*') if p.is_file())
        real = create.copy_database
        calls = []

        def copy(*args):
            real(*args)
            if not calls:
                path.unlink()
                self.sql("UPDATE artifacts_artifact SET state = 'tombstoned' WHERE object_key = ?", (entry.split('/', 1)[1],))
            calls.append(1)

        with patch.object(create, 'copy_database', side_effect=copy):
            result = self.backup()
        self.assertEqual(len(calls), 2)
        self.assertNotIn(entry, [f['path'] for f in Store.open(self.folder).read_manifest(result['backup_id'])['files']])

    def test_folders_that_are_not_for_backups_are_refused(self):
        self.folder.mkdir()
        (self.folder / 'holiday.jpg').write_bytes(b'x')
        with self.assertRaisesMessage(BackupError, 'already holds other files'):
            self.backup()
        with self.assertRaisesMessage(BackupError, 'outside'):
            create.create_backup(self.artifacts / 'backups', home=self.home)
        self.assertFalse((self.artifacts / 'backups').exists())  # refused before anything was written

    def test_a_full_disk_or_a_locked_database_gives_a_reason(self):
        real = shutil.disk_usage
        for full, message in ((self.home, 'first copies the database on this computer'), (self.root / 'full', 'The backup needs')):
            def usage(path, full=full):
                return type('Usage', (), {'free': 1000})() if Path(path) == full else real(path)
            with patch.object(shutil, 'disk_usage', side_effect=usage), self.assertRaisesMessage(BackupError, message):
                create.create_backup(self.root / 'full', home=self.home)
        for problem in ('database or disk is full', 'database is locked'):
            with patch.object(create, 'copy_database', side_effect=sqlite3.OperationalError(problem)), self.assertRaisesMessage(BackupError, problem):
                self.backup()
        self.assertFalse(list(self.home.glob('.backup-*')))

    def test_the_command_backs_up_and_its_exit_codes_say_what_happened(self):
        environment = {**os.environ, 'MODELANVIL_HOME': str(self.home), 'LOG_LEVEL': 'ERROR'}
        environment.pop('DJANGO_SECRET_KEY', None)

        def run(*arguments, password=''):
            return subprocess.run([sys.executable, 'manage.py', 'backup_workspace', *arguments], cwd=ROOT, env=environment,
                                  input=password, capture_output=True, text=True)

        done = run(str(self.folder), '--password-stdin', '--json', password=PASSWORD + '\n')
        self.assertEqual(done.returncode, 0, done.stderr)
        result = json.loads(done.stdout)
        self.assertEqual((result['summary']['builds'], result['summary']['deployments'], result['summary']['models']), (1, 1, 2))
        self.assertIn('100%', done.stderr)
        self.assertNotIn(PASSWORD, done.stdout + done.stderr)
        self.assertEqual(run(str(self.folder), '--password-stdin', password='not the password\n').returncode, 3)
        self.assertEqual(run(str(self.home / 'storage')).returncode, 1)
        self.assertEqual(run().returncode, 2)
        plain = run(str(self.root / 'plain'))
        self.assertIn('no password', plain.stdout)


class CryptoTests(SimpleTestCase):
    MASTER = bytes(range(32))

    def seal(self, raw, purpose='object'):
        return b''.join(crypto.encrypt(self.MASTER, purpose, iter([raw])))

    def open(self, sealed, purpose='object', master=MASTER):
        return b''.join(crypto.decrypt(master, purpose, io.BytesIO(sealed), 'The file'))

    def test_round_trip_at_the_edges_of_a_block(self):
        for size in (0, 1, crypto.BLOCK - 1, crypto.BLOCK, crypto.BLOCK + 1, 2 * crypto.BLOCK):
            raw = os.urandom(size)
            sealed = self.seal(raw)
            with self.subTest(size=size):
                self.assertEqual(self.open(sealed), raw)
                self.assertEqual(len(sealed), crypto.encrypted_size(size))

    def test_any_change_is_refused(self):
        sealed = self.seal(os.urandom(2 * crypto.BLOCK + 10))
        head, full = len(crypto.MAGIC) + crypto.SALT_BYTES, crypto.BLOCK + crypto.TAG_BYTES
        first, second = sealed[head:head + full], sealed[head + full:head + 2 * full]
        for name, broken in {
            'a flipped bit': sealed[:5000] + bytes([sealed[5000] ^ 1]) + sealed[5001:],
            'cut inside a block': sealed[:-3], 'cut between blocks': sealed[:head + full], 'only the header': sealed[:head],
            'swapped blocks': sealed[:head] + second + first + sealed[head + 2 * full:], 'something added': sealed + b'x', 'empty': b'',
            'another salt': sealed[:head - 1] + bytes([sealed[head - 1] ^ 1]) + sealed[head:],
        }.items():
            with self.subTest(name), self.assertRaisesMessage(BackupError, 'The file'):
                self.open(broken)
        for wrong in ({'purpose': 'database'}, {'master': bytes(32)}):
            with self.subTest(wrong), self.assertRaises(BackupError):
                self.open(sealed, **wrong)

    def test_a_folder_cannot_ask_for_all_the_memory(self):
        _, header = crypto.wrap_new_key(PASSWORD)
        self.assertEqual(len(crypto.unwrap_key(PASSWORD, header)), 32)
        for change in ({'n': 2 ** 30}, {'r': 10 ** 6}, {'p': 0}, {'n': '131072'}, {'kdf': 'none'}, {'salt': 'x'}, {'wrapped_key': ''}):
            with self.subTest(change), self.assertRaisesMessage(BackupError, 'damaged'):
                crypto.unwrap_key(PASSWORD, {**header, **change})

    def test_a_large_file_is_never_held_in_memory(self):
        size, block = 200 * 1024 * 1024, bytes(1024 * 1024)

        class Zeros:
            left = size

            def read(self, count):
                part = block[:min(count, self.left)]
                self.left -= len(part)
                return part

        import hashlib

        from modelanvil.ops.workspace_backup.store import read_blocks
        digest = hashlib.sha256()
        for _ in range(size // len(block)):
            digest.update(block)
        with tempfile.TemporaryDirectory() as folder:
            for password in (None, PASSWORD):
                store = Store.open_or_create(Path(folder) / str(bool(password)), password)
                tracemalloc.start()
                store.add_object(digest.hexdigest(), size, read_blocks(Zeros()), 'large')
                for _ in store.read_object(digest.hexdigest(), 'large'):
                    pass
                peak = tracemalloc.get_traced_memory()[1]
                tracemalloc.stop()
                self.assertLess(peak, 20 * 1024 * 1024)
