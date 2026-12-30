"""Restoring: damaged backups are refused, the workspace in use is never at risk, and stopped work can go on."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.request
from contextlib import closing
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

from django.test import SimpleTestCase, override_settings

from modelanvil import desktop_restore
from modelanvil.core import change_key
from modelanvil.ops.test_workspace_backup import PASSWORD, SECRET, WorkspaceCase
from modelanvil.ops.workspace_backup import BackupCancelled, BackupError, WrongPassword, check, create, restore
from modelanvil.ops.workspace_backup.store import PARTIAL, Store

ROOT = Path(__file__).resolve().parents[2]
# Reads every sample record and asks the deployed model, with the settings of a restored folder.
LOOK = '''
import json, sys
from scripts import upgrade_sample
api, _, _ = upgrade_sample.connect()
facts = json.loads(sys.stdin.read())
counts = upgrade_sample.table_counts()  # before asking the model, which records the request
for path in facts["records"].values():
    api.get(path)
print(json.dumps({"answer": upgrade_sample.answer(api), "row_counts": counts}))
'''
# A build that is cut off while the teacher writes, and the same build carried on after a restore.
BUILD = '''
import json, sys
from unittest.mock import patch
from modelanvil.builds import asking, pipeline
from modelanvil.builds.models import ModelBuild
from modelanvil.builds.tests import fake_chat
from modelanvil.runners import model_spec
from modelanvil.runners.training.managed import training_allowance
from scripts import upgrade_sample
api, tenant, _ = upgrade_sample.connect()
chat, asked, limit = fake_chat(), [], None

class Killed(BaseException):
    pass

def teacher(*args):
    asked.append(1)
    if limit and len(asked) > limit:
        raise Killed
    return chat(*args)

def show(build):
    print(json.dumps({"status": build.status, "step": build.step, "error": build.error, "claimed": bool(build.claimed_until),
                      "examples": [row["input"] for row in build.examples], "asked": len(asked)}))

phase = sys.stdin.read()
with patch.object(pipeline, "pick_teacher", return_value=("teacher", "")), patch.object(asking, "chat_with", return_value=teacher), \
        patch.object(pipeline, "check_start", return_value=[]):
    if phase == "start":
        training_allowance(tenant, allow_new=True)
        spec = {**model_spec.draft("Sort support tickets into billing, bugs and other")["spec"], "examples": 24, "name": "night-build"}
        made = api.post("/api/v1/model-builds/", {"spec": spec, "review": "skip", "teacher_model": "this_computer"})
        build = ModelBuild.all_objects.get(build_id=made["build_id"])
        try:
            for _ in range(6):  # the test is written first, then the training examples
                build.refresh_from_db()
                limit = len(asked) + 30 if build.step == "write" else None
                pipeline.advance(build.pk)
        except Killed:
            pass
    else:
        build = ModelBuild.all_objects.get(name="night-build")
        if phase == "resume":
            api.post(f"/api/v1/model-builds/{build.build_id}/resume/")
            for _ in range(8):
                build.refresh_from_db()
                if build.step == "train" or build.status == "failed":
                    break
                pipeline.advance(build.pk)
    build.refresh_from_db()
    show(build)
'''


def run_in(home: Path, code: str, text: str = '') -> dict:
    environment = {**os.environ, 'MODELANVIL_HOME': str(home), 'MODELANVIL_OFFLINE': '1', 'LOG_LEVEL': 'ERROR', 'MODELANVIL_EVENT_STDOUT_LEVEL': 'ERROR'}
    environment.pop('DJANGO_SECRET_KEY', None)
    done = subprocess.run([sys.executable, 'manage.py', 'shell', '-v0', '-c', code], cwd=ROOT, env=environment, input=text, capture_output=True, text=True)
    if done.returncode:
        raise AssertionError(done.stderr[-3000:])
    return json.loads(done.stdout.strip().splitlines()[-1])


class RestoreCase(WorkspaceCase):
    def setUp(self):
        super().setUp()
        self.target = self.root / 'restored'

    def restore(self, password=None, **extra):
        return restore.restore_into(self.target, self.folder, password=password, **extra)

    def assertNothingLeft(self):
        self.assertFalse(self.target.exists())
        self.assertEqual(list(self.root.glob(f'{PARTIAL}*')), [])


class RoundTripTests(RestoreCase):
    maxDiff = None

    def test_a_restored_workspace_has_every_record_and_the_model_answers_the_same(self):
        self.backup(PASSWORD)
        before = self.everything(self.home)
        report = self.restore(PASSWORD)
        self.assertEqual(self.everything(self.home), before)
        self.assertEqual((self.target / 'secret-key').read_text(), SECRET)
        self.assertEqual({p.relative_to(self.target / 'storage/artifacts'): p.read_bytes() for p in (self.target / 'storage/artifacts').rglob('*') if p.is_file()},
                         {p.relative_to(self.artifacts): p.read_bytes() for p in self.artifacts.rglob('*') if p.is_file()})
        found = run_in(self.target, LOOK, json.dumps(self.facts))
        self.assertEqual(found['answer'], self.facts['answer'])
        # Notes for windows that are open right now are not work.
        self.assertEqual(found['row_counts'], {**self.facts['row_counts'], 'live_livechange': 0})
        self.assertEqual((report['summary']['models'], report['stopped'], report['reconnect']), (2, {'jobs': [], 'builds': []}, []))

    def test_without_a_password_the_workspace_gets_a_new_secret_key(self):
        self.backup()
        self.restore()
        key = (self.target / 'secret-key').read_text()
        self.assertGreater(len(key), 50)
        self.assertNotEqual(key, SECRET)
        if os.name != 'nt':
            self.assertEqual((self.target / 'secret-key').stat().st_mode & 0o777, 0o600)
        self.assertEqual(run_in(self.target, LOOK, json.dumps(self.facts))['answer'], self.facts['answer'])

    def test_restoring_never_writes_over_anything(self):
        self.backup()
        with self.assertRaisesMessage(BackupError, 'already exists'):
            restore.restore_into(self.home, self.folder)

    def test_a_full_disk_is_noticed_before_anything_is_written(self):
        self.backup()
        with patch.object(shutil, 'disk_usage', return_value=type('Usage', (), {'free': 1000})()), self.assertRaisesMessage(BackupError, 'needs'):
            self.restore()
        self.assertNothingLeft()

    def test_stopping_leaves_nothing(self):
        self.backup()
        seen = []
        for stage in ('restore', 'finish'):
            seen.clear()
            with self.subTest(stage), self.assertRaises(BackupCancelled):
                self.restore(progress=lambda name, done, total: seen.append(name), stop=lambda: stage in seen)  # noqa: B023
            self.assertNothingLeft()

    def test_the_commands_check_and_restore(self):
        environment = {**os.environ, 'MODELANVIL_HOME': str(self.home), 'LOG_LEVEL': 'ERROR'}
        environment.pop('DJANGO_SECRET_KEY', None)

        def run(command, *arguments, password=PASSWORD):
            return subprocess.run([sys.executable, 'manage.py', command, *arguments, *(['--password-stdin'] if arguments else [])], cwd=ROOT, env=environment,
                                  input=password + '\n', capture_output=True, text=True)

        self.backup(PASSWORD)
        checked = run('check_workspace_backup', str(self.folder))
        self.assertEqual(checked.returncode, 0, checked.stderr)
        self.assertIn('complete and undamaged', checked.stdout)
        self.assertEqual(run('check_workspace_backup', str(self.folder), password='not the password').returncode, 3)
        self.assertEqual(run('restore_workspace', str(self.folder), '--into', str(self.home)).returncode, 1)
        self.assertEqual(run('finish_restored_workspace').returncode, 1)  # it would stop the work of a workspace in use
        done = run('restore_workspace', str(self.folder), '--into', str(self.target))
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn('Your current workspace was not changed', done.stdout)
        self.assertNotIn(PASSWORD, done.stdout + done.stderr)


class ChangedKeyTests(RestoreCase):
    CONNECT = '''
import json
from modelanvil.identity.models import Project
from modelanvil.runners.hub_accounts import encrypt_token
from modelanvil.runners.models import HubCredential
project = Project.all_objects.first()
HubCredential.all_objects.create(tenant_id=project.tenant_id, project=project, username="sample-person", token_ciphertext=encrypt_token("hf_saved"))
print(json.dumps({}))
'''
    LOOK = '''
import json
from modelanvil.runners.hub_accounts import decrypt_token
from modelanvil.runners.models import HubCredential
from modelanvil.runners.passport import issuer_key
print(json.dumps({"token": decrypt_token(HubCredential.all_objects.get().token_ciphertext), "signer": issuer_key()["key_id"]}))
'''

    def test_backups_from_before_and_after_a_key_change_restore_with_their_own_key(self):
        """With the real programs: connect, back up, change the key, back up again, and restore both."""
        run_in(self.home, self.CONNECT)
        before = run_in(self.home, self.LOOK)
        self.assertEqual(before['token'], 'hf_saved')
        self.backup(PASSWORD)
        environment = {**os.environ, 'MODELANVIL_HOME': str(self.home), 'LOG_LEVEL': 'ERROR'}
        environment.pop('DJANGO_SECRET_KEY', None)
        changed = subprocess.run([sys.executable, 'manage.py', 'change_secrets_key'], cwd=ROOT, env=environment, capture_output=True, text=True)
        self.assertEqual(changed.returncode, 0, changed.stderr)
        self.assertIn('Moved: Hugging Face account "sample-person"', changed.stdout)
        self.assertNotEqual((self.home / 'secret-key').read_text(), SECRET)
        self.assertEqual(run_in(self.home, self.LOOK), before)
        self.restore(PASSWORD)
        self.assertEqual((self.target / 'secret-key').read_text(), SECRET)
        self.assertFalse((self.target / 'installation-keys').exists())
        self.assertEqual(run_in(self.target, self.LOOK), before)
        self.folder, self.target = self.root / 'later', self.root / 'restored-later'
        with override_settings(SECRET_KEY=(self.home / 'secret-key').read_text(), MODELANVIL_KEYS_FILE=self.home / 'installation-keys'):
            self.backup(PASSWORD)
            with change_key.alone(), self.assertRaisesMessage(BackupError, 'key change is running'):
                self.backup(PASSWORD)
        self.restore(PASSWORD)
        self.assertEqual((self.target / 'installation-keys').read_text(), (self.home / 'installation-keys').read_text())
        self.assertEqual(run_in(self.target, self.LOOK), before)


def altered(path, at):
    """Change one byte to another one. Protected files are random, so writing a fixed byte could write the same one."""
    data = bytearray(path.read_bytes())
    data[at] ^= 0xff
    path.write_bytes(data)


class DamagedBackupTests(RestoreCase):
    def refused(self, reason, password=None):
        """Both the check and the restore say why, and leave nothing behind."""
        before = self.everything(self.home)
        with self.assertRaisesMessage(BackupError, reason):
            check.check_backup(self.folder, password=password, home=self.home)
        with self.assertRaisesMessage(BackupError, reason):
            self.restore(password)
        self.assertNothingLeft()
        self.assertEqual(self.everything(self.home), before)

    def fresh(self, password=None):
        shutil.rmtree(self.folder, ignore_errors=True)
        backup_id = self.backup(password)['backup_id']
        self.store = Store.open(self.folder, password)
        return self.store.backup_dir(backup_id)

    def largest(self):
        return max((self.folder / 'objects').rglob('*'), key=lambda path: path.stat().st_size if path.is_file() else 0)

    def test_stored_files(self):
        for password in (None, PASSWORD):
            for name, change in {
                'altered': lambda path: altered(path, -9),
                'cut short': lambda path: path.write_bytes(path.read_bytes()[:-1000]),
                'longer': lambda path: path.write_bytes(path.read_bytes() + b'more'),
                'missing': lambda path: path.unlink(),
            }.items():
                with self.subTest(name, protected=bool(password)):
                    self.fresh(password)
                    change(self.largest())
                    self.refused('missing' if name == 'missing' else 'damaged', password)

    def test_the_database(self):
        for password in (None, PASSWORD):
            for size in (-5000, 5000):
                with self.subTest(size=size, protected=bool(password)):
                    path = self.fresh(password) / f'{create.DATABASE}{".enc" if password else ""}'
                    path.write_bytes(path.read_bytes()[:size]) if size < 0 else altered(path, -1)
                    self.refused('database', password)

    def test_a_wrong_password(self):
        self.fresh(PASSWORD)
        with self.assertRaises(WrongPassword):
            self.restore('another password')
        self.assertNothingLeft()

    def rewrite(self, **changes):
        """Somebody edits the list of contents and also fixes its hash."""
        backup = self.fresh()
        manifest = self.store.read_manifest(backup.name)
        for name, value in changes.items():
            manifest[name] = value(manifest[name]) if callable(value) else value
        text = json.dumps(manifest)
        (backup / 'manifest.json').write_text(json.dumps({'sha256': hashlib.sha256(text.encode()).hexdigest(), 'manifest': text}))

    def test_the_list_of_contents(self):
        path = self.fresh() / 'manifest.json'
        path.write_text(path.read_text().replace('sample-helper', 'other-helper').replace('0.2', '0.1'))
        self.refused('list of contents')
        path.write_text(path.read_text()[:200])
        self.refused('list of contents')
        path.unlink()
        self.refused('no list of contents')

    def test_unsafe_names_are_refused(self):
        tenant = next(self.artifacts.iterdir()).name
        for name in ('../../outside', f'{tenant}/../../outside', '/etc/passwd', f'{tenant}//x', f'{tenant}/a\\..\\b', 'C:/x', f'{tenant}/', 'nobody/x',
                     f'{tenant}/a\x00b', f'{tenant}/./x', f'{tenant}/D:/Users/x', f'{tenant}/models/c:x', 7, None):
            with self.subTest(name):
                self.rewrite(files=lambda files: [{**files[0], 'path': name}, *files[1:]])  # noqa: B023
                self.refused('unsafe name' if isinstance(name, str) else 'list of contents')

    def test_other_changes_to_the_list_are_refused(self):
        for name, changes, reason in (
            ('another kind of file', {'format': 'something-else'}, 'not a ModelAnvil workspace backup'),
            ('a newer format', {'version': 2}, 'newer version'), ('a newer app', {'app_version': '99.0.0'}, 'newer version of ModelAnvil (99.0.0)'),
            ('a newer database', {'migrations': lambda names: [*names, 'jobs.9999_later']}, 'newer version'),
            ('a file left out', {'files': lambda files: files[1:]}, 'does not match'), ('a file twice', {'files': lambda files: [*files, files[0]]}, 'twice'),
            ('another file size', {'files': lambda files: [{**files[0], 'size': files[0]['size'] + 1}, *files[1:]]}, 'does not match'),
            ('other rows', {'row_counts': lambda counts: {**counts, 'jobs_job': 99}}, 'does not match'),
            ('says it is protected', {'protected': True}, 'list of contents'), ('an unknown secret', {'secrets': ['../key']}, 'list of contents'),
            ('a planted key', {'secrets': ['secret-key']}, 'brings a secret key'),
            ('a negative size', {'database': lambda entry: {**entry, 'size': -1}}, 'list of contents'), ('no files', {'files': None}, 'list of contents'),
        ):
            with self.subTest(name):
                self.rewrite(**changes)
                self.refused(reason)

    def test_a_good_backup_passes(self):
        self.fresh(PASSWORD)
        self.assertEqual(check.check_backup(self.folder, password=PASSWORD, home=self.home)['summary']['models'], 2)
        self.assertEqual(list(self.home.glob(f'{create.WORK}*')), [])


class InterruptedWorkTests(RestoreCase):
    def test_a_build_that_was_cut_off_can_be_carried_on(self):
        cut = run_in(self.home, BUILD, 'start')
        self.assertEqual((cut['status'], cut['step'], cut['claimed']), ('running', 'write', True))
        self.assertGreater(len(cut['examples']), 3)
        self.assertEqual(self.backup()['not_included']['running_builds'], [{'name': 'night-build', 'status': 'running', 'step': 'write'}])
        self.assertEqual(self.restore()['stopped']['builds'], ['night-build'])
        stopped = run_in(self.target, BUILD, 'look')
        self.assertEqual((stopped['status'], stopped['step'], stopped['claimed'], stopped['examples']), ('failed', 'write', False, cut['examples']))
        self.assertIn('restored from a backup', stopped['error'])
        done = run_in(self.target, BUILD, 'resume')
        self.assertEqual((done['status'], done['step']), ('running', 'train'))
        self.assertEqual(done['examples'][:len(cut['examples'])], cut['examples'])

    def test_running_jobs_are_stopped_and_other_computers_forgotten(self):
        self.sql("UPDATE jobs_job SET status = 'running', claimed_by_id = (SELECT id FROM jobs_worker LIMIT 1), lease_expires_at = '2099-01-01'")
        self.sql("UPDATE jobs_jobattempt SET status = 'running'")
        self.sql("UPDATE jobs_worker SET status = 'online', slots = 0")
        self.sql("UPDATE runners_trainingrun SET status = 'running'")
        self.sql("UPDATE runners_evaluationrun SET status = 'running'")
        self.sql("INSERT INTO jobs_deviceclaim (host_key, device_key, attempt_id) SELECT 'old-mac', 'mps:0', id FROM jobs_jobattempt LIMIT 1")
        self.backup()
        report = self.restore()
        self.assertEqual(len(report['stopped']['jobs']), 1)
        with closing(sqlite3.connect(self.target / 'modelanvil.db')) as database:
            def values(statement):
                return database.execute(statement).fetchall()
            self.assertEqual(values('SELECT status, claimed_by_id, lease_expires_at FROM jobs_job'), [('failed', None, None)])
            self.assertEqual(values('SELECT status FROM jobs_jobattempt'), [('expired',)])
            self.assertEqual(values('SELECT status, slots FROM jobs_worker'), [('offline', 1)])
            self.assertEqual(values('SELECT status FROM runners_trainingrun'), [('failed',)])
            self.assertEqual(values('SELECT status FROM runners_evaluationrun'), [('failed',)])
            self.assertEqual(values('SELECT COUNT(*) FROM jobs_deviceclaim'), [(0,)])
            self.assertEqual(values("SELECT COUNT(*) FROM budgets_budgetreservation WHERE state = 'reserved'"), [(0,)])
        # The workspace that was backed up goes on as it was.
        self.assertEqual(self.sql('SELECT status FROM jobs_job'), [('running',)])


class KilledRestoreTests(RestoreCase):
    def test_killing_the_restore_at_each_stage_leaves_the_workspace_in_use_alone(self):
        self.backup()
        before = self.everything(self.home)
        environment = {**os.environ, 'MODELANVIL_HOME': str(self.home), 'LOG_LEVEL': 'ERROR'}
        environment.pop('DJANGO_SECRET_KEY', None)
        work = self.root / f'{PARTIAL}restored'
        for stage, reached in {
            'the folder was made': work.is_dir,
            'files are being copied': (work / 'storage').is_dir,
            'the copy is being finished': (work / 'secret-key').is_file,
        }.items():
            with self.subTest(stage):
                child = subprocess.Popen([sys.executable, 'manage.py', 'restore_workspace', str(self.folder), '--into', str(self.target), '-v0'],
                                         cwd=ROOT, env=environment, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                deadline = time.monotonic() + 60
                while not reached() and child.poll() is None and time.monotonic() < deadline:
                    time.sleep(0.001)
                child.kill()
                child.wait()
                self.assertFalse(self.target.exists())
                self.assertEqual(self.everything(self.home), before)
                time.sleep(0.2)
                if work.exists():
                    shutil.rmtree(work, ignore_errors=True)
        self.assertEqual(self.restore()['summary']['models'], 2)


class Killed(BaseException):
    pass


class SwitchTests(SimpleTestCase):
    """The switch at a start of the desktop app, killed before and after every single step."""

    OLD = {'modelanvil.db': 'old rows', 'modelanvil.db-wal': 'old wal', 'secret-key': 'old key', 'desktop-key': 'old desktop key',
           'storage/artifacts/t/a': 'old file', 'storage/other': 'old other', 'updates/rollback/modelanvil.db': 'older rows', 'home-helper/enabled': ''}
    NEW = {'modelanvil.db': 'new rows', 'secret-key': 'new key', 'storage/artifacts/t/b': 'new file'}
    APP = {'port': '47860', 'logs/backend.log': 'log', 'updates/state.json': '{}', 'runtime/x': 'software'}

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def installation(self, name):
        data = self.root / name
        for base, files in ((data, {**self.OLD, **self.APP}), (data / 'restore' / 'ready', {**self.NEW, 'restored.json': '{}'})):
            for path, text in files.items():
                (base / path).parent.mkdir(parents=True, exist_ok=True)
                (base / path).write_text(text)
        desktop_restore.schedule(data, {'backup_id': 'x'})
        return data

    def files(self, folder, skip=('restore', 'previous-workspaces')):
        return {path.relative_to(folder).as_posix(): path.read_text() for path in folder.rglob('*')
                if path.is_file() and path.relative_to(folder).parts[0] not in skip}

    def previous(self, data):
        (folder,) = (data / 'previous-workspaces').iterdir()
        return self.files(folder)

    def killed_at_each_step(self, name, act):
        """Runs ``act`` again and again on fresh installations, killed after 0, 1, 2… steps, until it finishes."""
        real = os.replace
        for after in range(200):
            data = self.installation(f'{name}-{after}')
            left = [after]

            def replace(source, target):
                if left[0] == 0:  # noqa: B023
                    raise Killed
                left[0] -= 1  # noqa: B023
                real(source, target)

            try:
                with patch.object(os, 'replace', side_effect=replace):
                    act(data)
            except Killed:
                yield data
            else:
                self.assertGreater(after, 5)
                return
        self.fail('It never finished.')

    def test_the_switch_keeps_the_old_workspace_and_the_app_files(self):
        data = self.installation('plain')
        desktop_restore.apply(data)
        self.assertEqual(self.files(data), {**self.NEW, **self.APP})
        self.assertEqual(self.previous(data), self.OLD)
        self.assertIsNone(desktop_restore.outcome(data))  # not before ModelAnvil is running
        self.assertEqual(desktop_restore.previous_workspaces(data), [])
        desktop_restore.started(data)
        outcome = desktop_restore.outcome(data)
        self.assertEqual((outcome['result'], outcome['report']), ('restored', {'backup_id': 'x'}))
        self.assertIsNone(desktop_restore.pending(data))
        self.assertFalse((data / 'restore' / 'ready').exists())
        desktop_restore.apply(data)  # later starts change nothing
        self.assertEqual(self.previous(data), self.OLD)
        for name in ('..', '', outcome['previous'] + '/..'):
            self.assertFalse(desktop_restore.remove_previous(data, name))
        self.assertTrue(desktop_restore.remove_previous(data, outcome['previous']))
        self.assertEqual(self.files(data), {**self.NEW, **self.APP})

    def test_a_switch_killed_at_any_step_is_finished_by_the_next_start(self):
        for data in self.killed_at_each_step('switch', desktop_restore.apply):
            # Whatever moment it was: every old file still exists, in one place or the other.
            kept = {**self.files(data), **{name: text for folder in (data / 'previous-workspaces').glob('*') for name, text in self.files(folder).items()}}
            self.assertEqual({name: kept.get(name) for name in self.OLD}, self.OLD)
            desktop_restore.apply(data)
            desktop_restore.started(data)
            self.assertEqual(self.files(data), {**self.NEW, **self.APP})
            self.assertEqual(self.previous(data), self.OLD)

    def broken_start(self, data):
        desktop_restore.apply(data)
        desktop_restore.start_failed(data, RuntimeError('no such column'))
        desktop_restore.apply(data)

    def test_when_the_restored_workspace_does_not_start_the_old_one_comes_back(self):
        data = self.installation('broken')
        self.broken_start(data)
        self.assertEqual(self.files(data), {**self.OLD, **self.APP})
        outcome = desktop_restore.outcome(data)
        self.assertEqual((outcome['result'], outcome['previous']), ('failed', None))
        self.assertIn('no such column', outcome['reason'])
        self.assertEqual(list((data / 'restore').iterdir()), [data / 'restore' / 'outcome.json'])
        self.assertEqual(desktop_restore.previous_workspaces(data), [])

    def test_going_back_can_be_killed_at_any_step_too(self):
        for data in self.killed_at_each_step('back', self.broken_start):
            for _ in range(4):  # a start that is killed again and again never comes up
                desktop_restore.apply(data)
            self.assertEqual(self.files(data), {**self.OLD, **self.APP})
            self.assertEqual(desktop_restore.outcome(data)['result'], 'failed')

    def test_two_starts_that_never_finish_go_back(self):
        data = self.installation('silent')
        desktop_restore.apply(data)
        desktop_restore.apply(data)
        self.assertEqual(self.files(data)['modelanvil.db'], 'new rows')
        desktop_restore.apply(data)
        self.assertEqual(self.files(data), {**self.OLD, **self.APP})

    def test_a_file_that_cannot_be_moved_leaves_the_old_workspace_in_use(self):
        real = os.replace
        for number, name in enumerate(('storage', 'updates/rollback', 'ready/storage')):
            data = self.installation(f'locked-{number}')

            def replace(source, target):
                if Path(source).as_posix().endswith(name) and 'previous-workspaces' not in Path(source).as_posix():  # noqa: B023
                    if name != 'storage' or 'ready' not in Path(source).parts:  # noqa: B023
                        raise PermissionError(13, 'in use')
                real(source, target)

            with self.subTest(name), patch.object(os, 'replace', side_effect=replace), patch.object(time, 'sleep'), self.assertLogs('modelanvil.desktop_restore'):
                desktop_restore.apply(data)
                self.assertEqual(self.files(data), {**self.OLD, **self.APP})
                self.assertIn('in use', desktop_restore.outcome(data)['reason'])

    def test_a_restore_that_was_not_switched_to_can_be_dropped(self):
        data = self.installation('cancel')
        self.assertTrue(desktop_restore.cancel(data))
        desktop_restore.apply(data)
        self.assertEqual(self.files(data), {**self.OLD, **self.APP})
        data = self.installation('late')
        desktop_restore.apply(data)
        self.assertFalse(desktop_restore.cancel(data))


@unittest.skipUnless(find_spec('whitenoise') and find_spec('waitress'), 'needs requirements.desktop.txt')
class DesktopStartTests(RestoreCase):
    def test_the_desktop_app_starts_on_the_restored_workspace(self):
        """The real launcher: a local checkout's workspace becomes the desktop app's own."""
        self.backup()
        data = self.root / 'desktop'
        dist = self.root / 'dist'
        dist.mkdir()
        (dist / 'index.html').write_text('<html></html>')
        restore.prepare_for_desktop(data, self.folder)
        environment = {**os.environ, 'MODELANVIL_WEB_DIST': str(dist), 'MODELANVIL_OFFLINE': '1', 'MODELANVIL_DESKTOP_TRAINING_DEVICE': 'off'}
        environment.pop('DJANGO_SECRET_KEY', None)
        with open(self.root / 'desktop.log', 'w') as errors:
            child = subprocess.Popen([sys.executable, '-m', 'modelanvil.desktop', '--data-dir', str(data)], cwd=ROOT, env=environment,
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errors, text=True)
        try:
            line = next((line for line in child.stdout if line.startswith('MODELANVIL_DESKTOP_READY ')), None)
            self.assertIsNotNone(line, (self.root / 'desktop.log').read_text()[-3000:])
            ready = json.loads(line.split(' ', 1)[1])
            with closing(sqlite3.connect(data / 'modelanvil.db')) as database:
                project = database.execute('SELECT id FROM identity_project').fetchone()[0]
            request = urllib.request.Request(f'{ready["url"]}api/v1/deployments/', headers={
                'Authorization': f'Bearer {ready["token"]}', 'X-Project-ID': str(project)})
            with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=30) as response:
                self.assertIn('sample-helper', response.read().decode())
        finally:
            child.stdin.close()
            child.wait(20)
            child.stdout.close()
        self.assertEqual(desktop_restore.outcome(data)['result'], 'restored')
