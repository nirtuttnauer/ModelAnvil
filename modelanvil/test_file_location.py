"""Keeping the large files in a folder on another drive: the move, a start that is killed, and an unplugged drive."""
from __future__ import annotations

import errno
import io
import json
import shutil
import tempfile
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from django.core.management import CommandError, call_command
from django.test import SimpleTestCase, override_settings

from modelanvil import desktop_backups, desktop_files, desktop_restore, file_location
from modelanvil.artifacts.storage import LocalArtifactStorage
from modelanvil.identity.models import Role
from modelanvil.ops.test_workspace_restore import LOOK, RestoreCase, run_in
from modelanvil.runners import disk_space
from modelanvil.runners.training import hf_runtime, managed
from modelanvil.test_desktop_backups import DesktopBackupCase

URL = '/api/v1/desktop/files/'

# Ask a real model while its drive is gone: a new question, a streamed one, and a second one in a process where it answered before.
CHAT_AWAY = '''
import json, os
from django.conf import settings
from scripts import upgrade_sample
api, _, _ = upgrade_sample.connect()
folder = settings.MODELANVIL_FILES_FOLDER
gone = folder.with_name("unplugged")

def ask(**options):
    reply = api.client.post("/api/v1/inference/chat/completions", json.dumps({"model": "sample-helper", "messages": [{"role": "user", "content": "Hi"}],
        "max_tokens": 2, "device": "cpu", **options}), content_type="application/json", **api.headers)
    error = reply.json()["error"]
    assert error["details"][0]["code"] == "files_away", error
    return [reply.status_code, error["message"]]

os.rename(folder, gone)
found = [ask(), ask(stream=True)]
os.rename(gone, folder)
upgrade_sample.answer(api)
os.rename(folder, gone)
found.append(ask())
os.rename(gone, folder)
print(json.dumps(found))
'''


def contents(root: Path) -> dict[str, bytes]:
    return {path.relative_to(root).as_posix(): path.read_bytes() for path in root.rglob('*') if path.is_file()} if root.exists() else {}


class MoveCase(SimpleTestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve() / 'computer'
        self.root.mkdir()
        self.fill()

    def fill(self):
        self.home, self.drive = self.root / 'home', self.root / 'Drive'
        self.artifacts = self.home / 'storage/artifacts'
        self.drive.mkdir()
        for name, data in (('storage/artifacts/t/model.safetensors', b'weights' * 1000), ('storage/artifacts/t/poetry.lock', b'a stored upload'),
                           ('data/smollm2-135m-instruct/model.safetensors', b'starter'), ('data/my-own-notes.txt', b'mine'),
                           ('storage/opencode-sealing-key', b'key'), ('modelanvil.db', b'db')):
            (self.home / name).parent.mkdir(parents=True, exist_ok=True)
            (self.home / name).write_bytes(data)
        self.before = contents(self.home)
        self.folder = self.drive / 'ModelAnvil files'

    def start(self):
        file_location.apply(self.home)
        file_location.remove_old(self.home)

    def move(self):
        file_location.prepare(self.home, self.drive)
        self.start()


class MoveTests(MoveCase):
    def test_large_files_move_and_everything_else_stays(self):
        file_location.prepare(self.home, self.drive)
        self.assertIsNone(file_location.location(self.home))
        self.assertEqual({name: data for name, data in contents(self.home).items() if name != file_location.JOURNAL}, self.before)
        self.start()
        self.assertEqual(file_location.location(self.home)['folder'], str(self.folder))
        moved = contents(self.folder)
        moved.pop(file_location.MARKER)
        self.assertEqual(moved, {'artifacts/t/model.safetensors': b'weights' * 1000, 'artifacts/t/poetry.lock': b'a stored upload',
                                 'starter-models/smollm2-135m-instruct/model.safetensors': b'starter'})
        self.assertEqual({name: data for name, data in contents(self.home).items() if not name.startswith('file-')},
                         {name: self.before[name] for name in ('data/my-own-notes.txt', 'storage/opencode-sealing-key', 'modelanvil.db')})
        self.assertEqual((file_location.outcome(self.home)['result'], file_location.outcome(self.home)['left_behind']), ('moved', None))

    def test_moving_back_restores_the_same_files(self):
        self.move()
        file_location.prepare(self.home, None)
        self.start()
        self.assertEqual({name: data for name, data in contents(self.home).items() if name != file_location.OUTCOME}, self.before)
        self.assertEqual(list(self.drive.iterdir()), [])

    def test_from_one_drive_to_another(self):
        self.move()
        other = self.root / 'Other'
        other.mkdir()
        file_location.prepare(self.home, other)
        self.start()
        self.assertEqual(list(self.drive.iterdir()), [])
        self.assertEqual((other / 'ModelAnvil files/artifacts/t/model.safetensors').read_bytes(), b'weights' * 1000)

    def test_what_changed_before_the_restart_is_followed(self):
        file_location.prepare(self.home, self.drive)
        (self.artifacts / 't/poetry.lock').unlink()
        (self.artifacts / 't/new').write_bytes(b'new')
        (self.artifacts / 't/.upload-half').write_bytes(b'half')
        self.start()
        self.assertEqual(sorted(contents(self.folder / 'artifacts')), ['t/model.safetensors', 't/new'])

    def test_a_kill_at_any_write_loses_nothing(self):
        class Killed(BaseException):
            pass

        wanted = {name: data for name, data in self.before.items() if name.startswith('storage/artifacts/')}
        for stop_at in range(1, 8):
            with self.subTest(stop_at=stop_at):
                shutil.rmtree(self.root)
                self.root.mkdir()
                self.fill()
                count = 0

                def count_down(real):
                    def call(*args, **extra):
                        nonlocal count
                        count += 1
                        if count == stop_at:  # noqa: B023
                            raise Killed
                        return real(*args, **extra)
                    return call

                file_location.prepare(self.home, self.drive)
                with patch.object(file_location, '_write', count_down(file_location._write)), \
                        patch.object(file_location.shutil, 'rmtree', count_down(shutil.rmtree)):
                    try:
                        self.start()
                    except Killed:
                        pass
                self.start()
                now = file_location.location(self.home)
                self.assertEqual({f'storage/artifacts/{name}': data for name, data in contents(Path(now['folder']) / 'artifacts').items()}, wanted)
                self.assertEqual(contents(self.artifacts), {})
                self.assertIsNone(file_location.journal(self.home))

    def test_a_copy_cut_short_is_thrown_away(self):
        file_location.prepare(self.home, self.drive)
        file_location._write(self.home / file_location.JOURNAL, {**file_location.journal(self.home), 'state': 'copying'})
        self.start()
        self.assertEqual(file_location.outcome(self.home)['result'], 'failed')
        self.assertEqual((contents(self.artifacts), list(self.drive.iterdir())),
                         ({name.removeprefix('storage/artifacts/'): data for name, data in self.before.items() if name.startswith('storage/artifacts/')}, []))

    def test_stopping_and_dropping_leave_the_drive_as_it_was(self):
        with self.assertRaises(file_location.MoveStopped):
            file_location.prepare(self.home, self.drive, stop=lambda: True)
        self.assertEqual((list(self.drive.iterdir()), contents(self.home)), ([], self.before))
        file_location.prepare(self.home, self.drive)
        self.assertTrue(file_location.cancel(self.home))
        self.assertEqual((list(self.drive.iterdir()), contents(self.home)), ([], self.before))

    def test_a_drive_that_reads_back_something_else_is_refused(self):
        with patch.object(file_location, '_digest', return_value='0' * 64), self.assertRaisesMessage(file_location.MoveError, 'did not read back'):
            file_location.prepare(self.home, self.drive)
        self.assertEqual((list(self.drive.iterdir()), contents(self.home)), ([], self.before))

    def test_refusals_change_nothing(self):
        link = self.artifacts / 'link'
        for chosen, words, free in ((self.drive, 'has 1.0 GB free', 10**9), (self.home / 'storage', 'own data', 10**12), (self.root / 'gone', 'not a folder', 10**12),
                                    (None, 'already on this computer', 10**12)):
            with self.subTest(words), patch.object(file_location.shutil, 'disk_usage', return_value=SimpleNamespace(free=free)), \
                    self.assertRaisesMessage(file_location.MoveError, words):
                file_location.prepare(self.home, chosen)
        link.symlink_to(self.drive)
        with self.assertRaisesMessage(file_location.MoveError, 'is a link'):
            file_location.prepare(self.home, self.drive)
        link.unlink()
        self.assertEqual((list(self.drive.iterdir()), contents(self.home)), ([], self.before))

    def test_a_full_drive_during_the_copy(self):
        with patch.object(file_location, '_copy', side_effect=OSError(errno.ENOSPC, 'No space')), self.assertRaisesMessage(file_location.MoveError, 'not enough free space'):
            file_location.prepare(self.home, self.drive)
        self.assertEqual((list(self.drive.iterdir()), contents(self.home)), ([], self.before))

    def test_a_restart_without_the_drive_waits_for_it(self):
        file_location.prepare(self.home, self.drive)
        self.drive.rename(self.root / 'Unplugged')
        self.start()
        self.assertIsNone(file_location.location(self.home))
        self.assertTrue(contents(self.artifacts))
        (self.root / 'Unplugged').rename(self.drive)
        self.start()
        self.assertEqual(file_location.location(self.home)['folder'], str(self.folder))

    def test_old_files_stay_while_the_new_ones_cannot_be_seen(self):
        file_location.prepare(self.home, self.drive)
        file_location.apply(self.home)
        self.drive.rename(self.root / 'Unplugged')
        file_location.remove_old(self.home)
        self.assertTrue(contents(self.artifacts))

    def test_a_folder_of_another_installation_is_left_alone(self):
        self.folder.mkdir()
        (self.folder / 'theirs').write_bytes(b'x')
        self.move()
        self.assertEqual(file_location.location(self.home)['folder'], str(self.drive / 'ModelAnvil files 2'))
        self.assertEqual(contents(self.folder), {'theirs': b'x'})

    def test_a_drive_that_comes_back_under_another_name_is_found(self):
        self.move()
        self.assertFalse(file_location.find_again(self.home, self.drive))  # it is connected
        renamed = self.root / 'Drive 1'
        self.drive.rename(renamed)
        self.drive.mkdir()
        self.assertFalse(file_location.find_again(self.home, self.drive))
        self.assertTrue(file_location.find_again(self.home, renamed))
        self.assertEqual(file_location.location(self.home)['folder'], str(renamed / 'ModelAnvil files'))

    def test_a_damaged_note_never_falls_back_to_an_empty_store(self):
        self.move()
        (self.home / file_location.LOCATION).write_text('{half')
        with self.assertRaisesMessage(file_location.MoveError, 'can\'t be read'):
            file_location.location(self.home)

    def test_the_starter_models_are_the_ones_training_downloads(self):
        names = {source['repo_id'].split('/')[-1].lower() for source in (hf_runtime.GUIDED_SOURCE, hf_runtime.LARGE_GUIDED_SOURCE)}
        self.assertEqual({name.split('/')[1] for name in file_location.PIECES if name.startswith('starter-models/')}, names)
        with override_settings(MODELANVIL_FILES_FOLDER=self.folder, MODELANVIL_HOME=self.home, MODELANVIL_LOCAL_MODEL_DIR=''):
            self.assertEqual(managed.model_directory(hf_runtime.GUIDED_SOURCE), self.folder / 'starter-models/smollm2-135m-instruct')

    def test_a_replaced_workspace_is_deleted_together_with_its_files(self):
        self.move()
        previous = self.home / 'previous-workspaces/old'
        previous.mkdir(parents=True)
        (self.home / file_location.LOCATION).rename(previous / file_location.LOCATION)
        away = self.root / 'Unplugged'
        self.drive.rename(away)
        with self.assertRaises(file_location.FilesAway):
            desktop_restore.remove_previous(self.home, 'old')
        self.assertTrue(previous.exists())
        away.rename(self.drive)
        self.assertTrue(desktop_restore.remove_previous(self.home, 'old'))
        self.assertEqual((list(self.drive.iterdir()), previous.exists()), ([], False))


class StoreTests(MoveCase):
    def setUp(self):
        super().setUp()
        self.move()
        override = override_settings(MODELANVIL_FILES_FOLDER=self.folder, MODELANVIL_TEMPORARY_FOLDER=self.folder / 'temporary')
        override.enable()
        self.addCleanup(override.disable)
        self.store, self.tenant = LocalArtifactStorage(self.folder / 'artifacts'), uuid.uuid4()

    def test_an_unplugged_drive_is_named_and_nothing_is_written_in_its_place(self):
        self.store.put(self.tenant, 'a', io.BytesIO(b'a'))
        shutil.rmtree(self.folder)
        self.folder.mkdir()  # an empty folder where the drive used to be
        for call in (lambda: self.store.put(self.tenant, 'b', io.BytesIO(b'b')), lambda: self.store.open(self.tenant, 'a'),
                     lambda: self.store.delete(self.tenant, 'a'), lambda: self.store.abandoned(self.tenant, before=1)):
            with self.assertRaisesMessage(file_location.FilesAway, 'not connected'):
                call()
        with self.assertRaises(file_location.FilesAway), disk_space.model_folder('model'):
            pass
        self.assertEqual(list(self.folder.iterdir()), [])

    def test_a_drive_without_hard_links_stores_files_and_still_never_overwrites(self):
        with patch('modelanvil.artifacts.storage.os.link', side_effect=OSError(errno.EPERM, 'Operation not permitted')):
            self.store.put(self.tenant, 'a', io.BytesIO(b'first'))
            with self.assertRaises(FileExistsError):
                self.store.put(self.tenant, 'a', io.BytesIO(b'second'))
        self.assertEqual(contents(self.folder / 'artifacts' / str(self.tenant)), {'a': b'first'})

    def test_model_copies_go_to_the_same_drive(self):
        with disk_space.model_folder('model') as folder:
            self.assertEqual(folder.parent, self.folder / 'temporary')

    def test_a_drive_without_hard_links_is_remembered(self):
        with patch.object(file_location.os, 'link', side_effect=OSError(errno.ENOTSUP, 'x')):
            self.assertIs(file_location._links(self.folder), False)
        self.assertIs(file_location._links(self.folder), True)


class RealWorkspaceTests(RestoreCase):
    def test_a_moved_model_answers_the_same(self):
        file_location.prepare(self.home, self.root)
        file_location.apply(self.home)
        file_location.remove_old(self.home)
        self.assertFalse(self.artifacts.exists())
        found = run_in(self.home, LOOK, json.dumps(self.facts))
        self.assertEqual(found['answer'], self.facts['answer'])
        self.assertEqual(run_in(self.home, CHAT_AWAY), [[503, file_location.AWAY]] * 3)


class EndpointTests(DesktopBackupCase):
    def setUp(self):
        super().setUp()
        available = patch.object(desktop_files, 'available', return_value=True)
        available.start()
        self.addCleanup(available.stop)

    def ask(self, expect=202, headers=None, **body):
        response = self.client.post(URL, json.dumps(body), content_type='application/json', **(headers or self.headers))
        self.assertEqual(response.status_code, expect, response.content)
        return response.json()

    def files(self):
        operation = desktop_backups.current()
        if operation:
            operation.thread.join(60)
        return self.client.get(URL, **self.headers).json()

    def test_who_may_use_it(self):
        self.assertEqual(self.client.get(URL, **self.key(Role.ENGINEER)).status_code, 403)
        self.assertEqual(self.client.get(URL, **self.key(Role.OWNER, self.project)).status_code, 403)
        admin = self.key(Role.ADMIN)
        self.assertIs(self.client.get(URL, **admin).json()['can_move'], False)
        self.ask(403, admin, action='move')
        self.ask(400, action='move', folder=str(self.drive))
        self.ask(400, action='apply')
        with patch.object(desktop_files, 'available', return_value=False):
            self.assertEqual(self.client.get(URL, **self.headers).json(), {'available': False})
            self.ask(404, action='move')

    def test_choose_copy_and_restart(self):
        self.shell(self.drive)
        self.ask(action='move')
        found = self.files()
        self.assertEqual((found['operation']['state'], found['ready']['folder']), ('done', str((self.drive / 'ModelAnvil files').resolve())))
        self.assertIsNone(self.look()['operation'])  # not a backup
        with patch.object(desktop_backups, 'working', return_value='A build is working.'):
            self.assertIn('A build is working.', json.dumps(self.ask(409, action='restart')))
        self.ask(action='restart')
        self.files()
        self.assertEqual(json.loads((self.home / 'backups/request.json').read_text())['action'], 'restart')
        file_location.apply(self.home)
        file_location.remove_old(self.home)
        with override_settings(MODELANVIL_FILES_FOLDER=self.drive / 'ModelAnvil files'):
            found = self.files()
            self.assertEqual((found['connected'], found['outcome']['result'], found['ready']), (True, 'moved', None))
            self.drive.rename(self.root / 'Unplugged')
            found = self.files()
            self.assertEqual((found['connected'], found['bytes'], found['free_bytes']), (False, None, None))

    def test_a_copy_can_be_dropped(self):
        self.shell(self.drive)
        self.ask(action='move')
        self.assertTrue(self.files()['ready'])
        self.assertIsNone(self.ask(action='cancel_move')['ready'])
        self.assertEqual(list(self.drive.iterdir()), [])

    def test_a_checkout_shows_the_command(self):
        with override_settings(MODELANVIL_DESKTOP=False):
            found = self.files()
            self.assertEqual((found['can_move'], found['command']), (False, desktop_files.COMMAND))
            file_location.prepare(self.home, self.drive)
            self.assertEqual(self.files()['ready']['folder'], str((self.drive / 'ModelAnvil files').resolve()))
            self.assertIn('move_files', json.dumps(self.ask(400, action='move')))


class CommandTests(MoveCase):
    def run_command(self, *args, **options):
        out = io.StringIO()
        with override_settings(MODELANVIL_HOME=self.home), patch.object(desktop_files, 'available', return_value=True):
            call_command('move_files', *args, stdout=out, **options)
        return out.getvalue()

    def test_the_whole_way(self):
        self.assertIn(str(self.home), self.run_command())
        self.assertIn('copied and checked', self.run_command(str(self.drive)))
        self.assertIn('copy is ready', self.run_command())
        self.assertIn(str(self.folder), self.run_command(finish=True))
        self.assertFalse(self.artifacts.exists())
        self.run_command(back=True)
        self.assertIn('was deleted', self.run_command(cancel=True))
        self.drive.rename(self.root / 'Unplugged')
        with self.assertRaisesMessage(CommandError, 'not connected'):
            self.run_command()
