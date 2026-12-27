"""Model copies must not fill the disk: one at a time, only with room to spare, and none left behind."""
import hashlib
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
from unittest import skipIf
from unittest.mock import patch
import uuid

from django.test import SimpleTestCase, TestCase

from modelanvil.runners import disk_space, inference
from modelanvil.runners.training import hf_runtime

GB = 10**9


class TemporaryFolder:
    """Point every temporary file of this test at its own folder."""

    def setUp(self):
        super().setUp()
        folder = tempfile.TemporaryDirectory(); self.addCleanup(folder.cleanup)
        self.temp = Path(folder.name)
        active = patch.object(tempfile, 'tempdir', folder.name); active.start(); self.addCleanup(active.stop)

    def copies(self):
        return sorted(path.name for path in self.temp.glob('modelanvil-copy-*'))


class CopyTests(TemporaryFolder, SimpleTestCase):
    def test_a_copy_must_leave_room_for_everything_else(self):
        for needed, free, fits in ((3 * GB, 5 * GB, True), (3 * GB, 5 * GB - 1, False), (100, 200, True), (100, 199, False)):
            with self.subTest(needed=needed, free=free), \
                 patch('modelanvil.runners.disk_space.shutil.disk_usage', return_value=SimpleNamespace(free=free)):
                if fits:
                    disk_space.require(needed, self.temp)
                else:
                    with self.assertRaisesMessage(ValueError, 'must stay free'):
                        disk_space.require(needed, self.temp)

    def test_copies_are_written_one_at_a_time(self):
        writing, most, problems = [], [], []

        def copy():
            try:
                with disk_space.model_folder('model') as folder, disk_space.copying(1, folder):
                    writing.append(1); most.append(len(writing))
                    time.sleep(0.05)
                    writing.pop()
            except Exception as exc:
                problems.append(exc)
        threads = [threading.Thread(target=copy) for _ in range(5)]
        [thread.start() for thread in threads]; [thread.join() for thread in threads]
        self.assertEqual((problems, most), ([], [1] * 5))
        self.assertEqual(self.copies(), [])

    def test_two_finished_copies_can_be_used_together(self):
        with disk_space.model_folder('model') as first:
            with disk_space.copying(1, first):
                pass
            with disk_space.model_folder('model') as second, disk_space.copying(1, second):
                self.assertTrue(first.is_dir() and second.is_dir())

    def test_waiting_for_another_copy_ends_with_a_reason(self):
        with disk_space.copying(1, self.temp), patch.object(disk_space, 'WAIT_SECONDS', 0):
            with self.assertRaisesMessage(ValueError, 'still being copied'):
                with disk_space.copying(1, self.temp):
                    pass

    @skipIf(os.name == 'nt', 'Windows cannot lock a folder')
    def test_only_copies_of_stopped_processes_are_removed(self):
        script = ('import sys, tempfile, time\nfrom modelanvil.runners import disk_space\ntempfile.tempdir = sys.argv[1]\n'
                  'with disk_space.model_folder("model") as folder:\n (folder / "weights").write_bytes(b"x")\n print(folder.name, flush=True)\n time.sleep(60)\n')
        child = subprocess.Popen([sys.executable, '-c', script, str(self.temp)], stdout=subprocess.PIPE, text=True)
        self.addCleanup(child.stdout.close); self.addCleanup(child.wait); self.addCleanup(child.kill)
        name = child.stdout.readline().strip()
        someone_elses = self.temp / 'other-folder'; someone_elses.mkdir()
        long_ago = time.time() - 3600
        for path in (self.temp / name, someone_elses):
            os.utime(path, (long_ago, long_ago))
        self.assertEqual((disk_space.remove_leftovers(), self.copies()), (0, [name]))  # still in use
        child.kill(); child.wait()
        with disk_space.copying(1, self.temp):
            self.assertEqual(self.copies(), [])
        self.assertTrue(someone_elses.is_dir())

    @skipIf(os.name == 'nt', 'Windows cannot lock a folder')
    def test_a_folder_made_a_moment_ago_and_a_link_are_left_alone(self):
        (self.temp / 'modelanvil-copy-new').mkdir()
        target = self.temp / 'mine'; target.mkdir()
        (self.temp / 'modelanvil-copy-link').symlink_to(target)
        os.utime(target, (0, 0))
        self.assertEqual(disk_space.remove_leftovers(), 0)
        self.assertTrue(target.is_dir())


class CheckTests(TemporaryFolder, TestCase):
    def setUp(self):
        super().setUp()
        from django.conf import settings
        from django.test import override_settings
        from modelanvil.core.tenancy import set_active_tenant
        from modelanvil.identity.models import Project, Team, Tenant
        root = tempfile.TemporaryDirectory(); self.addCleanup(root.cleanup)
        override = override_settings(MODELANVIL={**settings.MODELANVIL, 'artifact_root': root.name, 'artifact_backend': 'filesystem'})
        override.enable(); self.addCleanup(override.disable)
        self.tenant = Tenant.objects.create(slug='copies', name='Copies')
        set_active_tenant(self.tenant.pk); self.addCleanup(set_active_tenant, None)
        team = Team.objects.create(tenant_id=self.tenant.pk, name='Team', slug='copies')
        self.project = Project.objects.create(tenant_id=self.tenant.pk, team=team, name='A', slug='a')
        raw = b'weights'
        self.artifact = hf_runtime.Artifact.all_objects.create(tenant_id=self.tenant.pk, project_id=self.project.pk, storage_location_id='local',
            object_key=f'copies/{uuid.uuid4()}', sha256=hashlib.sha256(raw).hexdigest(), byte_size=len(raw), media_type='application/octet-stream')
        hf_runtime.upload_staged_artifact(self.artifact, io.BytesIO(raw), backend=hf_runtime.artifact_storage_backend())
        self.path = hf_runtime.artifact_storage_backend()._path(self.tenant.pk, self.artifact.object_key, create_parent=False)
        self.files = {'model.safetensors': hf_runtime.file_ref(self.artifact)}

    def once(self):
        inference.verified_once(self.files, self.tenant.pk, self.project.pk, hf_runtime.check_files)

    def test_checking_a_model_writes_nothing_and_still_finds_changed_bytes(self):
        with patch.object(disk_space, 'model_folder', side_effect=AssertionError('a check must not copy')):
            self.once()
            self.path.write_bytes(b'changed')  # same length
            with self.assertRaisesMessage(ValueError, 'checksum'):
                self.once()

    def test_listing_models_reads_no_weights_but_notices_missing_or_cut_files(self):
        with inference.listing_models():
            with patch.object(hf_runtime, '_read_verified', side_effect=AssertionError('a list must not read weights')):
                self.once()
            self.path.write_bytes(b'cut')
            with self.assertRaisesMessage(ValueError, 'size changed'):
                self.once()
            self.path.unlink()
            with self.assertRaisesMessage(ValueError, 'restore the committed'):
                self.once()
