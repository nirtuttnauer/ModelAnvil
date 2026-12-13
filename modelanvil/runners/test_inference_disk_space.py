"""Chat loads copy the model first; a full disk must be reported as such (and survive the chat view's error mapping)."""
import errno
from types import SimpleNamespace
from unittest.mock import patch

from django.test import SimpleTestCase

from modelanvil.runners import inference

ARTIFACT = SimpleNamespace(byte_size=3_400_000_000)


class StagedSnapshotDiskTests(SimpleTestCase):
    def stage(self, free, copy=lambda *a: None):
        with patch.object(inference, 'verified_artifact', return_value=ARTIFACT), \
             patch.object(inference, 'copy_verified', side_effect=copy), \
             patch('modelanvil.runners.disk_space.shutil.disk_usage', return_value=SimpleNamespace(free=free)):
            with inference.staged_snapshot({'model.safetensors': {'artifact_id': 'a'}}, 't', 'p'):
                pass

    def test_too_little_space_is_a_readable_value_error(self):
        with self.assertRaisesMessage(ValueError, 'needs about 3.4 GB'):
            self.stage(free=10**9)

    def test_running_out_while_copying_is_a_readable_value_error(self):
        def full(*args):
            raise OSError(errno.ENOSPC, 'No space left on device')
        with self.assertRaisesMessage(ValueError, 'Not enough free disk space'):
            self.stage(free=10**12, copy=full)

    def test_other_copy_errors_are_unchanged(self):
        def broken(*args):
            raise PermissionError(errno.EACCES, 'denied')
        with self.assertRaises(PermissionError):
            self.stage(free=10**12, copy=broken)

    def test_enough_space_loads(self):
        self.stage(free=10**12)
