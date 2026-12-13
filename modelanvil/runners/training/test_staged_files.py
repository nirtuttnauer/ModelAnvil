"""Loading a model copies its files first; a full disk must say so instead of blaming the stored artifact."""
import errno
import io
from types import SimpleNamespace
from unittest.mock import patch

from django.test import SimpleTestCase

from modelanvil.runners.training import hf_runtime

ARTIFACT = SimpleNamespace(byte_size=4, sha256='x', object_key='k')


class Backend:
    root = '/artifacts'

    def __init__(self, source=None):
        self.source = source

    def open(self, tenant, key):
        return self.source or io.BytesIO(b'abcd')


class StagedFilesDiskTests(SimpleTestCase):
    def stage(self, backend, free):
        with patch.object(hf_runtime, '_artifact', return_value=ARTIFACT), \
             patch.object(hf_runtime, 'artifact_storage_backend', return_value=backend), \
             patch('modelanvil.runners.disk_space.shutil.disk_usage', return_value=SimpleNamespace(free=free)):
            with hf_runtime.staged_files({'config.json': 'ref'}, 't', 'p'):
                pass

    def test_too_little_space_is_reported_before_copying(self):
        with self.assertRaisesMessage(ValueError, 'Not enough free disk space to load the model'):
            self.stage(Backend(), free=1)

    def test_running_out_while_copying_is_reported_as_disk_space(self):
        class Full(io.BytesIO):
            def read(self, n=-1):
                raise OSError(errno.ENOSPC, 'No space left on device')
        with self.assertRaisesMessage(ValueError, 'Not enough free disk space'):
            self.stage(Backend(Full()), free=10**12)

    def test_a_missing_artifact_keeps_its_own_message(self):
        class Missing(Backend):
            def open(self, tenant, key):
                raise FileNotFoundError(key)
        with self.assertRaisesMessage(ValueError, 'Model artifact bytes are unavailable'):
            self.stage(Missing(), free=10**12)
