"""The desktop backend launcher: first-run workspace, key rotation and port reuse."""
import os
import socket
import stat
import tempfile
from pathlib import Path
from unittest import mock

from django.test import TestCase

from modelanvil import desktop
from modelanvil.identity.models import ApiKey, Membership, Project, Role, Tenant, User, hash_api_key


class EnsureWorkspaceTests(TestCase):
    def setUp(self):
        self.data_dir = Path(tempfile.mkdtemp())

    def test_first_run_creates_a_private_owner_workspace_and_key(self):
        token = desktop.ensure_workspace(self.data_dir)
        user = User.objects.get(email='you@desktop.modelanvil.local')
        self.assertFalse(user.has_usable_password())
        membership = Membership.objects.get(user=user)
        self.assertEqual(membership.role, Role.OWNER)
        self.assertTrue(Project.objects.filter(tenant_id=membership.tenant_id).exists())
        key = ApiKey.objects.get(secret_hash=hash_api_key(token))
        self.assertEqual((key.role, key.is_active, key.tenant_id), (Role.OWNER, True, membership.tenant_id))
        key_file = self.data_dir / 'desktop-key'
        self.assertEqual(key_file.read_text(), token)
        if os.name == 'posix':
            self.assertEqual(stat.S_IMODE(key_file.stat().st_mode), 0o600)

    def test_later_runs_reuse_the_workspace_and_key(self):
        first = desktop.ensure_workspace(self.data_dir)
        second = desktop.ensure_workspace(self.data_dir)
        self.assertEqual(first, second)
        self.assertEqual(Tenant.objects.count(), 1)
        self.assertEqual(ApiKey.objects.count(), 1)

    def test_a_revoked_key_is_replaced_and_old_keys_deactivated(self):
        first = desktop.ensure_workspace(self.data_dir)
        ApiKey.objects.filter(secret_hash=hash_api_key(first)).update(is_active=False)
        second = desktop.ensure_workspace(self.data_dir)
        self.assertNotEqual(first, second)
        self.assertEqual(list(ApiKey.objects.filter(is_active=True).values_list('secret_hash', flat=True)), [hash_api_key(second)])

    def test_a_tampered_key_file_does_not_grant_access(self):
        desktop.ensure_workspace(self.data_dir)
        (self.data_dir / 'desktop-key').write_text('mkv_not_a_real_key')
        token = desktop.ensure_workspace(self.data_dir)
        self.assertNotEqual(token, 'mkv_not_a_real_key')
        self.assertTrue(ApiKey.objects.filter(secret_hash=hash_api_key(token), is_active=True).exists())


class EnvironmentTests(TestCase):
    def test_writable_state_moves_to_the_data_folder(self):
        data_dir = Path(tempfile.mkdtemp())
        with mock.patch.dict(os.environ, {}, clear=False):
            desktop.configure_environment(data_dir)
            self.assertEqual(os.environ['MODELANVIL_HOME'], str(data_dir))
            self.assertEqual(os.environ['DJANGO_DEBUG'], '0')
            self.assertEqual(os.environ['MODELANVIL_SELF_SERVICE_ACCOUNTS'], '0')
            secret = os.environ['DJANGO_SECRET_KEY']
            self.assertGreater(len(secret), 40)
            desktop.configure_environment(data_dir)
            self.assertEqual(os.environ['DJANGO_SECRET_KEY'], secret, 'the secret key persists across launches')


class PortTests(TestCase):
    def test_the_remembered_port_is_reused_and_a_busy_one_skipped(self):
        data_dir = Path(tempfile.mkdtemp())
        port = desktop.choose_port(data_dir, None)
        self.assertEqual(desktop.choose_port(data_dir, None), port)
        with socket.socket() as busy:
            busy.bind(('127.0.0.1', port))
            other = desktop.choose_port(data_dir, None)
        self.assertNotEqual(other, port)
        self.assertEqual((data_dir / 'port').read_text(), str(other))

    def test_an_explicit_port_wins(self):
        self.assertEqual(desktop.choose_port(Path(tempfile.mkdtemp()), 51234), 51234)
