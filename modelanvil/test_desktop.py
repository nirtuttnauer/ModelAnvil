"""The desktop backend launcher: first-run workspace, key rotation and port reuse."""
import os
import socket
import stat
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from django.test import TestCase, override_settings
from rest_framework.test import APIClient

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
        with socket.create_server(('127.0.0.1', port)):
            other = desktop.choose_port(data_dir, None)
        self.assertNotEqual(other, port)
        self.assertEqual((data_dir / 'port').read_text(), str(other))

    @unittest.skipIf(os.name == 'nt', 'Windows does not keep closed connections on the port')
    def test_a_port_that_was_in_use_a_moment_ago_is_kept(self):
        with socket.create_server(('127.0.0.1', 0)) as server:
            port = server.getsockname()[1]
            client = socket.create_connection(('127.0.0.1', port))
            served, _ = server.accept()
            served.close()  # the server's side closes first, as when the app restarts
            client.close()
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / 'port').write_text(str(port))
            self.assertEqual(desktop.choose_port(Path(folder), None), port)

    def test_an_explicit_port_wins(self):
        self.assertEqual(desktop.choose_port(Path(tempfile.mkdtemp()), 51234), 51234)


class TrainingRuntimeTests(TestCase):
    """The optional training runtime the desktop app installs on request."""

    def setUp(self):
        from modelanvil.core.tenancy import reset_context
        from modelanvil.identity.models import generate_api_key
        reset_context()
        self.home = Path(tempfile.mkdtemp())
        self.tenant = Tenant.objects.create(name='Desktop', slug='desktop-runtime')
        self.clients = {}
        for role in (Role.OWNER, Role.VIEWER):
            secret, hashed = generate_api_key()
            ApiKey.objects.create(tenant=self.tenant, name=role, role=role, secret_hash=hashed)
            client = APIClient()
            client.credentials(HTTP_AUTHORIZATION=f'Bearer {secret}')
            self.clients[role] = client

    def desktop(self):
        return override_settings(MODELANVIL_DESKTOP=True, MODELANVIL_HOME=self.home, ALLOWED_HOSTS=['testserver'])

    def test_server_installs_do_not_expose_the_endpoint(self):
        with override_settings(MODELANVIL_DESKTOP=False, ALLOWED_HOSTS=['testserver']):
            self.assertEqual(self.clients[Role.OWNER].get('/api/v1/desktop/training-runtime/').status_code, 404)
            self.assertEqual(self.clients[Role.OWNER].post('/api/v1/desktop/training-runtime/', {}, format='json').status_code, 404)

    def test_viewers_see_the_status_but_only_owners_install(self):
        with self.desktop(), mock.patch('modelanvil.desktop_runtime.platform_support', return_value=('ready', 'About 300 MB.')), \
                mock.patch('modelanvil.desktop_runtime.threading.Thread') as thread:
            status = self.clients[Role.VIEWER].get('/api/v1/desktop/training-runtime/')
            self.assertEqual(status.status_code, 200)
            self.assertEqual((status.data['supported'], status.data['state']), (True, 'missing'))
            self.assertEqual(self.clients[Role.VIEWER].post('/api/v1/desktop/training-runtime/', {}, format='json').status_code, 403)
            started = self.clients[Role.OWNER].post('/api/v1/desktop/training-runtime/', {}, format='json')
            self.assertEqual(started.status_code, 202)
            self.assertEqual(started.data['state'], 'installing')
            thread.return_value.start.assert_called_once()
        from modelanvil import desktop_runtime
        desktop_runtime._lock.release()

    def test_unsupported_computers_get_a_reason_not_an_install(self):
        with self.desktop(), mock.patch('modelanvil.desktop_runtime.platform_support', return_value=('not_supported', 'Needs Apple silicon.')):
            response = self.clients[Role.OWNER].post('/api/v1/desktop/training-runtime/', {}, format='json')
        self.assertEqual(response.status_code, 400)
        self.assertIn('Needs Apple silicon.', response.content.decode())

    def test_an_installed_runtime_is_added_to_the_import_path(self):
        from modelanvil import desktop_runtime
        with self.desktop():
            target = desktop_runtime.runtime_dir(self.home)
            target.mkdir(parents=True)
            (target / '.complete').write_text('torch')
            with mock.patch.object(desktop_runtime.sys, 'path', list(desktop_runtime.sys.path)), \
                    mock.patch.dict(os.environ, {'PYTHONPATH': ''}):
                desktop_runtime.activate(self.home)
                self.assertEqual(desktop_runtime.sys.path[-1], str(target))
                self.assertEqual(os.environ['PYTHONPATH'], str(target))
                self.assertEqual(desktop_runtime.status()['state'], 'installed')

    def test_the_compute_message_points_at_the_install_not_a_terminal(self):
        from modelanvil.runners.training.managed import host_status
        with self.desktop(), mock.patch('modelanvil.desktop_runtime.platform_support', return_value=('ready', 'About 300 MB.')):
            status = host_status()
        self.assertFalse(status['available'])
        self.assertNotIn('run_local', status['message'])
        self.assertIn('Install the training runtime', status['message'])
        self.assertEqual(status['desktop_runtime']['state'], 'missing')
        with override_settings(MODELANVIL_DESKTOP=False):
            self.assertIn('run_local', host_status()['message'])
            self.assertNotIn('desktop_runtime', host_status())


class TrainingSupervisorTests(TestCase):
    def test_the_device_follows_the_platform_and_can_be_turned_off(self):
        with mock.patch.dict(os.environ, {'MODELANVIL_DESKTOP_TRAINING_DEVICE': 'off'}):
            self.assertIsNone(desktop.training_device())
        with mock.patch.dict(os.environ, {'MODELANVIL_DESKTOP_TRAINING_DEVICE': ''}), \
                mock.patch('modelanvil.desktop_runtime.sys.platform', 'darwin'), mock.patch('modelanvil.desktop_runtime.platform.machine', return_value='arm64'):
            self.assertEqual(desktop.training_device(), 'mps:0')
        with mock.patch.dict(os.environ, {'MODELANVIL_DESKTOP_TRAINING_DEVICE': ''}), \
                mock.patch('modelanvil.desktop_runtime.sys.platform', 'win32'), \
                mock.patch('modelanvil.desktop_runtime.shutil.which', return_value=None):
            self.assertIsNone(desktop.training_device(), 'Windows without an NVIDIA driver')

    def test_the_service_runs_as_a_child_of_this_backend(self):
        command = desktop.TrainingSupervisor(Path('/data'), 'mps:0').command()
        self.assertEqual(command[1:4], ['-s', '-m', 'modelanvil.desktop'])
        self.assertEqual(command[-4:], ['--service', 'training', '--device', 'mps:0'])
        self.assertNotIn('--no-stdin-watch', command, 'the service must exit with the backend')

    def test_home_training_service_starts_only_with_its_flag(self):
        command = desktop.HomeTrainingSupervisor(Path('/data')).command()
        self.assertEqual(command[-2:], ['--service', 'home-training'])
        with mock.patch.object(desktop.HomeTrainingSupervisor, 'start') as start, self.settings(MODELANVIL_EXPERIMENTAL_HOME_TRAINING=False):
            desktop.start_home_training(Path('/nonexistent'))
        start.assert_not_called()
        with mock.patch.object(desktop.HomeTrainingSupervisor, 'start') as start, self.settings(MODELANVIL_EXPERIMENTAL_HOME_TRAINING=True):
            desktop.start_home_training(Path('/nonexistent'))
        start.assert_called_once()


class DesktopWorkerTests(TestCase):
    """The desktop app owns recipe/specialist worker lifecycle and exposes failures."""

    def setUp(self):
        from modelanvil.core.tenancy import reset_context
        from modelanvil.identity.models import generate_api_key
        reset_context()
        self.home = Path(tempfile.mkdtemp())
        self.tenant = Tenant.objects.create(name='Desktop workers', slug='desktop')
        self.clients = {}
        for role in (Role.OWNER, Role.VIEWER):
            secret, hashed = generate_api_key()
            ApiKey.objects.create(tenant=self.tenant, name=role, role=role, secret_hash=hashed)
            client = APIClient()
            client.credentials(HTTP_AUTHORIZATION=f'Bearer {secret}')
            self.clients[role] = client

    def desktop(self):
        return override_settings(MODELANVIL_DESKTOP=True, MODELANVIL_HOME=self.home, ALLOWED_HOSTS=['testserver'])

    def test_default_pools_and_attempt_budgets_are_idempotent(self):
        from modelanvil.budgets.models import BudgetPolicy
        from modelanvil.jobs.models import WorkerPool
        first = desktop.ensure_desktop_worker_pools()
        second = desktop.ensure_desktop_worker_pools()
        self.assertEqual(first, second)
        self.assertEqual(WorkerPool.all_objects.filter(tenant_id=self.tenant.pk).count(), 2)
        self.assertEqual(BudgetPolicy.all_objects.filter(tenant_id=self.tenant.pk).count(), 2)
        self.assertTrue(all(pool.result_egress == 'envelope' and pool.status == 'active'
                            for pool in WorkerPool.all_objects.filter(tenant_id=self.tenant.pk)))

    def test_worker_supervisor_command_exits_with_the_backend(self):
        supervisor = desktop.WorkerSupervisor(self.home, 'recipes', 'Recipe worker',
            ['--pool-id', '7', '--worker-name', 'Desktop recipe worker'], 'recipes.log')
        command = supervisor.command()
        self.assertEqual(command[1:4], ['-s', '-m', 'modelanvil.desktop'])
        self.assertEqual(command[-6:], ['--service', 'recipes', '--pool-id', '7', '--worker-name',
                                        'Desktop recipe worker'])
        self.assertNotIn('--no-stdin-watch', command)

    def test_status_files_surface_startup_errors_and_log_paths(self):
        supervisor = desktop.WorkerSupervisor(self.home, 'recipes', 'Recipe worker', [], 'recipes.log')
        supervisor.write_status('error', exit_code=2, error='Runtime missing.')
        statuses = desktop.desktop_worker_status(self.home)
        recipe = next(item for item in statuses if item['worker'] == 'recipes')
        self.assertEqual((recipe['state'], recipe['exit_code'], recipe['error']), ('error', 2, 'Runtime missing.'))
        self.assertEqual(recipe['log_path'], str(self.home / 'logs' / 'recipes.log'))

    def test_recipe_worker_starts_without_a_specialist_runtime(self):
        with self.desktop(), mock.patch.dict(os.environ, {'MODELANVIL_SPECIALIST_PYTHON': ''}), \
                mock.patch.object(desktop.WorkerSupervisor, 'start') as start:
            desktop.start_desktop_workers(self.home)
        start.assert_called_once()
        statuses = {item['worker']: item for item in desktop.desktop_worker_status(self.home)}
        self.assertEqual(statuses['specialist-cpu']['state'], 'unavailable')
        self.assertIn('specialist runtime', statuses['specialist-cpu']['error'])

    def test_server_installs_do_not_expose_worker_status(self):
        with override_settings(MODELANVIL_DESKTOP=False, ALLOWED_HOSTS=['testserver']):
            self.assertEqual(self.clients[Role.VIEWER].get('/api/v1/desktop/workers/').status_code, 404)

    def test_viewers_can_read_worker_health(self):
        with self.desktop():
            response = self.clients[Role.VIEWER].get('/api/v1/desktop/workers/')
        self.assertEqual(response.status_code, 200)
        self.assertEqual({item['worker'] for item in response.data['workers']},
                         {'recipes', 'specialist-cpu', 'specialist-mlx'})

    def test_recipe_service_uses_the_managed_pool_and_identity(self):
        with mock.patch('django.core.management.call_command') as call:
            desktop.run_service('recipes', pool_id=7, worker_name='Desktop recipe worker')
        call.assert_called_once_with('run_recipes', pool_id=7, name='Desktop recipe worker', device='cpu')


class WindowsTrainingTests(TestCase):
    """Windows trains on NVIDIA GPUs with PyTorch's own CUDA builds."""

    def test_windows_with_an_nvidia_driver_trains_on_cuda(self):
        from modelanvil import desktop_runtime
        with mock.patch.dict(os.environ, {'MODELANVIL_DESKTOP_TRAINING_DEVICE': ''}), \
                mock.patch('modelanvil.desktop_runtime.sys.platform', 'win32'), \
                mock.patch('modelanvil.desktop_runtime.platform.machine', return_value='AMD64'), \
                mock.patch('modelanvil.desktop_runtime.shutil.which', return_value='C:\\Windows\\System32\\nvidia-smi.exe'):
            self.assertEqual(desktop_runtime.training_device(), 'cuda:0')
            self.assertEqual(desktop_runtime.platform_support()[0], 'being_tested')
        with mock.patch.dict(os.environ, {'MODELANVIL_DESKTOP_TRAINING_DEVICE': ''}), \
                mock.patch('modelanvil.desktop_runtime.sys.platform', 'win32'), \
                mock.patch('modelanvil.desktop_runtime.shutil.which', return_value=None):
            support, reason = desktop_runtime.platform_support()
        self.assertEqual(support, 'not_supported')
        self.assertIn('chat with small models', reason)

    def support_on(self, system, machine, tools=(), override=''):
        from modelanvil import desktop_runtime
        with mock.patch.dict(os.environ, {'MODELANVIL_DESKTOP_TRAINING_DEVICE': override}), \
                mock.patch('modelanvil.desktop_runtime.sys.platform', system), \
                mock.patch('modelanvil.desktop_runtime.platform.machine', return_value=machine), \
                mock.patch('modelanvil.desktop_runtime.shutil.which', side_effect=lambda name: f'/usr/bin/{name}' if name in tools else None):
            return (*desktop_runtime.platform_support(), desktop_runtime.untested())

    def test_only_computers_with_a_recorded_build_are_offered_training(self):
        cases = (
            ('Mac with Apple silicon', ('darwin', 'arm64'), 'ready'),
            ('Intel Mac', ('darwin', 'x86_64'), 'not_supported'),
            ('NVIDIA on Linux', ('linux', 'x86_64', ('nvidia-smi',)), 'being_tested'),
            ('NVIDIA on Windows', ('win32', 'AMD64', ('nvidia-smi',)), 'being_tested'),
            ('AMD on Linux', ('linux', 'x86_64', ('rocm-smi',)), 'not_supported'),
            ('Intel on Linux', ('linux', 'x86_64', ('xpu-smi',)), 'not_supported'),
            ('AMD on Windows', ('win32', 'AMD64', ('rocm-smi',)), 'not_supported'),
            ('no GPU', ('linux', 'x86_64'), 'not_supported'),
        )
        for name, computer, expected in cases:
            with self.subTest(name):
                support, detail, untested = self.support_on(*computer)
                self.assertEqual((support, untested), (expected, False))
                if expected == 'ready':
                    continue
                self.assertIn('You can still chat', detail)
                self.assertNotIn('download', detail)
                self.assertEqual('being tested and is not ready yet' in detail, expected == 'being_tested')

    def test_a_tester_can_turn_training_on_and_it_is_labelled_untested(self):
        for device in ('cuda:0', 'cuda:1'):
            with self.subTest(device):
                support, detail, untested = self.support_on('linux', 'x86_64', ('nvidia-smi',), override=device)
                self.assertEqual((support, untested), ('ready', True))
                self.assertTrue(detail.startswith('Untested'))
        self.assertEqual(self.support_on('darwin', 'arm64', override='mps:0')[::2], ('ready', False))
        self.assertEqual(self.support_on('darwin', 'arm64', override='off')[0], 'not_supported')

    def test_the_override_starts_the_install_and_nvidia_without_it_does_not(self):
        from modelanvil import desktop_runtime
        with mock.patch('modelanvil.desktop_runtime.sys.platform', 'linux'), \
                mock.patch('modelanvil.desktop_runtime.platform.machine', return_value='x86_64'), \
                mock.patch('modelanvil.desktop_runtime.shutil.which', return_value='/usr/bin/nvidia-smi'), \
                mock.patch('modelanvil.desktop_runtime._write_state'), mock.patch('modelanvil.desktop_runtime.status', return_value={}), \
                mock.patch('modelanvil.desktop_runtime.threading.Thread') as thread:
            with mock.patch.dict(os.environ, {'MODELANVIL_DESKTOP_TRAINING_DEVICE': ''}), self.assertRaisesMessage(ValueError, 'being tested'):
                desktop_runtime.start_install()
            thread.assert_not_called()
            with mock.patch.dict(os.environ, {'MODELANVIL_DESKTOP_TRAINING_DEVICE': 'cuda:0'}):
                desktop_runtime.start_install()
            thread.return_value.start.assert_called_once()
        desktop_runtime._lock.release()

    def test_the_windows_install_adds_the_pytorch_cuda_index(self):
        from modelanvil import desktop_runtime
        with mock.patch('modelanvil.desktop_runtime.sys.platform', 'win32'), mock.patch.dict(os.environ, {'MODELANVIL_DESKTOP_TORCH_INDEX': ''}):
            command = desktop_runtime._pip_command(Path('runtime'))
        self.assertEqual(command[command.index('--extra-index-url') + 1], desktop_runtime.WINDOWS_TORCH_INDEX)
        self.assertIn('-r', command, 'every other package still comes from the pinned requirements on PyPI')
        with mock.patch('modelanvil.desktop_runtime.sys.platform', 'darwin'):
            self.assertNotIn('--extra-index-url', desktop_runtime._pip_command(Path('runtime')))

    def test_the_device_namespace_works_without_getuid(self):
        from modelanvil import device_admission
        with mock.patch.object(device_admission.os, 'getuid', create=True) as getuid:
            getuid.return_value = 501
            posix = device_admission.host_key()
        with mock.patch.object(device_admission, 'os', mock.Mock(wraps=os, spec=['path', 'environ', 'name'])), \
                mock.patch('getpass.getuser', return_value='dana'):
            self.assertEqual(device_admission._account(), 'dana')
        self.assertEqual(len(posix), 64)
