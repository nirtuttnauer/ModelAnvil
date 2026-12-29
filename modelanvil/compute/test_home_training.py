"""Training on another computer at home: pairing, the helper service, the remote trainer and the API.

The helper runs in this process on a loopback port. Most tests use a stand-in trainer so
they need no torch; ``RealTrainingTests`` trains a tiny Llama through a paired helper and
checks the result is bit-for-bit the same as training on this computer.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import textwrap
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from django.test import SimpleTestCase, TestCase, override_settings

from modelanvil.compute import home_client, home_helper, home_protocol, home_service

GIB = 1024**3
FAKE_TRAINER = textwrap.dedent('''
    import json, sys, time, pathlib
    spec = json.loads(pathlib.Path(sys.argv[1]).read_text())
    P = '@@modelanvil '
    def emit(e, **v): print(P + json.dumps({'event': e, **v}), flush=True)
    if spec['mode'] == 'export':
        out = pathlib.Path(spec['output_dir']); out.mkdir(parents=True, exist_ok=True)
        (out / 'model.safetensors').write_bytes(pathlib.Path(spec['checkpoint_dir'], 'adapter_model.safetensors').read_bytes()[::-1])
        emit('exported', path=str(out), files=['model.safetensors'])
        sys.exit(0)
    data = pathlib.Path(spec['train_path']).read_text()
    emit('started', step=0)
    for step in range(1, spec['total_steps'] + 1):
        time.sleep(spec.get('sleep', 0))
        emit('step', step=step, loss=1.0 / step)
        if step % spec['checkpoint_every'] == 0:
            d = pathlib.Path(spec['output_dir']) / f'step-{step:07d}'; d.mkdir(parents=True)
            (d / 'adapter_model.safetensors').write_bytes(f'{step}:{len(data)}'.encode())
            (d / 'trainer_state.json').write_text(json.dumps({'step': step}))
            emit('checkpoint', step=step, path=str(d), metrics={'loss': 1.0 / step})
    emit('finished', step=spec['total_steps'])
''')
CPU = {'host_key': 'helper', 'device': {'id': 'cpu', 'backend': 'cpu', 'torch_device': 'cpu', 'name': 'CPU', 'total_memory_bytes': 16 * GIB},
       'devices': ['cpu'], 'count': 1, 'capacity_bytes': 16 * GIB, 'capacity_source': 'host memory'}


def fake_trainer_dir(root: Path) -> Path:
    folder = Path(root) / 'trainer'
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'trainer.py').write_text(FAKE_TRAINER)
    (folder / 'planner.py').write_text('# stand-in\n')
    return folder


def wrong(code):
    return code[:-1] + ('0' if code[-1] != '0' else '1')


def fake_probe(packages=None):
    return lambda: {'observed': CPU, 'packages': packages or {'torch': '2.13.0'}, 'memory_bytes': 16 * GIB}


class ProtocolTests(SimpleTestCase):
    def test_pairing_codes_carry_part_of_the_fingerprint_and_a_secret(self):
        fingerprint = hashlib.sha256(b'cert').hexdigest()
        code = home_protocol.pairing_code(fingerprint, 'AB12C')
        self.assertRegex(code, r'^[0-9A-Z]{4}-[0-9A-Z]{4}-[0-9A-Z]{4}-[0-9A-Z]{4}$')
        prefix, secret = home_protocol.split_code(code.lower().replace('-', ' '))
        self.assertEqual(prefix, home_protocol.fingerprint_part(fingerprint))
        self.assertEqual(secret, 'AB12C')
        with self.assertRaises(ValueError):
            home_protocol.split_code('1234')

    def test_downloads_refuse_file_names_that_leave_the_job_folder(self):
        client = home_client.HelperClient('127.0.0.1', 1, '0' * 64, 'mah_x')
        with tempfile.TemporaryDirectory() as folder:
            for bad in ('../../.bashrc', '/etc/passwd', 'a/../../b', None):
                with patch.object(client, 'list_files', return_value=[{'name': bad}]), \
                     patch.object(client, 'download') as download:
                    with self.assertRaises(home_client.HelperError, msg=bad):
                        client.download_dir('job', 'checkpoint', Path(folder) / 'checkpoint')
                    download.assert_not_called()

    def test_paths_stay_inside_the_job_folder(self):
        self.assertEqual(home_protocol.relative_path('base/config.json'), 'base/config.json')
        for bad in ('/etc/passwd', '../x', 'a/../../b', 'C:\\x', 'a\\b', ''):
            with self.assertRaises(ValueError, msg=bad):
                home_protocol.relative_path(bad)

    def test_only_home_network_addresses_are_allowed(self):
        for ok in ('127.0.0.1', '192.168.1.20', '10.0.0.5', '172.16.3.4', 'fe80::1', '::1', '::ffff:192.168.1.2'):
            self.assertTrue(home_protocol.local_address(ok), ok)
        for bad in ('8.8.8.8', '1.1.1.1', '2606:4700::1111', 'example.com'):
            self.assertFalse(home_protocol.local_address(bad), bad)
        with self.assertRaises(ValueError):
            home_client.check_address('8.8.8.8')


class JobDrainTests(SimpleTestCase):
    """A job is only done after its reader thread delivered every buffered event."""

    def test_done_waits_for_the_last_buffered_events(self):
        gate = threading.Event()

        def output():
            yield b'@@modelanvil {"event": "started"}\n'
            gate.wait(10)
            yield b'@@modelanvil {"event": "finished"}\n'

        class ExitedProcess:
            returncode = 0

            def __init__(self):
                self.stdout = output()

            def poll(self):
                return self.returncode

            def wait(self, timeout=None):
                return self.returncode

        with tempfile.TemporaryDirectory() as folder, \
             patch.object(home_helper.subprocess, 'Popen', return_value=ExitedProcess()):
            job = home_helper.Job(Path(folder), ['trainer'], {}, 'client')
            try:
                self.assertEqual([event['event'] for event in job.wait_events(0, 5)], ['started'])
                self.assertFalse(job.done, 'the process exited but its last event is still buffered')
                gate.set()
                self.assertEqual([event['event'] for event in job.wait_events(1, 5)], ['finished'])
                deadline = time.monotonic() + 5
                while not job.done and time.monotonic() < deadline:
                    time.sleep(0.01)
                self.assertTrue(job.done)
            finally:
                gate.set()
                job.log.close()


@override_settings(MODELANVIL_DEVICE_LOCK_ROOT=tempfile.mkdtemp())
class HelperServiceTests(SimpleTestCase):
    """The helper over real HTTPS on a loopback port, with a stand-in trainer."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        context = home_helper.running(self.root / 'helper', name='Gaming PC', probe=fake_probe(), lease=None,
                                      trainer_dir=fake_trainer_dir(self.root))
        self.home, self.state = context.__enter__()
        self.addCleanup(context.__exit__, None, None, None)
        self.port = self.state['port']

    def pair(self, name='Laptop'):
        state = home_helper.read_state(self.home)
        paired = home_client.pair('127.0.0.1', self.port, state['code'], name)
        return home_client.HelperClient('127.0.0.1', self.port, paired['fingerprint'], paired['token']), paired

    def test_pairing_checks_the_code_and_binds_the_certificate(self):
        state = home_helper.read_state(self.home)
        with self.assertRaises(home_client.HelperError) as refused:
            home_client.pair('127.0.0.1', self.port, wrong(state['code']), 'Laptop')
        self.assertEqual(refused.exception.status, 403)
        # A code whose fingerprint part belongs to another certificate is refused before the secret is sent.
        other = home_protocol.pairing_code(hashlib.sha256(b'someone else').hexdigest(), 'AAAAA')
        with self.assertRaises(home_client.HelperError) as mitm:
            home_client.pair('127.0.0.1', self.port, other, 'Laptop')
        self.assertIn('different computer', str(mitm.exception))
        client, paired = self.pair()
        self.assertEqual(paired['name'], 'Gaming PC')
        self.assertEqual(paired['fingerprint'], state['fingerprint'])
        hello = client.hello()
        self.assertTrue(hello['paired'])
        self.assertEqual(hello['observed']['device']['backend'], 'cpu')
        # Each code pairs one computer.
        with self.assertRaises(home_client.HelperError):
            home_client.pair('127.0.0.1', self.port, state['code'], 'Another')

    def test_too_many_wrong_codes_rotate_the_code(self):
        first = home_helper.read_state(self.home)['code']
        for _ in range(home_protocol.MAX_PAIR_ATTEMPTS):
            with self.assertRaises(home_client.HelperError):
                home_client.pair('127.0.0.1', self.port, wrong(first), 'x')
        self.assertNotEqual(home_helper.read_state(self.home)['code'], first)
        with self.assertRaises(home_client.HelperError):
            home_client.pair('127.0.0.1', self.port, first, 'x')

    def test_pairing_pauses_after_several_codes_are_guessed_wrong(self):
        for _ in range(home_protocol.MAX_FAILED_CODES):
            code = home_helper.read_state(self.home)['code']
            for _ in range(home_protocol.MAX_PAIR_ATTEMPTS):
                with self.assertRaises(home_client.HelperError):
                    home_client.pair('127.0.0.1', self.port, wrong(code), 'x')
        with self.assertRaises(home_client.HelperError) as paused:
            home_client.pair('127.0.0.1', self.port, home_helper.read_state(self.home)['code'], 'x')
        self.assertIn('paused', str(paused.exception))

    def test_requests_need_the_token_and_the_pinned_certificate(self):
        client, paired = self.pair()
        stranger = home_client.HelperClient('127.0.0.1', self.port, paired['fingerprint'], 'mah_wrong')
        self.assertFalse(stranger.hello()['paired'])
        with self.assertRaises(home_client.HelperError) as refused:
            stranger.start({'mode': 'train'}, {})
        self.assertEqual(refused.exception.status, 401)
        impostor = home_client.HelperClient('127.0.0.1', self.port, '0' * 64, paired['token'])
        with self.assertRaises(home_client.HelperError) as changed:
            impostor.hello()
        self.assertIn('identity changed', str(changed.exception))

    def test_only_local_network_peers_are_served(self):
        server = home_helper.HelperServer.__new__(home_helper.HelperServer)
        self.assertTrue(server.verify_request(None, ('192.168.1.7', 5000)))
        self.assertFalse(server.verify_request(None, ('8.8.8.8', 5000)))

    def test_upload_run_events_and_download(self):
        client, _ = self.pair()
        work = self.root / 'work'
        (work / 'base').mkdir(parents=True)
        (work / 'base' / 'config.json').write_text('{}')
        (work / 'train.jsonl').write_text('{"token_ids": [1, 2]}\n' * 10)
        files, sent = client.upload_tree(work, ['base/config.json', 'train.jsonl'])
        self.assertGreater(sent, 0)
        self.assertEqual(client.upload_tree(work, ['base/config.json', 'train.jsonl'])[1], 0, 'cached files are not sent again')
        bad = self.root / 'bad.bin'
        bad.write_bytes(b'abc')
        with self.assertRaises(home_client.HelperError):
            client.upload(bad, sha='0' * 64)
        spec = {'mode': 'train', 'model_dir': 'base', 'train_path': 'train.jsonl', 'output_dir': 'checkpoints', 'total_steps': 4,
                'checkpoint_every': 2}
        job = client.start(spec, files)
        events, cursor = [], 0
        for _ in range(50):
            batch = client.events(job, cursor, wait=5)
            events += batch['events']
            cursor = batch['next']
            if batch['done']:
                self.assertEqual(batch['returncode'], 0, batch['tail'])
                break
        kinds = [e['event'] for e in events]
        self.assertEqual(kinds, ['started', 'step', 'step', 'checkpoint', 'step', 'step', 'checkpoint', 'finished'])
        checkpoint = [e for e in events if e['event'] == 'checkpoint'][-1]
        self.assertEqual(checkpoint['path'], 'checkpoints/step-0000004', 'paths come back relative to the job folder')
        received = client.download_dir(job, checkpoint['path'], self.root / 'got')
        self.assertGreater(received, 0)
        self.assertEqual((self.root / 'got' / 'adapter_model.safetensors').read_text(), '4:220')
        with self.assertRaises(home_client.HelperError):
            client.download(job, '../helper-id', self.root / 'x')
        client.remove(job)
        with self.assertRaises(home_client.HelperError):
            client.events(job)

    def test_unpairing_removes_the_files_only_that_computer_used(self):
        laptop, _ = self.pair('Laptop')
        tablet, _ = self.pair('Tablet')
        work = self.root / 'w'
        work.mkdir()
        (work / 'shared.jsonl').write_text('both\n')
        (work / 'own.jsonl').write_text('laptop\n')
        files, _ = laptop.upload_tree(work, ['shared.jsonl', 'own.jsonl'])
        self.assertEqual(tablet.upload_tree(work, ['shared.jsonl'])[1], 0, 'the file is there already')
        laptop.start({'mode': 'train', 'model_dir': '.', 'train_path': 'own.jsonl', 'output_dir': 'out', 'total_steps': 200, 'checkpoint_every': 1000, 'sleep': 0.05}, files)
        cache, jobs = self.home / 'home-helper' / 'files', self.home / 'home-helper' / 'jobs'
        old = cache / ('e' * 64)  # from before the helper wrote down who used a file
        old.write_text('old')
        laptop.unpair()
        self.assertEqual({path.name for path in cache.iterdir()}, {files['shared.jsonl'], old.name})
        self.assertEqual(list(jobs.iterdir()), [], 'its running job and work folder are gone too')
        tablet.unpair()
        self.assertEqual(list(cache.iterdir()), [])

    def test_old_files_are_removed_while_the_helper_runs(self):
        helper = home_helper.Helper(self.root / 'other', probe=fake_probe(), lease=None, trainer_dir=fake_trainer_dir(self.root))
        old, new = helper.files / ('a' * 64), helper.files / ('b' * 64)
        for path in (old, new):
            path.write_text('x')
            helper.use_file(path.name, 'laptop')
        past = time.time() - (home_helper.CACHE_DAYS + 1) * 86400
        os.utime(old, (past, past))
        helper.watchdog()
        self.assertTrue(old.exists(), 'it looks once an hour')
        helper._cache_checked -= home_helper.CACHE_CHECK_SECONDS + 1
        helper.watchdog()
        self.assertEqual(([path.name for path in helper.files.iterdir()], list(helper._users())), ([new.name], [new.name]))

    def test_a_job_refuses_files_it_was_not_given_and_other_computers_jobs(self):
        client, _ = self.pair('Laptop')
        other, _ = self.pair('Tablet')
        with self.assertRaises(home_client.HelperError):
            client.start({'mode': 'train', 'train_path': 'train.jsonl'}, {'train.jsonl': 'f' * 64})
        with self.assertRaises(home_client.HelperError):
            client.start({'mode': 'train', 'train_path': '../../etc/passwd'}, {})
        with self.assertRaisesRegex(Exception, 'another adapter is not supported'):
            client.start({'mode': 'train', 'init_adapter_dir': 'adapter'}, {})
        work = self.root / 'w'
        work.mkdir()
        (work / 'train.jsonl').write_text('x\n')
        files, _ = client.upload_tree(work, ['train.jsonl'])
        job = client.start({'mode': 'train', 'model_dir': '.', 'train_path': 'train.jsonl', 'output_dir': 'out', 'total_steps': 200,
                            'checkpoint_every': 1000, 'sleep': 0.05}, files)
        with self.assertRaises(home_client.HelperError) as busy:
            other.start({'mode': 'train', 'train_path': 'train.jsonl', 'output_dir': 'out', 'total_steps': 1, 'checkpoint_every': 1},
                        other.upload_tree(work, ['train.jsonl'])[0])
        self.assertEqual(busy.exception.status, 409)
        with self.assertRaises(home_client.HelperError):
            other.events(job)
        client.stop(job)
        batch = client.events(job, 0, wait=5)
        while not batch['done']:
            batch = client.events(job, batch['next'], wait=5)
        self.assertNotEqual(batch['returncode'], 0)

    def test_discovery_answers_on_the_local_network(self):
        helper = home_helper.Helper(self.root / 'h2', name='Old PC', probe=fake_probe(), lease=None, port=12345)
        stop = threading.Event()
        with tempfile.TemporaryDirectory():
            import socket
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
                probe.bind(('127.0.0.1', 0))
                port = probe.getsockname()[1]
            thread = threading.Thread(target=home_helper.discovery_responder, args=(helper, stop, port), daemon=True)
            thread.start()
            time.sleep(0.2)
            found = home_client.discover(timeout=1.0, port=port, targets=['127.0.0.1'])
            stop.set()
            thread.join(3)
        self.assertEqual([(row['name'], row['port'], row['address']) for row in found], [('Old PC', 12345, '127.0.0.1')])


class HomeTrainingSetup:
    """Workspace, admin key and a running helper (stand-in trainer unless told otherwise)."""

    def make_workspace(self, role='admin'):
        from rest_framework.test import APIClient
        from modelanvil.core.tenancy import set_active_project, set_active_tenant
        from modelanvil.identity.models import ApiKey, Project, Team, Tenant, generate_api_key
        self.tenant = Tenant.objects.create(slug=f'home-{role}', name='Home')
        set_active_tenant(self.tenant.pk)
        self.addCleanup(set_active_tenant, None)
        team = Team.objects.create(tenant_id=self.tenant.pk, name='Team', slug='team')
        self.project = Project.objects.create(tenant_id=self.tenant.pk, team=team, name='P', slug='p')
        set_active_project(self.project.pk)
        self.addCleanup(set_active_project, None)
        self.clients = {}
        for name in ('admin', 'member'):
            secret, hashed = generate_api_key()
            ApiKey.objects.create(tenant=self.tenant, name=name, role=name, secret_hash=hashed)
            client = APIClient()
            client.credentials(HTTP_AUTHORIZATION=f'Bearer {secret}')
            self.clients[name] = client

    def start_helper(self, **kwargs):
        context = home_helper.running(self.root / 'helper', name='Gaming PC', lease=None, **kwargs)
        home, state = context.__enter__()
        self.addCleanup(context.__exit__, None, None, None)
        return home, state


@override_settings(MODELANVIL_EXPERIMENTAL_HOME_TRAINING=True, MODELANVIL_EXPERIMENTAL_SCALE_TRAINING=True, ALLOWED_HOSTS=['testserver'])
class HomeComputerApiTests(HomeTrainingSetup, TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        home = override_settings(MODELANVIL_HOME=self.root / 'main')
        home.enable()
        self.addCleanup(home.disable)
        self.make_workspace()

    def test_off_by_default(self):
        with override_settings(MODELANVIL_EXPERIMENTAL_HOME_TRAINING=False):
            self.assertEqual(self.clients['admin'].get('/api/v1/home-computers/').json(), {'enabled': False})
            response = self.clients['admin'].post('/api/v1/home-computers/pair/', {'address': '127.0.0.1', 'code': 'x'}, format='json')
            self.assertEqual(response.status_code, 404)

    def test_pair_list_check_and_remove(self):
        from modelanvil.compute.models import HomeComputer
        from modelanvil.jobs.models import Worker, WorkerPool
        from modelanvil.runners.training import scale_runtime
        _, state = self.start_helper(probe=fake_probe(scale_runtime.PACKAGES))
        body = {'address': '127.0.0.1', 'port': state['port'], 'code': state['code']}
        denied = self.clients['member'].post('/api/v1/home-computers/pair/', body, format='json')
        self.assertEqual(denied.status_code, 403)
        response = self.clients['admin'].post('/api/v1/home-computers/pair/', body, format='json')
        self.assertEqual(response.status_code, 201, response.content)
        row = response.json()
        self.assertEqual((row['name'], row['state'], row['backend']), ('Gaming PC', 'ready', 'cpu'))
        self.assertEqual(row['pool_name'], 'Home computer · Gaming PC')
        computer = HomeComputer.objects.get()
        self.assertNotIn(state['code'], computer.sealed_token)
        worker = Worker.objects.get(pk=computer.worker_id)
        self.assertTrue(scale_runtime.capable_worker(worker), worker.capabilities)
        self.assertEqual(worker.capabilities['home_computer'], str(computer.computer_id))
        listed = self.clients['member'].get('/api/v1/home-computers/').json()
        self.assertEqual([c['name'] for c in listed['computers']], ['Gaming PC'])
        self.assertFalse(listed['can_manage'])
        self.assertIsNone(listed['helper'])
        self.assertEqual(self.clients['member'].post(f'/api/v1/home-computers/{computer.computer_id}/', format='json').status_code, 403)
        checked = self.clients['admin'].post(f'/api/v1/home-computers/{computer.computer_id}/', format='json')
        self.assertEqual(checked.json()['state'], 'ready')
        removed = self.clients['admin'].delete(f'/api/v1/home-computers/{computer.computer_id}/')
        self.assertEqual(removed.status_code, 204)
        self.assertFalse(HomeComputer.objects.exists())
        self.assertEqual(Worker.objects.get(pk=worker.pk).status, Worker.Status.OFFLINE)
        self.assertEqual(WorkerPool.objects.get(pk=worker.pool_id).status, 'draining')

    def test_a_computer_with_another_version_is_paired_but_takes_no_work(self):
        from modelanvil.compute.models import HomeComputer
        from modelanvil.jobs.models import Worker
        from modelanvil.runners.training import scale_runtime
        _, state = self.start_helper(probe=fake_probe(scale_runtime.PACKAGES), trainer_dir=fake_trainer_dir(self.root))
        response = self.clients['admin'].post('/api/v1/home-computers/pair/',
                                              {'address': '127.0.0.1', 'port': state['port'], 'code': state['code']}, format='json')
        self.assertEqual(response.json()['state'], 'needs_attention')
        self.assertIn('different ModelAnvil version', response.json()['message'])
        worker = Worker.objects.get(pk=HomeComputer.objects.get().worker_id)
        self.assertFalse(scale_runtime.capable_worker(worker))

    def test_wrong_code_and_unreachable_computer_are_explained(self):
        _, state = self.start_helper(probe=fake_probe())
        refused = self.clients['admin'].post('/api/v1/home-computers/pair/',
                                             {'address': '127.0.0.1', 'port': state['port'], 'code': wrong(state['code'])}, format='json')
        self.assertEqual(refused.status_code, 400)
        self.assertIn('not right', json.dumps(refused.json()))
        public = self.clients['admin'].post('/api/v1/home-computers/pair/', {'address': '8.8.8.8', 'code': state['code']}, format='json')
        self.assertEqual(public.status_code, 400)

    def test_helper_mode_state_is_admin_only(self):
        self.assertEqual(self.clients['member'].get('/api/v1/home-computers/helper/').status_code, 403)
        state = self.clients['admin'].get('/api/v1/home-computers/helper/').json()
        self.assertEqual(state, {'enabled': False, 'running': False})

    def test_turning_helper_mode_on_and_off_answers_and_is_audited(self):
        from modelanvil.core.models import AuditEvent
        with patch.object(home_service, 'start_helper', return_value={'enabled': True, 'running': True}) as start:
            response = self.clients['admin'].post('/api/v1/home-computers/helper/', {'enabled': True}, format='json')
        self.assertEqual((response.status_code, response.json()['running']), (200, True))
        start.assert_called_once()
        with patch.object(home_service, 'stop_helper', return_value={'enabled': False, 'running': False}):
            self.assertEqual(self.clients['admin'].post('/api/v1/home-computers/helper/', {'enabled': False}, format='json').status_code, 200)
        self.assertCountEqual(AuditEvent.objects.filter(resource_type='home_helper_mode').values_list('input_snapshot', flat=True),
                              [{'enabled': True}, {'enabled': False}])

    def test_helper_mode_is_not_offered_to_one_workspace_on_a_shared_server(self):
        from modelanvil.identity.models import Tenant
        Tenant.objects.create(slug='home-neighbour', name='Neighbour')
        self.assertEqual(self.clients['admin'].get('/api/v1/home-computers/helper/').status_code, 403)
        self.assertEqual(self.clients['admin'].post('/api/v1/home-computers/helper/', {'enabled': True}, format='json').status_code, 403)
        self.assertIsNone(self.clients['admin'].get('/api/v1/home-computers/').json()['helper'])
        with override_settings(MODELANVIL_DESKTOP=True):
            self.assertEqual(self.clients['admin'].get('/api/v1/home-computers/helper/').status_code, 200)


@override_settings(MODELANVIL_EXPERIMENTAL_HOME_TRAINING=True, MODELANVIL_EXPERIMENTAL_SCALE_TRAINING=True,
                   MODELANVIL_DEVICE_LOCK_ROOT=tempfile.mkdtemp())
class RemoteChildTests(HomeTrainingSetup, TestCase):
    """RemoteChild behaves like the local trainer process for scale_runtime."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.make_workspace()
        from modelanvil.compute import home_service
        from modelanvil.runners.training import scale_runtime
        _, state = self.start_helper(probe=fake_probe(scale_runtime.PACKAGES), trainer_dir=fake_trainer_dir(self.root))
        self.computer = home_service.pair(tenant=self.tenant.pk, address='127.0.0.1', port=state['port'], code=state['code'])

    def test_checkpoints_and_exports_arrive_in_the_local_work_folder(self):
        from modelanvil.compute.home_service import RemoteChild
        work = self.root / 'work'
        (work / 'base').mkdir(parents=True)
        (work / 'base' / 'config.json').write_text('{}')
        (work / 'train.jsonl').write_text('{"token_ids": [1, 2]}\n')
        spec = {'mode': 'train', 'model_dir': str(work / 'base'), 'train_path': str(work / 'train.jsonl'),
                'output_dir': str(work / 'checkpoints'), 'resume_dir': None, 'total_steps': 4, 'checkpoint_every': 2}
        child = RemoteChild(self.computer, spec, work, log_path=work / 'trainer.log')
        events = []
        while (event := child.events.get(timeout=30)) is not None:
            events.append(event)
        self.assertEqual(child.process.wait(5), 0)
        checkpoints = [e for e in events if e['event'] == 'checkpoint']
        self.assertEqual([Path(e['path']) for e in checkpoints], [work / 'checkpoints/step-0000002', work / 'checkpoints/step-0000004'])
        self.assertTrue((work / 'checkpoints/step-0000004/adapter_model.safetensors').is_file())
        self.assertGreater(child.stats['bytes_sent'], 0)
        child.close()
        export = {'mode': 'export', 'checkpoint_dir': str(work / 'checkpoints/step-0000004'), 'model_dir': str(work / 'base'),
                  'output_dir': str(work / 'export')}
        child = RemoteChild(self.computer, export, work)
        while (event := child.events.get(timeout=30)) is not None:
            last = event
        self.assertEqual(last['event'], 'exported')
        self.assertEqual((work / 'export' / 'model.safetensors').read_bytes(), b'4:22'[::-1])
        child.close()

    def test_stop_ends_the_remote_job(self):
        from modelanvil.compute.home_service import RemoteChild
        work = self.root / 'work2'
        work.mkdir()
        (work / 'train.jsonl').write_text('x\n')
        spec = {'mode': 'train', 'model_dir': str(work), 'train_path': str(work / 'train.jsonl'), 'output_dir': str(work / 'out'),
                'total_steps': 1000, 'checkpoint_every': 1000, 'sleep': 0.05}
        child = RemoteChild(self.computer, spec, work)
        self.assertEqual(child.events.get(timeout=30)['event'], 'started')
        child.stop()
        self.assertNotEqual(child.process.wait(5), 0)
        child.close()


TORCH = all(__import__('importlib.util').util.find_spec(n) for n in ('torch', 'transformers', 'peft', 'safetensors', 'tokenizers'))


@unittest.skipUnless(TORCH, 'Needs torch, transformers, peft, safetensors and tokenizers (requirements.gpu.txt).')
@override_settings(MODELANVIL_EXPERIMENTAL_SCALE_TRAINING=True, MODELANVIL_EXPERIMENTAL_HOME_TRAINING=True, ALLOWED_HOSTS=['testserver'],
                   MODELANVIL_DEVICE_LOCK_ROOT=tempfile.mkdtemp())
class RealTrainingTests(TestCase):
    """A tiny Llama trained through a paired helper gives exactly the weights a local run gives."""

    def setUp(self):
        from modelanvil.runners.training.test_scale_runtime import DurableRunTests
        self.durable = DurableRunTests('test_launch_trains_checkpoints_and_publishes_a_chat_ready_model')
        self.durable._cleanups = []
        self.durable.setUp()
        self.addCleanup(self.durable.doCleanups)

    def launch(self, pool, key):
        from modelanvil.runners.models import TrainingRun
        client = self.durable.client
        payload = {**self.durable.payload(), 'pool': pool.pk}
        preflight = client.post('/api/v1/training-runs/preflight/', payload, format='json')
        self.assertEqual(preflight.data['status'], 'approved', preflight.data['checks'])
        response = client.post('/api/v1/training-runs/', {**payload, 'preflight_token': preflight.data['preflight_token']},
                               format='json', HTTP_IDEMPOTENCY_KEY=key)
        self.assertEqual(response.status_code, 201, response.data)
        return TrainingRun.all_objects.get(run_id=response.data['run_id'])

    def train(self, worker, run):
        from modelanvil.jobs.executor import execute_claim
        from modelanvil.jobs.models import JobAttempt, claim_job
        from modelanvil.runners.training.executor import training_worker_executor
        worker.refresh_from_db()
        descriptor = claim_job(worker)
        from modelanvil.jobs.models import WorkerPool
        self.assertIsNotNone(descriptor, (run.job.status, run.job.pool_id, worker.pool_id, WorkerPool.all_objects.get(pk=worker.pool_id).status,
                                          worker.slots, worker.drain_requested, run.job.tenant_id, worker.tenant_id))
        outcome = execute_claim(worker, descriptor, training_worker_executor)
        self.assertEqual(outcome['status'], JobAttempt.Status.SUCCEEDED, JobAttempt.all_objects.last().error)
        run.refresh_from_db()
        self.assertEqual(run.status, 'completed')
        return run

    def test_remote_run_matches_a_local_run(self):
        from modelanvil.compute import home_service
        from modelanvil.jobs.models import Worker
        from modelanvil.runners.training import scale_runtime
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        probe = lambda: {'observed': scale_runtime.observed_device('cpu'), 'packages': dict(scale_runtime.PACKAGES), 'memory_bytes': 16 * GIB}  # noqa: E731
        context = home_helper.running(Path(temp.name) / 'helper', name='Gaming PC', probe=probe, lease=None)
        _, state = context.__enter__()
        self.addCleanup(context.__exit__, None, None, None)
        computer = home_service.pair(tenant=self.durable.tenant.pk, address='127.0.0.1', port=state['port'], code=state['code'])
        worker = Worker.objects.get(pk=computer.worker_id)
        self.assertTrue(scale_runtime.capable_worker(worker), computer.last_error or worker.capabilities)

        local = self.train(self.durable.worker, self.launch(self.durable.pool, 'local-1'))
        remote = self.train(worker, self.launch(worker.pool, 'remote-1'))
        self.assertEqual(remote.hardware_config['pins']['accelerator']['home_computer'], str(computer.computer_id))
        self.assertEqual(remote.hardware_config['home_computer']['name'], 'Gaming PC')
        self.assertGreater(remote.hardware_config['home_computer']['bytes_sent'], 0)
        self.assertEqual([round(m['loss'], 6) for m in remote.metrics_log], [round(m['loss'], 6) for m in local.metrics_log])
        self.assertEqual(remote.output_model_version.metadata['weights_sha256'], local.output_model_version.metadata['weights_sha256'])
