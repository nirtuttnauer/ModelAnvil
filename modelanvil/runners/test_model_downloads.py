"""Parallel, resumable Hub downloads: progress, disk-space checks and partial-file cleanup, without network."""
import hashlib
import importlib.util
import tempfile
import threading
import time
from types import SimpleNamespace
from unittest import skipUnless
from unittest.mock import patch

from django.conf import settings
from django.test import TransactionTestCase, override_settings
from rest_framework.test import APIClient

from modelanvil.artifacts.storage import artifact_storage_backend
from modelanvil.core.tenancy import set_active_project, set_active_tenant
from modelanvil.identity.models import ApiKey, Project, Role, Team, Tenant, generate_api_key
from modelanvil.runners import model_catalog
from modelanvil.runners.models import ModelImport

GIB = 1024 ** 3
HAS_REQUESTS = importlib.util.find_spec('requests') is not None


class Reply:
    def __init__(self, body, status=200, offset=0, total=None):
        self.body, self.status_code = body, status
        self.headers = {'Content-Range': f'bytes {offset}-{offset + len(body) - 1}/{total}'} if status == 206 else {}
    def raise_for_status(self): pass
    def __enter__(self): return self
    def __exit__(self, *args): return False
    def iter_content(self, chunk_size): return iter([self.body[i:i + 4] for i in range(0, len(self.body), 4)])


class ModelDownloadTests(TransactionTestCase):
    def setUp(self):
        storage = tempfile.TemporaryDirectory(); self.addCleanup(storage.cleanup)
        override = override_settings(MODELANVIL={**settings.MODELANVIL, 'artifact_backend': 'filesystem', 'artifact_root': storage.name})
        override.enable(); self.addCleanup(override.disable)
        self.tenant = Tenant.objects.create(slug='downloads', name='Downloads')
        set_active_tenant(self.tenant.pk); self.addCleanup(set_active_tenant, None)
        team = Team.objects.create(tenant_id=self.tenant.pk, name='team', slug='team')
        self.project = Project.objects.create(tenant_id=self.tenant.pk, team=team, name='one', slug='one')
        set_active_project(self.project.pk); self.addCleanup(set_active_project, None)
        secret, hashed = generate_api_key()
        ApiKey.objects.create(tenant=self.tenant, project=self.project, name='engineer', role=Role.ENGINEER, secret_hash=hashed)
        self.client = APIClient(); self.client.credentials(HTTP_AUTHORIZATION=f'Bearer {secret}', HTTP_X_PROJECT_ID=str(self.project.pk))

    def make_import(self, files, revision='a' * 40, key='k'):
        return ModelImport.all_objects.create(tenant_id=self.tenant.pk, project=self.project, name='Model', repo_id='owner/model',
            revision=revision, files=files, license_expression='apache-2.0', input_digest='b' * 64, idempotency_key=key)

    def cache(self, item):
        path = artifact_storage_backend().root / '.model-cache' / str(self.tenant.pk) / str(self.project.pk) / item.revision
        path.mkdir(parents=True, exist_ok=True)
        return path

    @skipUnless(HAS_REQUESTS, 'The optional download runtime is not installed')
    def test_download_resumes_reports_bytes_and_drops_the_cache_copy_after_verification(self):
        raw = b'0123456789abcdefghij'
        pin = {'byte_size': len(raw), 'sha256': hashlib.sha256(raw).hexdigest()}
        item = self.make_import({'model.safetensors': pin})
        (self.cache(item) / 'model.safetensors.partial').write_bytes(raw[:8])
        tracker = model_catalog.DownloadTracker(item)
        self.assertEqual(tracker.bytes['model.safetensors'], 8)
        context = SimpleNamespace(heartbeat=lambda progress=None: True, tracker=tracker)
        with patch('requests.sessions.Session.get', return_value=Reply(raw[8:], 206, 8, len(raw))) as get:
            ref = model_catalog.download_file(item, 'model.safetensors', pin, context)
        self.assertEqual(get.call_args.kwargs['headers'], {'Range': 'bytes=8-'})
        self.assertEqual((ref['sha256'], tracker.bytes['model.safetensors']), (pin['sha256'], len(raw)))
        self.assertFalse((self.cache(item) / 'model.safetensors.partial').exists())
        tracker.save(force=True)
        progress = ModelImport.all_objects.get(pk=item.pk).progress
        self.assertEqual((progress['bytes_done'], progress['bytes_total'], progress['files']['model.safetensors']['bytes']), (20, 20, 20))

    @skipUnless(HAS_REQUESTS, 'The optional download runtime is not installed')
    def test_cancellation_stops_a_transfer_and_keeps_the_partial_for_resume(self):
        raw = b'x' * 40
        pin = {'byte_size': len(raw), 'sha256': hashlib.sha256(raw).hexdigest()}
        item = self.make_import({'model.safetensors': pin})
        stop = threading.Event(); stop.set()
        with patch('requests.sessions.Session.get', return_value=Reply(raw)), self.assertRaisesMessage(ValueError, 'cancelled'):
            model_catalog.fetch_partial(item, 'model.safetensors', pin, stop)
        self.assertTrue((self.cache(item) / 'model.safetensors.partial').exists())

    def test_prefetch_runs_files_at_the_same_time_and_heartbeats_with_progress(self):
        files = {f'model-0000{i}-of-00003.safetensors': {'byte_size': 10, 'sha256': None} for i in range(1, 4)}
        item = self.make_import(files)
        tracker = model_catalog.DownloadTracker(item)
        running, peak, lock = [0], [0], threading.Lock()
        def fetch(item, name, pin, stop, tracker):
            with lock:
                running[0] += 1; peak[0] = max(peak[0], running[0])
            time.sleep(0.2)
            tracker.update(name, pin['byte_size'])
            with lock:
                running[0] -= 1
        beats = []
        context = SimpleNamespace(heartbeat=lambda progress=None: beats.append(progress) or True)
        with patch.object(model_catalog, 'fetch_partial', side_effect=fetch), override_settings(MODELANVIL_MODEL_IMPORT_PARALLEL=3):
            self.assertTrue(model_catalog.prefetch_files(item, list(files.items()), context, tracker))
        self.assertEqual(peak[0], 3)
        self.assertEqual(beats[-1], 1.0)
        self.assertEqual(ModelImport.all_objects.get(pk=item.pk).progress['bytes_done'], 30)

    def test_prefetch_stops_every_transfer_when_the_job_is_cancelled(self):
        files = {f'part{i}.safetensors': {'byte_size': 10, 'sha256': None} for i in range(2)}
        item = self.make_import(files)
        seen = []
        def fetch(item, name, pin, stop, tracker):
            for _ in range(50):
                if stop.is_set():
                    seen.append(name); raise ValueError('Model download cancelled or lease lost.')
                time.sleep(0.05)
        with patch.object(model_catalog, 'fetch_partial', side_effect=fetch):
            ok = model_catalog.prefetch_files(item, list(files.items()), SimpleNamespace(heartbeat=lambda progress=None: False), model_catalog.DownloadTracker(item))
        self.assertFalse(ok)
        self.assertEqual(sorted(seen), sorted(files))

    def test_disk_space_is_checked_before_a_download_is_queued(self):
        files = {'a.gguf': {'byte_size': 4 * GIB, 'sha256': None}}
        with patch('shutil.disk_usage', return_value=SimpleNamespace(total=100 * GIB, used=95 * GIB, free=5 * GIB)):
            with self.assertRaisesMessage(ValueError, 'Not enough disk space'):
                model_catalog.require_disk_space(files, self.tenant.pk, self.project.pk)
        with patch('shutil.disk_usage', return_value=SimpleNamespace(total=100 * GIB, used=10 * GIB, free=90 * GIB)):
            model_catalog.require_disk_space(files, self.tenant.pk, self.project.pk)

    def test_storage_status_and_clearing_partials_spare_live_downloads(self):
        from modelanvil.jobs.models import Job, WorkerPool
        pool = WorkerPool.objects.create(tenant_id=self.tenant.pk, name='p', queue_name='p')
        idle = self.make_import({'a.gguf': {'byte_size': 10, 'sha256': None}}, revision='c' * 40, key='idle')
        live = self.make_import({'b.gguf': {'byte_size': 10, 'sha256': None}}, revision='d' * 40, key='live')
        live.job = Job.all_objects.create(tenant_id=self.tenant.pk, project=self.project, pool=pool, name='live', status='running', payload={}, requirements={})
        live.save()
        (self.cache(idle) / 'a.gguf.partial').write_bytes(b'x' * 7)
        (self.cache(live) / 'b.gguf.partial').write_bytes(b'y' * 5)
        status = self.client.get('/api/v1/model-imports/storage/')
        self.assertEqual(status.status_code, 200, status.content)
        self.assertEqual((status.data['partial_bytes'], status.data['partial_files'], status.data['filesystem']), (12, 2, True))
        self.assertGreater(status.data['free_bytes'], 0)
        cleared = self.client.post('/api/v1/model-imports/clear-partials/', {}, format='json')
        self.assertEqual(cleared.status_code, 200, cleared.content)
        self.assertEqual((cleared.data['removed_files'], cleared.data['removed_bytes']), (1, 7))
        self.assertFalse((self.cache(idle) / 'a.gguf.partial').exists())
        self.assertTrue((self.cache(live) / 'b.gguf.partial').exists())

    def test_progress_is_part_of_the_import_listing(self):
        item = self.make_import({'a.gguf': {'byte_size': 10, 'sha256': None}})
        ModelImport.all_objects.filter(pk=item.pk).update(progress={'bytes_done': 4, 'bytes_total': 10})
        rows = self.client.get('/api/v1/model-imports/').data['results']
        self.assertEqual(rows[0]['progress'], {'bytes_done': 4, 'bytes_total': 10})
