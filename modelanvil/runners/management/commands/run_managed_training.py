"""One installation-owned service runs local training for isolated user workspaces."""
from pathlib import Path
import signal
import threading
import time

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError
from django.db import close_old_connections
from django.db.models import Q
from django.utils import timezone

from modelanvil import file_location
from modelanvil.core.privacy import starter_model_allowed
from modelanvil.core.tenancy import reset_context, set_active_tenant
from modelanvil.jobs.executor import execute_one
from modelanvil.jobs.models import JobAttempt, Worker, reconcile_expired_leases
from modelanvil.runners.models import LocalTrainingHost
from modelanvil.runners.training import hf_runtime
from modelanvil.runners.training.hardware import total_memory_bytes
from modelanvil.runners.training.managed import refresh_evaluation_capabilities, starter_model_missing, verified_model_directory, recommended_source
from modelanvil.runners.training.managed_executor import managed_executor
from modelanvil.runners.guided_evaluation import CONTRACT_DIGEST as EVALUATION_CONTRACT
from modelanvil.runners.eval_worker import BUILD_DIGEST as EVALUATION_BUILD


def try_exclusive_lock(handle):
    """Non-blocking exclusive lock on POSIX (flock) and Windows (msvcrt), held until the file closes."""
    try:
        import fcntl
    except ImportError:  # Windows
        import msvcrt
        handle.seek(0)
        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            return False
        return True
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    return True


def managed_workers():
    """Training workers and the separate managed native-evaluation workers share this one service."""
    return Worker.all_objects.filter(capabilities__managed_local=True).filter(
        Q(capabilities__training_runtime=hf_runtime.CONTRACT_DIGEST)
        | Q(capabilities__evaluation_runtime=EVALUATION_CONTRACT, capabilities__evaluation_build=EVALUATION_BUILD))


def free_stopped_workers():
    """Give managed workers back the slot that a cancelled job left taken when its service died.

    ``reconcile_expired_leases`` keeps such a slot until the worker is known to have stopped. Only one service runs per
    installation and it works on one job at a time, so between jobs a managed worker without a running attempt is idle.
    On macOS and Linux, a trainer process that outlived its service still holds the device lease, which refuses a second
    training beside it.
    Managed workers are always created with one slot."""
    idle = managed_workers().filter(slots__lt=1).exclude(
        pk__in=JobAttempt.all_objects.filter(status=JobAttempt.Status.RUNNING, worker__isnull=False).values('worker_id'))
    return idle.update(slots=1)


class Command(BaseCommand):
    help = 'Run the managed local GPU service. End users launch training through the browser.'

    def add_arguments(self, parser):
        parser.add_argument('--device', default='mps:0')
        parser.add_argument('--once', action='store_true')

    def handle(self, *args, **options):
        folder = settings.MODELANVIL_FILES_FOLDER
        if folder and not file_location.connected(folder):
            self.stdout.write('Waiting for the drive with your model files.')
            while not file_location.connected(folder):
                if options['once']:
                    raise CommandError(file_location.AWAY)
                time.sleep(2)
        # On the computer itself: an open lock file would keep the person from ejecting the drive.
        root = settings.MODELANVIL_HOME / 'storage' if folder else Path(settings.MODELANVIL['artifact_root'])
        root.mkdir(parents=True, exist_ok=True)
        with (root / 'managed-training.lock').open('a+') as lock:
            if not try_exclusive_lock(lock):
                raise CommandError('A managed training service is already running for this installation.')
            self.run_service(options)

    def run_service(self, options):
        folder = settings.MODELANVIL_FILES_FOLDER
        host, _ = LocalTrainingHost.objects.get_or_create(name='local')
        LocalTrainingHost.objects.filter(pk=host.pk).update(status='starting', error='', last_heartbeat_at=timezone.now())
        stopped = threading.Event()
        state = {'status': 'starting'}
        saving = threading.Lock()  # so the heartbeat can't write 'starting' over the 'ready' that was just saved
        build = hf_runtime.build_digest()

        def heartbeat():
            try:
                while not stopped.is_set():
                    close_old_connections()
                    with saving:
                        LocalTrainingHost.objects.filter(pk=host.pk).update(status=state['status'], last_heartbeat_at=timezone.now())
                    workers = managed_workers()
                    if state['status'] in ('ready', 'training'):
                        workers.filter(status='offline', drain_requested=False).update(status='available')
                        workers.update(last_heartbeat_at=timezone.now())
                        current = LocalTrainingHost.objects.filter(pk=host.pk).first()
                        if current and current.memory_bytes:
                            for worker in workers.filter(capabilities__training_runtime=hf_runtime.CONTRACT_DIGEST):
                                refresh_evaluation_capabilities(worker, current)
                    stopped.wait(2)
            finally:
                close_old_connections()

        previous_term = signal.getsignal(signal.SIGTERM)
        def stop_service(signum, frame):
            raise KeyboardInterrupt()
        signal.signal(signal.SIGTERM, stop_service)
        thread = threading.Thread(target=heartbeat, daemon=True)
        thread.start()
        try:
            hf_runtime.require_packages()
            observed = hf_runtime.observed_device(options['device'])
            memory = total_memory_bytes()
            if not memory or memory < hf_runtime.LIMITS['memory_bytes']:
                raise ValueError('Local training requires at least 8 GiB host memory.')
            LocalTrainingHost.objects.filter(pk=host.pk).update(device=observed['device']['id'], memory_bytes=memory)
            if recommended_source() == hf_runtime.LARGE_GUIDED_SOURCE:
                hf_runtime.require_adapter_package()
            missing = starter_model_missing()
            if missing and not options['once'] and (settings.MODELANVIL_OFFLINE or not starter_model_allowed()):
                self.stdout.write('Training needs a starter model. The owner can allow its download on the Get started page.')
                state['status'] = 'needs_model'
                while starter_model_missing() and (settings.MODELANVIL_OFFLINE or not starter_model_allowed()):
                    close_old_connections()
                    if hf_runtime.build_digest() != build:
                        raise ValueError('Training code changed. Restart ModelAnvil to use the updated runtime.')
                    time.sleep(2)
            if missing:
                state['status'] = 'downloading'
            verified_model_directory(download=True)
            with saving:
                LocalTrainingHost.objects.filter(pk=host.pk).update(device=observed['device']['id'], memory_bytes=memory,
                    build_digest=build, status='ready', error='', last_heartbeat_at=timezone.now())
                state['status'] = 'ready'
            self.stdout.write('Managed local training is ready. Users can fine-tune from the browser.')
            while True:
                close_old_connections()
                if hf_runtime.build_digest() != build:
                    raise ValueError('Training code changed. Restart ModelAnvil to use the updated runtime.')
                reconcile_expired_leases()
                if folder and not file_location.connected(folder) and not options['once']:
                    time.sleep(2)  # leave queued training alone until its files are back
                    continue
                free_stopped_workers()
                workers = managed_workers().order_by('last_heartbeat_at', 'pk')
                claimed = False
                for worker in workers:
                    reset_context()
                    set_active_tenant(worker.tenant_id)
                    if worker.status == 'offline' and not worker.drain_requested:
                        Worker.all_objects.filter(pk=worker.pk).update(status='available')
                        worker.refresh_from_db()
                    state['status'] = 'training'
                    outcome = execute_one(worker, managed_executor)
                    state['status'] = 'ready'
                    if outcome.get('claimed'):
                        self.stdout.write(f'Training job finished: {outcome.get("status", "unknown")}')
                        claimed = True
                        break
                if options['once']:
                    return
                if not claimed:
                    time.sleep(1)
        except KeyboardInterrupt:
            self.stdout.write('Managed local training stopped.')
        except Exception as exc:
            state['status'] = 'error'
            # Fixed errors from runtime checks are safe; third-party download diagnostics stay in logs.
            message = str(exc) if isinstance(exc, ValueError) else 'Local model preparation failed. Check the installation service and retry.'
            LocalTrainingHost.objects.filter(pk=host.pk).update(error=message[:400])
            raise CommandError(message) from None
        finally:
            signal.signal(signal.SIGTERM, previous_term)
            stopped.set()
            thread.join(timeout=5)
            LocalTrainingHost.objects.filter(pk=host.pk).update(status=state['status'] if state['status'] == 'error' else 'offline',
                last_heartbeat_at=timezone.now())
            Worker.all_objects.filter(capabilities__managed_local=True).update(status='offline')
            reset_context()
