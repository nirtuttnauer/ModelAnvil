"""Run ModelAnvil as the backend of the desktop app.

The desktop shell (desktop/src-tauri) starts this module as a child process::

    python -m modelanvil.desktop --data-dir <per-user data folder>

It keeps all writable state in the data folder, migrates the SQLite database,
creates a private single-user workspace on first launch, and serves the API and
the built web app on one loopback port. When the server is accepting requests it
prints one line to stdout that the shell waits for::

    MODELANVIL_DESKTOP_READY {"url": "http://127.0.0.1:47860/", "sign_in": "http://127.0.0.1:47860/api/v1/desktop/sign-in/?ticket=...", "token": "mkv_..."}

The token is a per-install owner API key. Only its hash is stored in the
database; the secret lives in ``desktop-key`` in the data folder (mode 0600) so
the shell can call the API. ``sign_in`` works once: it signs the window in with a
cookie that page scripts cannot read. The process exits when stdin closes, so the
backend never outlives the app, even if the app is killed.
"""
from __future__ import annotations

import argparse
import json
import os
import secrets
import socket
import subprocess
import sys
import logging
import threading
import time
from pathlib import Path

from modelanvil.core import installation_keys

READY_PREFIX = 'MODELANVIL_DESKTOP_READY '
DEFAULT_PORT = 47860
KEY_NAME = 'desktop-app'
DESKTOP_USER = 'you@desktop.modelanvil.local'
ROOT = Path(__file__).resolve().parent.parent


def _write_private(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, 'w', encoding='utf-8') as handle:
        handle.write(value)


def _read_or_create_secret(path: Path, factory) -> str:
    try:
        value = path.read_text(encoding='utf-8').strip()
        if value:
            return value
    except FileNotFoundError:
        pass
    value = factory()
    _write_private(path, value)
    return value


def configure_environment(data_dir: Path) -> None:
    """Point every writable path at the data folder before Django loads settings."""
    data_dir.mkdir(parents=True, exist_ok=True)
    installation_keys.prepare(data_dir)
    secret = _read_or_create_secret(data_dir / 'secret-key', lambda: secrets.token_urlsafe(50))
    os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'modelanvil.settings')
    os.environ['MODELANVIL_HOME'] = str(data_dir)
    os.environ['DJANGO_SECRET_KEY'] = secret
    os.environ['DJANGO_DEBUG'] = '0'
    os.environ['MODELANVIL_SELF_SERVICE_ACCOUNTS'] = '0'
    os.environ['DJANGO_ALLOWED_HOSTS'] = '127.0.0.1,localhost'
    os.environ.setdefault('MODELANVIL_DEVICE_LOCK_ROOT', str(data_dir / 'device-locks'))
    os.environ['MODELANVIL_DESKTOP'] = '1'
    # One person per desktop workspace: no teammates to show live.
    os.environ['MODELANVIL_LIVE'] = '0'
    # Installed builds carry no .git; desktop/scripts/prepare_backend.py records the revision.
    revision = ROOT / 'BUILD_REVISION'
    if revision.is_file():
        os.environ.setdefault('MODELANVIL_BUILD_REVISION', revision.read_text().strip())


def _port_is_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        if os.name != 'nt':
            # Right after a restart, closed connections still linger on the port. The server can use it, so it counts as free.
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind(('127.0.0.1', port))
        except OSError:
            return False
    return True


def choose_port(data_dir: Path, requested: int | None) -> int:
    """Reuse the last port so the web app's saved preferences (per origin) survive restarts."""
    if requested:
        return requested
    remembered = data_dir / 'port'
    candidates = []
    try:
        candidates.append(int(remembered.read_text().strip()))
    except (FileNotFoundError, ValueError):
        pass
    candidates.append(DEFAULT_PORT)
    for port in candidates:
        if 1024 <= port <= 65535 and _port_is_free(port):
            break
    else:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.bind(('127.0.0.1', 0))
            port = probe.getsockname()[1]
    remembered.write_text(str(port))
    return port


def ensure_workspace(data_dir: Path) -> str:
    """Create the single-user workspace once and return a working owner API key."""
    from django.db import transaction

    from modelanvil.identity.models import ApiKey, Membership, Project, Role, Team, Tenant, User, hash_api_key

    key_file = data_dir / 'desktop-key'
    with transaction.atomic():
        user = User.objects.filter(email=DESKTOP_USER).first()
        if user is None:
            user = User(email=DESKTOP_USER, name='You')
            user.set_unusable_password()
            user.save()
        membership = Membership.objects.filter(user=user, role=Role.OWNER).select_related('tenant').first()
        if membership is None:
            tenant = Tenant.objects.create(slug='desktop', name='My workspace')
            Membership.objects.create(tenant=tenant, user=user, role=Role.OWNER)
        else:
            tenant = membership.tenant
        if not Project.objects.filter(tenant_id=tenant.pk).exists():
            team, _ = Team.objects.get_or_create(tenant_id=tenant.pk, slug='local', defaults={'name': 'Local models'})
            Project.objects.create(tenant_id=tenant.pk, team=team, name='My first project', slug='my-first-project')

        secret = None
        try:
            secret = key_file.read_text(encoding='utf-8').strip() or None
        except FileNotFoundError:
            pass
        current = secret and ApiKey.objects.filter(
            tenant=tenant, secret_hash=hash_api_key(secret), role=Role.OWNER, is_active=True, expires_at__isnull=True
        ).exists()
        if not current:
            # A missing, revoked or foreign key is replaced; old desktop keys stop working.
            ApiKey.objects.filter(tenant=tenant, name=KEY_NAME).update(is_active=False)
            secret = 'mkv_' + secrets.token_urlsafe(32)
            ApiKey.objects.create(tenant=tenant, name=KEY_NAME, secret_hash=hash_api_key(secret),
                                  role=Role.OWNER, created_by=user)
            _write_private(key_file, secret)
    return secret


def build_application():
    """Django plus the built web app (web/dist) on one origin, as the Vite dev proxy does."""
    from django.core.wsgi import get_wsgi_application
    from whitenoise import WhiteNoise

    from modelanvil.core import page_policy

    dist = Path(os.environ.get('MODELANVIL_WEB_DIST') or ROOT / 'web' / 'dist')
    if not (dist / 'index.html').is_file():
        raise SystemExit(f'The built web app is missing at {dist}. Run "npm run build" in web/.')
    # Hashed Vite bundles can be cached forever; index.html must not be.
    return page_policy.protected(WhiteNoise(get_wsgi_application(), root=str(dist), index_file=True, autorefresh=False,
                                            immutable_file_test=lambda _path, url: url.startswith('/assets/')))


def watch_parent() -> None:
    """Exit when the desktop shell closes our stdin, which it does when it quits or dies.

    The pipe moves to a private descriptor and stdin becomes the null device. On
    Windows a thread blocked reading the inherited pipe would otherwise stall
    every subprocess the backend starts, because each one inherits stdin.
    """
    pipe = os.dup(0)
    null = os.open(os.devnull, os.O_RDONLY)
    os.dup2(null, 0)
    os.close(null)
    if os.name == 'nt':
        import ctypes
        import msvcrt
        ctypes.windll.kernel32.SetStdHandle(-10, msvcrt.get_osfhandle(0))  # STD_INPUT_HANDLE

    def wait() -> None:
        try:
            while os.read(pipe, 4096):
                pass
        except OSError:
            pass
        os._exit(0)

    threading.Thread(target=wait, name='parent-watch', daemon=True).start()


def training_device() -> str | None:
    from modelanvil.desktop_runtime import training_device as detect
    return detect()


class TrainingSupervisor:
    """Keeps the managed training service (run_managed_training) running beside the API.

    It runs as a child process that exits with this one. When the service stops
    (for example because the training runtime isn't installed yet) it is started
    again after a growing delay, or at once after the runtime is installed.
    """

    def __init__(self, data_dir: Path, device: str):
        self.data_dir, self.device = data_dir, device
        self.wake = threading.Event()

    def restart_soon(self) -> None:
        self.wake.set()

    def command(self) -> list[str]:
        return [sys.executable, '-s', '-m', 'modelanvil.desktop', '--data-dir', str(self.data_dir),
                '--service', 'training', '--device', self.device]

    def run(self) -> None:
        delay = 5.0
        log_path = self.data_dir / 'logs' / 'training-service.log'
        log_path.parent.mkdir(parents=True, exist_ok=True)
        while True:
            from modelanvil import desktop_runtime

            # Without the runtime the service would only report that it is missing.
            if desktop_runtime.status()['state'] == 'installed':
                started = time.monotonic()
                with log_path.open('a', encoding='utf-8') as log:
                    child = subprocess.Popen(self.command(), cwd=str(ROOT), stdin=subprocess.PIPE, stdout=log,
                                             stderr=subprocess.STDOUT, env=os.environ.copy(),
                                             creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
                    while child.poll() is None:
                        if self.wake.wait(1):
                            self.wake.clear()
                            child.terminate()
                            child.wait(10)
                            delay = 0
                if time.monotonic() - started > 300:
                    delay = 5.0
            self.wake.wait(delay)
            self.wake.clear()
            delay = min(max(delay, 5.0) * 2, 300.0)

    def start(self) -> None:
        threading.Thread(target=self.run, name='training-supervisor', daemon=True).start()


class WorkerSupervisor:
    """Keep one desktop-managed recipe or specialist worker alive beside the API."""

    def __init__(self, data_dir: Path, service: str, label: str, arguments: list[str], log_name: str):
        self.data_dir, self.service, self.label = data_dir, service, label
        self.arguments, self.log_name = arguments, log_name
        self.status_name = log_name.removesuffix('.log') + '.json'
        self.wake = threading.Event()

    def command(self) -> list[str]:
        return [sys.executable, '-s', '-m', 'modelanvil.desktop', '--data-dir', str(self.data_dir),
                '--service', self.service, *self.arguments]

    def write_status(self, state: str, **detail) -> None:
        path = self.data_dir / 'logs' / self.status_name
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps({'worker': self.service, 'label': self.label, 'state': state,
            'log_path': str(self.data_dir / 'logs' / self.log_name), 'updated_at': time.time(), **detail},
            sort_keys=True))
        os.replace(temporary, path)

    def run(self) -> None:
        delay = 5.0
        log_path = self.data_dir / 'logs' / self.log_name
        log_path.parent.mkdir(parents=True, exist_ok=True)
        while True:
            self.write_status('starting')
            with log_path.open('a', encoding='utf-8') as log:
                child = subprocess.Popen(self.command(), cwd=str(ROOT), stdin=subprocess.PIPE, stdout=log,
                    stderr=subprocess.STDOUT, env=os.environ.copy(),
                    creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
                self.write_status('running', pid=child.pid)
                code = child.wait()
            if code == 0:
                self.write_status('stopped')
            else:
                self.write_status('error', exit_code=code,
                    error=f'{self.label} stopped with exit code {code}. See {log_path}.')
            self.wake.wait(delay)
            self.wake.clear()
            delay = min(max(delay, 5.0) * 2, 300.0)

    def start(self) -> None:
        threading.Thread(target=self.run, name=f'{self.service}-supervisor', daemon=True).start()


def ensure_desktop_worker_pools() -> dict[str, int]:
    """Create the local pools and attempt budgets used by desktop-managed workers."""
    from modelanvil.budgets.models import BudgetPolicy
    from modelanvil.identity.models import Membership, Role, Tenant
    from modelanvil.jobs.models import WorkerPool

    # Not by the workspace's name: a workspace restored from a local checkout keeps its own.
    membership = Membership.objects.filter(user__email=DESKTOP_USER, role=Role.OWNER).select_related('tenant').first()
    tenant = membership.tenant if membership else Tenant.objects.filter(slug='desktop').first()
    if tenant is None:
        raise ValueError('The desktop workspace is not initialized yet.')
    pools = {}
    for key, name, unit, policy_name in (
        ('recipes', 'Desktop recipes', 'recipe_attempts', 'Desktop recipe allowance'),
        ('specialists', 'Desktop specialists', 'specialist_attempts', 'Desktop specialist allowance'),
    ):
        pool, _ = WorkerPool.all_objects.get_or_create(tenant_id=tenant.pk, name=name,
            defaults={'queue_name': name.lower().replace(' ', '-'), 'status': 'active', 'result_egress': 'envelope'})
        BudgetPolicy.all_objects.get_or_create(tenant_id=tenant.pk, name=policy_name,
            defaults={'period': BudgetPolicy.Period.LIFETIME, 'unit': unit, 'limit_amount': 10000,
                      'currency': '', 'enabled': True, 'stop_behavior': 'stop'})
        pools[key] = pool.pk
    return pools


def desktop_worker_status(data_dir: Path | None = None) -> list[dict]:
    """Read the small status files written by the managed worker supervisors."""
    from django.conf import settings
    home = data_dir or Path(settings.MODELANVIL_HOME)
    workers = []
    for name, label in (('recipes', 'Recipe worker'), ('specialist-cpu', 'Specialist CPU worker'),
                        ('specialist-mlx', 'Specialist Metal worker')):
        path = home / 'logs' / f'{name}.json'
        try:
            status = json.loads(path.read_text())
        except (FileNotFoundError, ValueError):
            status = {'worker': name, 'label': label, 'state': 'unavailable', 'updated_at': None,
                      'log_path': str(home / 'logs' / f'{name}.log'), 'error': None}
        status.setdefault('label', label)
        status.setdefault('error', None)
        status.setdefault('log_path', str(home / 'logs' / f'{name}.log'))
        workers.append(status)
    return workers


def start_desktop_workers(data_dir: Path) -> None:
    """Start recipe work everywhere and specialist work when its runtime is installed."""
    import platform

    pools = ensure_desktop_worker_pools()
    WorkerSupervisor(data_dir, 'recipes', 'Recipe worker',
        ['--pool-id', str(pools['recipes']), '--worker-name', 'Desktop recipe worker'], 'recipes.log').start()
    python = os.environ.get('MODELANVIL_SPECIALIST_PYTHON')
    devices = ['cpu']
    if sys.platform == 'darwin' and platform.machine().lower() == 'arm64':
        devices.append('mlx:0')
    for device in devices:
        name = 'specialist-cpu' if device == 'cpu' else 'specialist-mlx'
        label = 'Specialist CPU worker' if device == 'cpu' else 'Specialist Metal worker'
        if not python:
            status = WorkerSupervisor(data_dir, name, label, [], f'{name}.log')
            status.write_status('unavailable', error='Install and configure the specialist runtime to run document jobs.')
            continue
        WorkerSupervisor(data_dir, 'specialists', label,
            ['--pool-id', str(pools['specialists']), '--worker-name', f'Desktop specialist {device}',
             '--device', device], f'{name}.log').start()


def start_model_builds() -> None:
    """Carry model builds forward in the app process, so a build started before bed finishes overnight.

    Builds call the same in-process API the window uses, which keeps the teacher model warm between steps.
    """
    def loop() -> None:
        from django.db import close_old_connections

        from modelanvil.builds.pipeline import run_due
        while True:
            try:
                worked = run_due()
            except Exception:  # noqa: BLE001 - the loop must outlive one bad pass
                logging.getLogger(__name__).exception('model build pass failed')
                worked = 0
            finally:
                close_old_connections()
            time.sleep(1.0 if worked else 5.0)

    threading.Thread(target=loop, name='model-builds', daemon=True).start()


class HomeTrainingSupervisor(TrainingSupervisor):
    """Experimental: keeps the service that sends queued training to paired home computers running."""

    def __init__(self, data_dir: Path):
        super().__init__(data_dir, 'remote')

    def command(self) -> list[str]:
        return [sys.executable, '-s', '-m', 'modelanvil.desktop', '--data-dir', str(self.data_dir), '--service', 'home-training']

    def run(self) -> None:
        delay = 5.0
        log_path = self.data_dir / 'logs' / 'home-training.log'
        log_path.parent.mkdir(parents=True, exist_ok=True)
        while True:
            with log_path.open('a', encoding='utf-8') as log:
                child = subprocess.Popen(self.command(), cwd=str(ROOT), stdin=subprocess.PIPE, stdout=log,
                                         stderr=subprocess.STDOUT, env=os.environ.copy(),
                                         creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
                child.wait()
            self.wake.wait(delay)
            delay = min(delay * 2, 300.0)


def start_home_training(data_dir: Path) -> None:
    """With MODELANVIL_EXPERIMENTAL_HOME_TRAINING=1: run paired computers' jobs, and helper mode if it was left on."""
    from modelanvil import experiments

    if not experiments.enabled('HOME_TRAINING'):
        return
    HomeTrainingSupervisor(data_dir).start()
    if (data_dir / 'home-helper' / 'enabled').exists():
        from modelanvil.compute import home_service

        def resume() -> None:
            try:
                home_service.start_helper()
            except Exception as exc:  # noqa: BLE001 - the Home computers panel shows it is off
                print(f'Helper mode did not start: {exc}', file=sys.stderr, flush=True)

        threading.Thread(target=resume, name='home-helper-resume', daemon=True).start()


def start_phone_link(data_dir: Path) -> None:
    """With MODELANVIL_EXPERIMENTAL_PHONE_HELPER=1: start the phone link again if it was left on."""
    from modelanvil import experiments

    if not experiments.enabled('PHONE_HELPER') or not (data_dir / 'phone-link' / 'enabled').exists():
        return
    from modelanvil.compute import phone_service

    def resume() -> None:
        try:
            phone_service.start_link()
        except Exception as exc:  # noqa: BLE001 - the Phones panel shows it is off
            print(f'The phone link did not start: {exc}', file=sys.stderr, flush=True)

    threading.Thread(target=resume, name='phone-link-resume', daemon=True).start()


def run_service(name: str, device: str | None = None, pool_id: int | None = None,
                worker_name: str | None = None) -> None:
    from django.core.management import call_command

    if name == 'training':
        call_command('run_managed_training', device=device)
    elif name == 'home-helper':
        call_command('run_home_helper')
    elif name == 'home-training':
        call_command('run_home_training')
    elif name == 'phone-link':
        call_command('run_phone_link')
    elif name == 'recipes':
        if pool_id is None or not worker_name:
            raise SystemExit('Recipe service requires a pool and worker name.')
        call_command('run_recipes', pool_id=pool_id, name=worker_name, device='cpu')
    elif name == 'specialists':
        if pool_id is None or not worker_name or device not in {'cpu', 'mps:0', 'mlx:0'}:
            raise SystemExit('Specialist service requires a pool, worker name and supported device.')
        call_command('run_specialists', pool_id=pool_id, name=worker_name, device=device)
    else:
        raise SystemExit(f'Unknown service: {name}')


def migrate_with_rollback_snapshot(data_dir: Path) -> None:
    """Migrate, after copying the database if a new version is about to change it.

    The copy lets the shell go back to the previous version if this one fails
    to start after an update (see modelanvil/desktop_updates.py).
    """
    from django.conf import settings
    from django.core.management import call_command

    from modelanvil import desktop_updates
    from modelanvil.version import current_version

    version = current_version()
    database = settings.DATABASES['default']
    if database['ENGINE'].endswith('sqlite3'):
        try:
            desktop_updates.snapshot_before_migrate(data_dir, version, Path(database['NAME']))
        except Exception as error:  # noqa: BLE001 - a missing snapshot only limits rollback
            logging.getLogger(__name__).warning('Could not copy the database before migrating: %s', error)
    call_command('migrate', interactive=False, verbosity=0)
    desktop_updates.record_migrated(data_dir, version)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--data-dir', type=Path, required=True, help='Per-user folder for the database, artifacts and models.')
    parser.add_argument('--port', type=int, help='Loopback port. Defaults to the last one used, then 47860, then any free port.')
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--no-stdin-watch', action='store_true', help='Keep running when stdin closes (for manual runs).')
    parser.add_argument('--service', choices=['training', 'home-helper', 'home-training', 'phone-link',
        'recipes', 'specialists'], help=argparse.SUPPRESS)
    parser.add_argument('--device', help=argparse.SUPPRESS)
    parser.add_argument('--pool-id', type=int, help=argparse.SUPPRESS)
    parser.add_argument('--worker-name', help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    data_dir = args.data_dir.expanduser().resolve()
    if not args.no_stdin_watch:
        watch_parent()
    sys.path.insert(0, str(ROOT))
    if args.service:
        configure_environment(data_dir)
        _setup(data_dir)
        run_service(args.service, args.device, args.pool_id, args.worker_name)
        return

    from modelanvil import desktop_restore, file_location

    # A restored workspace takes its place now, before anything reads the secret key or opens the database.
    desktop_restore.apply(data_dir)
    file_location.apply(data_dir)
    try:
        serve(data_dir, args.port, args.threads)
    except (Exception, SystemExit) as error:
        desktop_restore.start_failed(data_dir, error)
        raise


def _setup(data_dir: Path) -> None:
    import django

    from modelanvil import desktop_runtime

    desktop_runtime.activate(data_dir)
    django.setup()


def serve(data_dir: Path, requested_port: int | None, threads: int) -> None:
    from modelanvil import desktop_restore, desktop_runtime, file_location

    configure_environment(data_dir)
    _setup(data_dir)
    migrate_with_rollback_snapshot(data_dir)
    token = ensure_workspace(data_dir)
    application = build_application()
    port = choose_port(data_dir, requested_port)
    device = training_device()
    if device:
        supervisor = TrainingSupervisor(data_dir, device)
        desktop_runtime.on_installed(supervisor.restart_soon)
        supervisor.start()
    start_model_builds()
    try:
        start_desktop_workers(data_dir)
    except Exception:  # noqa: BLE001 - worker status is visible without preventing the API from starting
        logging.getLogger(__name__).exception('could not start desktop workers')
    from modelanvil import desktop_backups

    desktop_backups.start_schedule()
    from modelanvil.ops import cleanup

    cleanup.start_schedule()
    start_home_training(data_dir)
    start_phone_link(data_dir)

    from waitress import create_server

    # send_bytes=1 flushes each chunk, so streamed chat tokens reach the window as they arrive.
    server = create_server(application, host='127.0.0.1', port=port, threads=threads,
                           send_bytes=1, ident='ModelAnvil', clear_untrusted_proxy_headers=True)
    desktop_restore.started(data_dir)
    file_location.remove_old_later(data_dir)
    from modelanvil.identity import browser_keys

    ticket = browser_keys.new_ticket(token)
    address = f'http://127.0.0.1:{port}/'
    print(READY_PREFIX + json.dumps({'url': address, 'sign_in': f'{address}api/v1/desktop/sign-in/?ticket={ticket}', 'token': token, 'data_dir': str(data_dir)}), flush=True)
    server.run()


if __name__ == '__main__':
    main()
