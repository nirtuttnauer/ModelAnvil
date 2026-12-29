"""Helper mode: let your other ModelAnvil computers train on this one (experimental).

Runs a small HTTPS service on the local network (port 47870) plus a discovery responder
(UDP 47871). A paired computer uploads verified files once (they are cached by SHA-256),
starts a trainer job, reads its JSON events and downloads checkpoints and the finished
model. The trainer is this installation's own ``scale/trainer.py``; the paired computer
refuses to send work when the two trainers differ.

Rules that keep it a home-only service:

* only loopback, private and link-local peers are answered, on TCP and UDP;
* every request except ``hello`` and ``pair`` needs a token issued at pairing;
* the pairing code expires after 10 minutes and after 5 wrong tries;
* one job at a time; a paired computer can replace its own job (after a restart) but
  not another computer's;
* jobs read only files inside their own folder and the trainer gets no ModelAnvil or
  database settings.

Start it with ``python manage.py run_home_helper`` or from the desktop app.
"""
from __future__ import annotations

import contextlib
import datetime
import hashlib
import json
import os
import platform
import secrets
import select
import shutil
import signal
import socket
import ssl
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from modelanvil.compute import home_protocol as protocol

EVENT_PREFIX = '@@modelanvil '
MAX_UPLOAD_BYTES = 64 * 1024**3
MAX_JSON_BYTES = 4 * 1024**2
CACHE_CHECK_SECONDS = 3600  # a helper can stay on for months, so old files are looked for while it runs
IDLE_JOB_SECONDS = 15 * 60  # stop a job nobody has asked about for this long
CACHE_DAYS = 14
OBSERVE_SECONDS = 60


def _write_private(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{uuid.uuid4().hex}.tmp')
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, 'wb') as handle:
        handle.write(data)
    os.replace(temporary, path)


def ensure_certificate(directory: Path) -> tuple[Path, Path, str]:
    """A self-signed certificate for this helper. Its fingerprint is what paired computers pin."""
    cert, key = directory / 'cert.pem', directory / 'key.pem'
    if not (cert.is_file() and key.is_file()):
        from cryptography import x509
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import ec
        from cryptography.x509.oid import NameOID
        private = ec.generate_private_key(ec.SECP256R1())
        name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, 'ModelAnvil home helper')])
        now = datetime.datetime.now(datetime.timezone.utc)
        certificate = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(private.public_key())
                       .serial_number(x509.random_serial_number()).not_valid_before(now - datetime.timedelta(days=1))
                       .not_valid_after(now + datetime.timedelta(days=3650)).sign(private, hashes.SHA256()))
        _write_private(key, private.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                                  serialization.NoEncryption()))
        _write_private(cert, certificate.public_bytes(serialization.Encoding.PEM))
    der = ssl.PEM_cert_to_DER_cert(cert.read_text())
    return cert, key, protocol.fingerprint(der)


def lan_addresses() -> list[str]:
    """Addresses other computers at home can use to reach this one."""
    found = []
    for target in ('192.168.255.255', '10.255.255.255', '172.31.255.255'):
        with contextlib.suppress(OSError), socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect((target, 1))
            found.append(probe.getsockname()[0])
    with contextlib.suppress(OSError):
        found.extend(info[4][0] for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET))
    unique = []
    for address in found:
        if address not in unique and protocol.local_address(address) and not address.startswith('127.'):
            unique.append(address)
    return unique


def default_probe():
    """What this computer trains on: the same device choice the local GPU worker makes."""
    import importlib.metadata
    from modelanvil.jobs.setup import scale_device
    from modelanvil.runners.training import scale_runtime
    from modelanvil.runners.training.hardware import total_memory_bytes
    observed = scale_runtime.observed_device(*scale_device())
    packages = {}
    for name in scale_runtime.PACKAGES:
        try:
            packages[name] = importlib.metadata.version(name).split('+')[0]
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {'observed': observed, 'packages': packages, 'memory_bytes': total_memory_bytes()}


def default_lease(devices):
    from modelanvil.device_admission import device_lease
    stack = contextlib.ExitStack()
    try:
        for device in devices:
            stack.enter_context(device_lease(device))
    except BaseException:
        stack.close()
        raise
    return stack


class Job:
    """One trainer process, its events and its folder."""

    def __init__(self, folder: Path, command: list[str], env: dict, client_id: str, lease=None):
        self.id = folder.name
        self.folder, self.client_id, self.lease = folder, client_id, lease
        self.events: list[dict] = []
        self.changed = threading.Condition()
        self.output_closed = False  # set by the reader after stdout is drained
        self.touched = time.monotonic()
        self.log = open(folder / 'trainer.log', 'w+b')
        kwargs = {'start_new_session': True} if os.name != 'nt' else {
            'creationflags': getattr(subprocess, 'CREATE_NEW_PROCESS_GROUP', 0) | getattr(subprocess, 'CREATE_NO_WINDOW', 0)}
        self.process = subprocess.Popen(command, cwd=str(folder), stdout=subprocess.PIPE, stderr=self.log, stdin=subprocess.DEVNULL,
                                        env=env, **kwargs)
        threading.Thread(target=self._read, name=f'home-job-{self.id[:8]}', daemon=True).start()

    def _relative(self, event):
        for key in ('path',):
            value = event.get(key)
            if isinstance(value, str):
                with contextlib.suppress(ValueError):
                    event[key] = Path(value).resolve().relative_to(self.folder.resolve()).as_posix()
        return event

    def _read(self):
        try:
            for raw in self.process.stdout:
                line = raw.decode('utf-8', 'replace').rstrip('\n')
                if line.startswith(EVENT_PREFIX):
                    try:
                        event = json.loads(line[len(EVENT_PREFIX):])
                    except ValueError:
                        continue
                    with self.changed:
                        self.events.append(self._relative(event))
                        self.changed.notify_all()
        finally:
            self.process.wait()
            if self.lease is not None:
                self.lease.close()
                self.lease = None
            with self.changed:
                self.output_closed = True
                self.changed.notify_all()

    @property
    def done(self):
        # poll() reaps the child as soon as it exits, while this thread may still be
        # draining buffered stdout; done means no more events can arrive.
        if self.process.poll() is None:
            return False
        if self.output_closed:
            return True
        # A grandchild that inherited stdout can keep the pipe open after the
        # trainer exits. With the process gone and nothing ready to read, no
        # more trainer events can arrive, so don't wait on the pipe forever.
        if os.name == 'nt' or self.process.stdout is None:
            return False
        try:
            return not select.select([self.process.stdout], [], [], 0)[0]
        except TypeError:  # not a real pipe (tests, odd file objects): keep waiting
            return False
        except (OSError, ValueError):  # the pipe is gone: nothing can arrive
            return True

    def wait_events(self, after: int, timeout: float):
        self.touched = time.monotonic()
        deadline = time.monotonic() + timeout
        with self.changed:
            while len(self.events) <= after and not self.done:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self.changed.wait(min(remaining, 1.0))
            events = self.events[after:]
        return events

    def tail(self, limit=2000):
        self.log.flush()
        with open(self.folder / 'trainer.log', 'rb') as stream:
            return stream.read().decode('utf-8', 'replace')[-limit:]

    def stop(self):
        if self.process.poll() is None:
            with contextlib.suppress(ProcessLookupError, OSError):
                if os.name == 'nt':
                    self.process.terminate()
                else:
                    os.killpg(self.process.pid, signal.SIGTERM)
            try:
                self.process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(ProcessLookupError, OSError):
                    self.process.kill() if os.name == 'nt' else os.killpg(self.process.pid, signal.SIGKILL)
                self.process.wait()

    def remove(self):
        self.stop()
        with contextlib.suppress(OSError):
            self.log.close()
        shutil.rmtree(self.folder, ignore_errors=True)


class Helper:
    """Pairing, the file cache and the current job. The HTTP layer is a thin shell around it."""

    def __init__(self, home: Path, *, name: str | None = None, port: int = protocol.DEFAULT_PORT,
                 probe=default_probe, lease=default_lease, trainer_dir: Path | None = None, python: str | None = None):
        self.root = Path(home) / 'home-helper'
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.files = self.root / 'files'
        self.jobs = self.root / 'jobs'
        self.files.mkdir(exist_ok=True)
        self.jobs.mkdir(exist_ok=True)
        self.name = (name or platform.node() or 'This computer')[:80]
        self.port = port
        self.probe, self.lease = probe, lease
        self.trainer_dir = trainer_dir or Path(__file__).resolve().parent.parent / 'runners' / 'training' / 'scale'
        self.python = python or sys.executable
        self.cert, self.key, self.fingerprint = ensure_certificate(self.root)
        self.helper_id = self._read_or_create('helper-id', lambda: uuid.uuid4().hex)
        self.lock = threading.RLock()
        self.job: Job | None = None
        self._observed = None
        self._observed_at = 0.0
        self.failed_codes = 0
        self.rotate_code()
        self._clean_cache()
        shutil.rmtree(self.jobs, ignore_errors=True)  # a restarted helper has no live jobs
        self.jobs.mkdir(exist_ok=True)

    # ------------------------------------------------------------------ state

    def _read_or_create(self, name, factory):
        path = self.root / name
        with contextlib.suppress(FileNotFoundError):
            value = path.read_text().strip()
            if value:
                return value
        value = factory()
        _write_private(path, value.encode())
        return value

    def _paired(self) -> list[dict]:
        try:
            return json.loads((self.root / 'paired.json').read_text())
        except (FileNotFoundError, ValueError):
            return []

    def _save_paired(self, rows):
        _write_private(self.root / 'paired.json', json.dumps(rows, indent=2).encode())

    def rotate_code(self):
        with self.lock:
            self.secret = protocol.new_secret()
            self.code_expires = time.time() + protocol.CODE_SECONDS
            self.attempts = 0
            self.write_state()

    def code(self):
        with self.lock:
            if time.time() >= self.code_expires:
                self.rotate_code()
            return protocol.pairing_code(self.fingerprint, self.secret)

    def write_state(self, running=True):
        state = {'running': running, 'pid': os.getpid(), 'name': self.name, 'helper_id': self.helper_id, 'port': self.port,
                 'addresses': lan_addresses(), 'code': protocol.pairing_code(self.fingerprint, self.secret),
                 'code_expires_at': self.code_expires, 'fingerprint': self.fingerprint,
                 'paired': [{'name': row['name'], 'paired_at': row['paired_at']} for row in self._paired()],
                 'busy': bool(self.job and not self.job.done)}
        _write_private(self.root / 'state.json', json.dumps(state).encode())
        self._state_written = time.monotonic()

    def _clean_cache(self):
        cutoff = time.time() - CACHE_DAYS * 86400
        for path in self.files.iterdir():
            with contextlib.suppress(OSError):
                if path.stat().st_atime < cutoff and path.stat().st_mtime < cutoff:
                    path.unlink()
        self._cache_checked = time.monotonic()
        self._save_users({sha: users for sha, users in self._users().items() if self._file_path(sha).is_file()})

    def _users(self) -> dict[str, list[str]]:
        """Which paired computers sent or asked for each file. Two can share one, because files are named by what is in them."""
        try:
            return json.loads((self.root / 'file-users.json').read_text())
        except (FileNotFoundError, ValueError):
            return {}

    def _save_users(self, users):
        _write_private(self.root / 'file-users.json', json.dumps(users).encode())

    def use_file(self, sha: str, client_id: str):
        with self.lock:
            users = self._users()
            if client_id not in users.get(sha, ()):
                self._save_users({**users, sha: [*users.get(sha, ()), client_id]})

    def _forget_files(self, client_id: str):
        """Remove the files only this computer used. One from before users were written down goes with the last computer."""
        paired = {row['client_id'] for row in self._paired()}
        users = {sha: [name for name in names if name in paired and name != client_id] for sha, names in self._users().items()}
        for path in self.files.iterdir():
            if not (users[path.name] if path.name in users else paired):
                with contextlib.suppress(OSError):
                    path.unlink()
        self._save_users({sha: names for sha, names in users.items() if names})

    # ------------------------------------------------------------------ pairing and auth

    def pair(self, body: dict) -> dict:
        given = str(body.get('secret', ''))
        client_name = str(body.get('client_name', 'ModelAnvil'))[:80]
        with self.lock:
            if time.time() >= self.code_expires:
                self.rotate_code()
                raise PermissionError('The pairing code expired. Use the new code shown on this computer.')
            if self.failed_codes >= protocol.MAX_FAILED_CODES:
                raise PermissionError('Pairing is paused after too many wrong codes. Ask for a new code on this computer to pair again.')
            if not protocol.secrets_match(self.secret, given.upper()):
                self.attempts += 1
                if self.attempts >= protocol.MAX_PAIR_ATTEMPTS:
                    self.failed_codes += 1
                    self.rotate_code()
                    raise PermissionError('Too many wrong codes. Use the new code shown on this computer.')
                raise PermissionError('That code is not right. Check the code shown on this computer.')
            token = 'mah_' + secrets.token_urlsafe(32)
            client_id = uuid.uuid4().hex
            rows = self._paired()
            rows.append({'client_id': client_id, 'name': client_name, 'token_sha256': protocol.token_hash(token),
                         'paired_at': datetime.datetime.now(datetime.timezone.utc).isoformat()})
            self._save_paired(rows)
            self.failed_codes = 0
            self.rotate_code()  # each code pairs one computer
        return {'token': token, 'client_id': client_id, 'helper_id': self.helper_id, 'name': self.name,
                'protocol': protocol.PROTOCOL}

    def client_for(self, header: str | None) -> dict | None:
        if not header or not header.startswith('Bearer '):
            return None
        wanted = protocol.token_hash(header[len('Bearer '):].strip())
        return next((row for row in self._paired() if protocol.secrets_match(row['token_sha256'], wanted)), None)

    def unpair(self, client_id: str):
        with self.lock:
            self._save_paired([row for row in self._paired() if row['client_id'] != client_id])
            if self.job and self.job.client_id == client_id:
                self.job.remove()
                self.job = None
            self._forget_files(client_id)
            self.write_state()

    # ------------------------------------------------------------------ status

    def hello(self, client=None) -> dict:
        value = {'service': 'modelanvil-home-helper', 'protocol': protocol.PROTOCOL, 'name': self.name, 'helper_id': self.helper_id,
                 'paired': client is not None}
        if client is not None:
            value.update(self.status())
        return value

    def status(self) -> dict:
        with self.lock:
            busy = bool(self.job and not self.job.done)
            if self._observed is None or (not busy and time.monotonic() - self._observed_at > OBSERVE_SECONDS):
                try:
                    self._observed = {**self.probe(), 'error': None}
                except Exception as exc:  # noqa: BLE001 - shown to the person on the other computer
                    self._observed = {'observed': None, 'packages': {}, 'memory_bytes': 0, 'error': str(exc)[:500]}
                self._observed_at = time.monotonic()
            return {**self._observed, 'trainer_digest': protocol.trainer_digest(self.trainer_dir), 'busy': busy,
                    'job_id': self.job.id if busy else None, 'platform': platform.platform(terse=True)}

    # ------------------------------------------------------------------ files

    def has_file(self, sha: str) -> bool:
        return self._file_path(sha).is_file()

    def _file_path(self, sha: str) -> Path:
        if len(sha) != 64 or any(ch not in '0123456789abcdef' for ch in sha):
            raise ValueError('Files are named by their SHA-256.')
        return self.files / sha

    def store_file(self, sha: str, stream, length: int):
        target = self._file_path(sha)
        if length < 0 or length > MAX_UPLOAD_BYTES:
            raise ValueError('File is too large.')
        if shutil.disk_usage(self.files).free < length + 1024**3:
            raise OSError('This computer is out of disk space for training files.')
        digest = hashlib.sha256()
        temporary = self.files / f'.{sha}.{uuid.uuid4().hex}.part'
        try:
            with open(temporary, 'wb') as handle:
                remaining = length
                while remaining:
                    block = stream.read(min(remaining, 1024 * 1024))
                    if not block:
                        raise ValueError('Upload ended early.')
                    digest.update(block)
                    handle.write(block)
                    remaining -= len(block)
            if digest.hexdigest() != sha:
                raise ValueError('Upload checksum did not match.')
            os.replace(temporary, target)
        finally:
            with contextlib.suppress(FileNotFoundError):
                temporary.unlink()

    # ------------------------------------------------------------------ jobs

    def _env(self, devices: int, observed: dict | None):
        env = {k: v for k, v in os.environ.items() if not k.startswith(('DJANGO_', 'MODELANVIL_')) and k != 'DATABASE_URL'}
        env.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_DATASETS_OFFLINE='1', TOKENIZERS_PARALLELISM='false',
                   PYTHONUNBUFFERED='1', PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
        device = (observed or {}).get('device') or {}
        if devices > 1 and device.get('backend') in ('cuda', 'rocm') and ':' in str(device.get('id')):
            start = int(device['id'].split(':')[1])
            env['CUDA_VISIBLE_DEVICES'] = ','.join(str(start + i) for i in range(devices))
        return env

    def start_job(self, client: dict, body: dict) -> dict:
        spec, files = body.get('spec'), body.get('files')
        if not isinstance(spec, dict) or spec.get('mode') not in ('train', 'export') or not isinstance(files, dict) or len(files) > 10_000:
            raise ValueError('Send a trainer spec and its files.')
        protocol.check_spec(spec)
        devices = body.get('devices', 1)
        if type(devices) is not int or not 1 <= devices <= 64:
            raise ValueError('devices must be 1 to 64.')
        status = self.status()
        observed = status.get('observed')
        if observed is None:
            raise RuntimeError(status.get('error') or 'This computer cannot train right now.')
        if devices > observed.get('count', 1):
            raise ValueError(f'This computer has {observed.get("count", 1)} training device(s).')
        with self.lock:
            if self.job and not self.job.done:
                if self.job.client_id != client['client_id']:
                    raise BlockingIOError('This computer is training for another computer. Try again when it finishes.')
                self.job.remove()  # the same computer restarted its run; the old job is stale
            elif self.job:
                self.job.remove()
            self.job = None
            folder = self.jobs / uuid.uuid4().hex
            folder.mkdir(mode=0o700)
            try:
                for relative, sha in files.items():
                    source = self._file_path(str(sha))
                    if not source.is_file():
                        raise FileNotFoundError(f'Upload {relative} first.')
                    target = folder / protocol.relative_path(relative)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    try:
                        os.link(source, target)
                    except OSError:
                        shutil.copyfile(source, target)
                    os.utime(source)
                local = dict(spec)
                for field in protocol.PATH_FIELDS:
                    if local.get(field) is not None:
                        local[field] = str(folder / protocol.relative_path(local[field]))
                (folder / 'spec.json').write_text(json.dumps(local))
                trainer = self.trainer_dir / 'trainer.py'
                command = ([self.python, '-m', 'torch.distributed.run', '--standalone', f'--nproc_per_node={devices}', str(trainer)]
                           if devices > 1 else [self.python, str(trainer)]) + [str(folder / 'spec.json')]
                wanted = (observed.get('devices') or [observed['device']['id']])[:devices]
                lease = self.lease(wanted) if self.lease else None
                try:
                    self.job = Job(folder, command, self._env(devices, observed), client['client_id'], lease)
                except BaseException:
                    if lease is not None:
                        lease.close()
                    raise
            except BaseException:
                shutil.rmtree(folder, ignore_errors=True)
                raise
            self.write_state()
            return {'job_id': self.job.id}

    def get_job(self, client: dict, job_id: str) -> Job:
        with self.lock:
            if not self.job or self.job.id != job_id or self.job.client_id != client['client_id']:
                raise LookupError('No such job.')
            return self.job

    def job_files(self, job: Job, directory: str) -> list[dict]:
        folder = job.folder / protocol.relative_path(directory)
        if not folder.is_dir():
            raise LookupError('No such folder.')
        return [{'name': path.name, 'byte_size': path.stat().st_size} for path in sorted(folder.iterdir()) if path.is_file()]

    def job_file(self, job: Job, relative: str) -> Path:
        path = job.folder / protocol.relative_path(relative)
        if not path.is_file():
            raise LookupError('No such file.')
        return path

    def remove_job(self, client: dict, job_id: str):
        with self.lock:
            job = self.get_job(client, job_id)
            job.remove()
            self.job = None
            self.write_state()

    def watchdog(self):
        with self.lock:
            marker = self.root / 'rotate'
            if marker.exists():  # the app asked for a fresh code
                with contextlib.suppress(OSError):
                    marker.unlink()
                self.failed_codes = 0  # someone at this computer asked: pairing may resume
                self.rotate_code()
            if self.job and not self.job.done and time.monotonic() - self.job.touched > IDLE_JOB_SECONDS:
                self.job.stop()  # the computer that started it is gone
            if time.monotonic() - self._cache_checked > CACHE_CHECK_SECONDS:
                self._clean_cache()
            if time.time() >= self.code_expires:
                self.rotate_code()
            elif time.monotonic() - self._state_written > 5:
                self.write_state()


class Handler(BaseHTTPRequestHandler):
    server_version = 'ModelAnvilHomeHelper/1'
    protocol_version = 'HTTP/1.1'
    helper: Helper

    def log_request(self, code='-', size='-'):
        if isinstance(code, int) and code >= 400 or str(code).startswith(('4', '5')):
            super().log_request(code, size)  # successful requests are routine; refusals are worth a log line

    def log_message(self, format, *args):  # noqa: A002 - BaseHTTPRequestHandler signature
        sys.stderr.write('home-helper %s %s\n' % (self.address_string(), format % args))

    def _send(self, status, payload=None, *, body: bytes | None = None, content_type='application/json'):
        data = body if body is not None else json.dumps(payload if payload is not None else {}).encode()
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(data)

    def _json(self):
        length = int(self.headers.get('Content-Length') or 0)
        if length > MAX_JSON_BYTES:
            raise ValueError('Request is too large.')
        raw = self.rfile.read(length) if length else b'{}'
        value = json.loads(raw or b'{}')
        if not isinstance(value, dict):
            raise ValueError('Send a JSON object.')
        return value

    def _route(self, method):
        url = urlparse(self.path)
        parts = [p for p in url.path.split('/') if p]
        query = {k: v[-1] for k, v in parse_qs(url.query).items()}
        helper = self.helper
        if parts[:1] != ['v1']:
            return self._send(HTTPStatus.NOT_FOUND, {'error': 'Not found.'})
        parts = parts[1:]
        client = helper.client_for(self.headers.get('Authorization'))
        if method == 'GET' and parts == ['hello']:
            return self._send(HTTPStatus.OK, helper.hello(client))
        if method == 'POST' and parts == ['pair']:
            return self._send(HTTPStatus.OK, helper.pair(self._json()))
        if client is None:
            return self._send(HTTPStatus.UNAUTHORIZED, {'error': 'Pair with this computer first.'})
        if method == 'POST' and parts == ['unpair']:
            helper.unpair(client['client_id'])
            return self._send(HTTPStatus.OK, {'unpaired': True})
        if len(parts) == 2 and parts[0] == 'files':
            if method == 'HEAD':
                exists = helper.has_file(parts[1])
                if exists:
                    helper.use_file(parts[1], client['client_id'])
                self.send_response(HTTPStatus.OK if exists else HTTPStatus.NOT_FOUND)
                self.send_header('Content-Length', '0')
                self.end_headers()
                return None
            if method == 'PUT':
                helper.store_file(parts[1], self.rfile, int(self.headers.get('Content-Length') or -1))
                helper.use_file(parts[1], client['client_id'])
                return self._send(HTTPStatus.CREATED, {'stored': parts[1]})
        if method == 'POST' and parts == ['jobs']:
            return self._send(HTTPStatus.CREATED, helper.start_job(client, self._json()))
        if len(parts) >= 2 and parts[0] == 'jobs':
            job = helper.get_job(client, parts[1])
            rest = parts[2:]
            if method == 'GET' and rest == ['events']:
                after = max(0, int(query.get('after', '0')))
                wait = min(25.0, max(0.0, float(query.get('wait', '0'))))
                events = job.wait_events(after, wait)
                done = job.done and after + len(events) >= len(job.events)
                return self._send(HTTPStatus.OK, {'events': events, 'next': after + len(events), 'done': done,
                                                  'returncode': job.process.returncode if done else None,
                                                  'tail': job.tail() if done else ''})
            if method == 'GET' and rest == ['files']:
                return self._send(HTTPStatus.OK, {'files': helper.job_files(job, query.get('dir', ''))})
            if method == 'GET' and rest == ['file']:
                path = helper.job_file(job, query.get('path', ''))
                size = path.stat().st_size
                self.send_response(HTTPStatus.OK)
                self.send_header('Content-Type', 'application/octet-stream')
                self.send_header('Content-Length', str(size))
                self.end_headers()
                with open(path, 'rb') as stream:
                    shutil.copyfileobj(stream, self.wfile, 1024 * 1024)
                return None
            if method == 'POST' and rest == ['stop']:
                job.stop()
                return self._send(HTTPStatus.OK, {'stopped': True})
            if method == 'DELETE' and not rest:
                helper.remove_job(client, job.id)
                return self._send(HTTPStatus.OK, {'removed': True})
        return self._send(HTTPStatus.NOT_FOUND, {'error': 'Not found.'})

    def _handle(self, method):
        try:
            self._route(method)
        except PermissionError as exc:
            self._send(HTTPStatus.FORBIDDEN, {'error': str(exc)})
        except LookupError as exc:
            self._send(HTTPStatus.NOT_FOUND, {'error': str(exc)})
        except BlockingIOError as exc:
            self._send(HTTPStatus.CONFLICT, {'error': str(exc)})
        except (ValueError, FileNotFoundError) as exc:
            self._send(HTTPStatus.BAD_REQUEST, {'error': str(exc)})
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as exc:  # noqa: BLE001 - one failed request must not stop the helper
            self._send(HTTPStatus.INTERNAL_SERVER_ERROR, {'error': str(exc)[:500] or type(exc).__name__})

    def do_GET(self):
        self._handle('GET')

    def do_POST(self):
        self._handle('POST')

    def do_PUT(self):
        self._handle('PUT')

    def do_HEAD(self):
        self._handle('HEAD')

    def do_DELETE(self):
        self._handle('DELETE')


class HelperServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, helper: Helper, host: str = '0.0.0.0'):
        handler = type('BoundHandler', (Handler,), {'helper': helper})
        super().__init__((host, helper.port), handler)
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.minimum_version = ssl.TLSVersion.TLSv1_2
        context.load_cert_chain(str(helper.cert), str(helper.key))
        self.socket = context.wrap_socket(self.socket, server_side=True, do_handshake_on_connect=False)
        if helper.port == 0:
            helper.port = self.server_address[1]
            helper.write_state()
        self.helper = helper

    def verify_request(self, request, client_address):
        return protocol.local_address(client_address[0])

    def finish_request(self, request, client_address):
        try:
            request.settimeout(120)
            request.do_handshake()
        except (ssl.SSLError, OSError):
            return
        super().finish_request(request, client_address)


def discovery_responder(helper: Helper, stop: threading.Event, port: int = protocol.DISCOVERY_PORT):
    """Answer 'who can train?' broadcasts from computers on the same network."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as udp:
        udp.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        udp.bind(('0.0.0.0', port))
        udp.settimeout(1.0)
        while not stop.is_set():
            try:
                data, address = udp.recvfrom(256)
            except TimeoutError:
                continue
            except OSError:
                return
            if data.strip() == protocol.DISCOVERY_PROBE and protocol.local_address(address[0]):
                reply = {'name': helper.name, 'helper_id': helper.helper_id, 'port': helper.port, 'protocol': protocol.PROTOCOL}
                with contextlib.suppress(OSError):
                    udp.sendto(protocol.DISCOVERY_REPLY + json.dumps(reply).encode(), address)


def serve(home: Path, *, name: str | None = None, port: int = protocol.DEFAULT_PORT, host: str = '0.0.0.0',
          discovery_port: int | None = protocol.DISCOVERY_PORT, stop: threading.Event | None = None, **kwargs):
    helper = Helper(home, name=name, port=port, **kwargs)
    server = HelperServer(helper, host)
    stop = stop or threading.Event()
    if threading.current_thread() is threading.main_thread():
        for name in ('SIGTERM', 'SIGINT'):
            if hasattr(signal, name):
                signal.signal(getattr(signal, name), lambda *_: stop.set())
    threads = [threading.Thread(target=server.serve_forever, kwargs={'poll_interval': 0.5}, daemon=True)]
    if discovery_port is not None:
        threads.append(threading.Thread(target=discovery_responder, args=(helper, stop, discovery_port), daemon=True))
    for thread in threads:
        thread.start()
    print(f'Helper mode on: {helper.name} at port {helper.port}. Pairing code: {helper.code()}', flush=True)
    try:
        while not stop.wait(0.5):
            helper.watchdog()
    finally:
        server.shutdown()
        server.server_close()
        if helper.job:
            helper.job.remove()
        helper.write_state(running=False)
    return helper


def read_state(home: Path) -> dict | None:
    try:
        return json.loads((Path(home) / 'home-helper' / 'state.json').read_text())
    except (FileNotFoundError, ValueError):
        return None


@contextlib.contextmanager
def running(home: Path | None = None, **kwargs):
    """A helper on a free loopback port, for tests and the end-to-end check."""
    home = Path(home or tempfile.mkdtemp(prefix='modelanvil-helper-'))
    stop = threading.Event()
    ready = {}

    def thread():
        ready['helper'] = serve(home, stop=stop, **{'port': 0, 'host': '127.0.0.1', 'discovery_port': None, **kwargs})

    worker = threading.Thread(target=thread, daemon=True)
    worker.start()
    for _ in range(200):
        state = read_state(home)
        if state and state.get('running') and state.get('port'):
            break
        time.sleep(0.05)
    else:
        raise RuntimeError('Helper did not start.')
    try:
        yield home, state
    finally:
        stop.set()
        worker.join(30)
