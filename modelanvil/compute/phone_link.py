"""The phone link (experimental): an HTTPS server on the home network that phones open in a browser.

It serves the phone page (compute/phone/), pairs phones with one-time codes, hands them
evaluation cases from the executors running in this same process, and streams the model
weights those cases need. It only answers devices on the local network (loopback, private
and link-local addresses), like helper mode.

Run it with ``manage.py run_phone_link`` (or the desktop app's ``phone-link`` service).
"""
from __future__ import annotations

import contextlib
import json
import logging
import mimetypes
import os
import re
import signal
import ssl
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from django.db import close_old_connections

from modelanvil.compute import home_protocol, phone_eval, phone_service

log = logging.getLogger(__name__)
PAGE_DIR = Path(__file__).with_name('phone')
PAGE_FILES = {'/': 'index.html', '/index.html': 'index.html', '/phone.js': 'phone.js', '/phone.css': 'phone.css',
              '/llama.js': 'llama.js', '/worker.js': 'worker.js', '/policy.js': 'policy.js', '/manifest.webmanifest': 'manifest.webmanifest',
              '/icon.svg': 'icon.svg'}
MAX_BODY = 1024 * 1024
WORK_WAIT_SECONDS = 25
PAIR_FAILURES_PER_MINUTE = 10
SHA = re.compile(r'^[0-9a-f]{64}$')
# The page talks only to this server; nothing else may run in it.
SECURITY_HEADERS = {
    'Content-Security-Policy': "default-src 'self'; script-src 'self'; worker-src 'self'; style-src 'self'; img-src 'self' data:; "
                               "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'",
    'X-Content-Type-Options': 'nosniff', 'Referrer-Policy': 'no-referrer', 'Cache-Control': 'no-store',
    'Cross-Origin-Opener-Policy': 'same-origin',
}


class Link:
    def __init__(self, home: Path, *, port: int = phone_service.DEFAULT_PORT, bridge=None):
        from modelanvil.compute.home_helper import ensure_certificate
        self.home = Path(home) / 'phone-link'
        self.home.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.cert, self.key, self.fingerprint = ensure_certificate(self.home)
        self.port = port
        self.bridge = bridge or phone_eval.BRIDGE
        self.failures: list[float] = []
        self.lock = threading.Lock()

    def write_state(self, running=True):
        from modelanvil.compute.home_helper import lan_addresses
        state = {'running': running, 'pid': os.getpid(), 'port': self.port, 'addresses': lan_addresses(),
                 'fingerprint': self.fingerprint, 'updated_at': time.time()}
        target = self.home / 'state.json'
        temp = target.with_suffix('.tmp')
        temp.write_text(json.dumps(state))
        os.replace(temp, target)

    def pair_allowed(self) -> bool:
        with self.lock:
            now = time.monotonic()
            self.failures = [t for t in self.failures if now - t < 60]
            return len(self.failures) < PAIR_FAILURES_PER_MINUTE

    def pair_failed(self):
        with self.lock:
            self.failures.append(time.monotonic())


class Handler(BaseHTTPRequestHandler):
    server_version = 'ModelAnvilPhoneLink'
    sys_version = ''
    protocol_version = 'HTTP/1.1'

    def log_request(self, code='-', size='-'):
        if isinstance(code, int) and code >= 400:
            super().log_request(code, size)

    def log_message(self, format, *args):  # noqa: A002 - BaseHTTPRequestHandler signature
        log.info('phone-link %s %s', self.client_address[0], format % args)

    @property
    def link(self) -> Link:
        return self.server.link

    def _headers(self, status, content_type, length):
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(length))
        for key, value in SECURITY_HEADERS.items():
            self.send_header(key, value)

    def _send(self, status, payload=None):
        body = b'' if payload is None else json.dumps(payload).encode()
        self._headers(status, 'application/json', len(body))
        self.end_headers()
        if body and self.command != 'HEAD':
            self.wfile.write(body)

    def _read_body(self):
        """Read the whole request body up front: answering with unread bytes left makes TLS reset the connection."""
        length = int(self.headers.get('Content-Length') or 0)
        if length > MAX_BODY:
            self.close_connection = True
            raise ValueError('Request too large.')
        self._body = self.rfile.read(length) if length > 0 else b''

    def _json(self):
        value = json.loads(self._body or b'{}')
        if not isinstance(value, dict):
            raise ValueError('Send a JSON object.')
        return value

    def _phone(self):
        phone = phone_service.phone_for_token(self.headers.get('Authorization'))
        if phone is None:
            raise PermissionError('This phone is not paired. Pair it again with a new code.')
        self.link.bridge.touch(str(phone.phone_id))
        return phone

    def _page(self, name):
        path = PAGE_DIR / name
        body = path.read_bytes()
        kind = {'.js': 'text/javascript', '.webmanifest': 'application/manifest+json', '.svg': 'image/svg+xml'}.get(
            path.suffix, mimetypes.guess_type(path.name)[0] or 'application/octet-stream')
        if kind.startswith('text/'):
            kind += '; charset=utf-8'
        self._headers(200, kind, len(body))
        self.end_headers()
        if self.command != 'HEAD':
            self.wfile.write(body)

    def _file(self, phone, sha):
        entry = self.link.bridge.allowed_file(str(phone.phone_id), sha) if SHA.match(sha) else None
        if entry is None:
            raise LookupError('That file is not part of a case for this phone.')
        from modelanvil.runners.inference import copy_verified, verified_artifact
        verified_artifact(entry['ref'], entry['tenant'], entry['project'])  # a clean error before any header is sent
        self._headers(200, 'application/octet-stream', entry['size'])
        self.send_header('X-Content-SHA256', sha)
        self.end_headers()
        if self.command != 'HEAD':
            try:
                copy_verified(entry['ref'], entry['tenant'], entry['project'], self.wfile)
            except ValueError:
                # The headers are gone: end the connection so the phone sees a short download, never a second reply.
                self.close_connection = True
                self._streaming_failed = True
                raise

    def _route(self, method):
        url = urlparse(self.path)
        path = url.path
        if method in ('GET', 'HEAD') and path in PAGE_FILES:
            return self._page(PAGE_FILES[path])
        if method == 'GET' and path == '/v1/hello':
            return self._send(200, {'service': 'modelanvil-phone-link', 'runtime': phone_eval.RUNTIME_ID,
                                    'build': phone_eval.BUILD_DIGEST[:16], 'min_battery_percent': phone_service.MIN_BATTERY_PERCENT})
        if method == 'POST' and path == '/v1/pair':
            if not self.link.pair_allowed():
                return self._send(429, {'error': 'Too many wrong codes. Wait a minute and try again.'})
            body = self._json()
            try:
                phone, token = phone_service.redeem(body.get('code', ''), body.get('name', ''), self.headers.get('User-Agent', ''))
            except PermissionError:
                self.link.pair_failed()
                raise
            return self._send(200, {'token': token, 'phone_id': str(phone.phone_id), 'name': phone.name})
        phone = self._phone()
        phone_id = str(phone.phone_id)
        if method == 'POST' and path == '/v1/heartbeat':
            phone_service.heartbeat(phone, self._json().get('state'))
            return self._send(200, {'name': phone.name, 'min_battery_percent': phone_service.MIN_BATTERY_PERCENT})
        if method == 'POST' and path == '/v1/work/next':
            wait = min(WORK_WAIT_SECONDS, max(0.0, float(parse_qs(url.query).get('wait', [WORK_WAIT_SECONDS])[0])))
            close_old_connections()
            unit = self.link.bridge.next(phone_id, wait)
            if unit is None:
                return self._send(204)
            return self._send(200, {'unit_id': unit.id, **unit.payload})
        match = re.fullmatch(r'/v1/work/([0-9a-f]{32})/(result|release|error)', path)
        if method == 'POST' and match:
            body = self._json()
            if match.group(2) == 'release':
                self.link.bridge.release(phone_id, match.group(1))
            elif match.group(2) == 'error':
                self.link.bridge.fail(phone_id, match.group(1), str(body.get('message') or '')[:300])
            else:
                self.link.bridge.complete(phone_id, match.group(1), {
                    'tokens': body.get('tokens'), 'finish': body.get('finish'), 'seconds': body.get('seconds')})
            return self._send(200, {'ok': True})
        match = re.fullmatch(r'/v1/files/([0-9a-f]{64})', path)
        if method in ('GET', 'HEAD') and match:
            return self._file(phone, match.group(1))
        if method == 'POST' and path == '/v1/unpair':
            phone_service.remove(phone)
            return self._send(200, {'ok': True})
        raise LookupError('Not found.')

    def _handle(self, method):
        self._body = b''
        self._streaming_failed = False
        try:
            self._read_body()
            self._route(method)
        except ValueError as exc:
            if self._streaming_failed:
                log.warning('phone-link stopped a download: %s', exc)
            else:
                self._send(400, {'error': str(exc)[:300]})
        except PermissionError as exc:
            self._send(403, {'error': str(exc)})
        except LookupError as exc:
            self._send(404, {'error': str(exc).strip("'")})
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            self._send(400, {'error': str(exc)[:300]})
        except (BrokenPipeError, ConnectionResetError, ssl.SSLError):
            pass
        except Exception:  # noqa: BLE001 - one bad request must not stop the link
            log.exception('phone-link request failed')
            with contextlib.suppress(Exception):
                self._send(500, {'error': 'Something went wrong on the computer. See logs/phone-link.log.'})
        finally:
            close_old_connections()

    def do_GET(self):
        self._handle('GET')

    def do_HEAD(self):
        self._handle('HEAD')

    def do_POST(self):
        self._handle('POST')


class LinkServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, link: Link, host: str = '0.0.0.0'):
        self.link = link
        super().__init__((host, link.port), Handler)
        link.port = self.server_address[1]
        self.context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        self.context.minimum_version = ssl.TLSVersion.TLSv1_2
        self.context.load_cert_chain(str(link.cert), str(link.key))

    def verify_request(self, request, client_address):
        return home_protocol.local_address(client_address[0])

    def finish_request(self, request, client_address):
        request.settimeout(60)
        try:
            secure = self.context.wrap_socket(request, server_side=True)
        except (ssl.SSLError, OSError):
            return  # a phone that has not accepted the certificate yet, or a port scan
        try:
            self.RequestHandlerClass(secure, client_address, self)
        finally:
            with contextlib.suppress(OSError):
                secure.close()


# ----------------------------------------------------------------------------- workers

def worker_loop(phone_id: str, stop: threading.Event):
    """One phone's worker: claim evaluation jobs from its pool while it is connected."""
    from modelanvil.compute.models import PhoneHelper
    from modelanvil.jobs.executor import execute_one
    from modelanvil.jobs.models import Worker
    from modelanvil.jobs.setup import connection_state
    from modelanvil.runners.training.managed_executor import managed_executor
    while not stop.is_set():
        close_old_connections()
        phone = PhoneHelper.all_objects.filter(phone_id=phone_id).first()
        if phone is None:
            return
        worker = Worker.all_objects.get(pk=phone.worker_id)
        claimed = False
        if connection_state(worker) == 'connected' and worker.capabilities.get('evaluation_runtime'):
            try:
                claimed = execute_one(worker, managed_executor).get('claimed', False)
            except Exception:  # noqa: BLE001 - the job records its own failure; keep serving
                log.exception('Phone worker %s failed', phone.name)
        if not claimed:
            stop.wait(3)


def supervise(stop: threading.Event, threads: dict):
    """Start a worker thread for every paired phone; mark silent phones offline."""
    from modelanvil.compute.models import PhoneHelper
    while not stop.is_set():
        close_old_connections()
        with contextlib.suppress(Exception):
            phone_service.mark_stale()
            for phone_id in PhoneHelper.all_objects.values_list('phone_id', flat=True):
                key = str(phone_id)
                if key not in threads or not threads[key].is_alive():
                    threads[key] = threading.Thread(target=worker_loop, args=(key, stop), name=f'phone-{key[:8]}', daemon=True)
                    threads[key].start()
        stop.wait(5)


def serve(home: Path, *, port: int = phone_service.DEFAULT_PORT, host: str = '0.0.0.0', workers: bool = True):
    link = Link(home, port=port)
    server = LinkServer(link, host)
    stop = threading.Event()

    def shutdown(*_):
        stop.set()
        threading.Thread(target=server.shutdown, daemon=True).start()

    if threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGTERM, shutdown)
        signal.signal(signal.SIGINT, shutdown)
    threads: dict = {}
    if workers:
        threading.Thread(target=supervise, args=(stop, threads), name='phone-supervisor', daemon=True).start()

    def keep_state():
        while not stop.wait(5):
            with contextlib.suppress(OSError):
                link.write_state()

    link.write_state()
    threading.Thread(target=keep_state, daemon=True).start()
    log.info('Phone link on port %s', link.port)
    try:
        server.serve_forever(poll_interval=0.5)
    finally:
        stop.set()
        server.server_close()
        with contextlib.suppress(OSError):
            link.write_state(running=False)


@contextlib.contextmanager
def running(home: Path, *, port=0, workers=False):
    """For tests: a link on a free loopback port, in this process."""
    link = Link(home, port=port)
    server = LinkServer(link, '127.0.0.1')
    thread = threading.Thread(target=server.serve_forever, kwargs={'poll_interval': 0.1}, daemon=True)
    thread.start()
    stop = threading.Event()
    if workers:
        threading.Thread(target=supervise, args=(stop, {}), daemon=True).start()
    try:
        yield link
    finally:
        stop.set()
        server.shutdown()
        server.server_close()

