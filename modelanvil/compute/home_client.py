"""Talk to a helper computer at home: discover, pair, upload, run and download (experimental).

Every connection checks the helper's certificate fingerprint before any request is sent:
during pairing against the part of the fingerprint in the pairing code, afterwards against
the full fingerprint pinned at pairing. Nothing here imports Django.
"""
from __future__ import annotations

import contextlib
import hashlib
import http.client
import json
import socket
import ssl
import time
from pathlib import Path
from urllib.parse import quote, urlencode

from modelanvil.compute import home_protocol as protocol


class HelperError(RuntimeError):
    def __init__(self, message, status=None):
        super().__init__(message)
        self.status = status


class HelperUnreachable(HelperError):
    pass


def _context():
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.check_hostname = False
    context.verify_mode = ssl.CERT_NONE  # trust comes from the pinned fingerprint, checked below
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    return context


def check_address(address: str) -> str:
    address = str(address or '').strip()
    if not address:
        raise ValueError('Enter the other computer\'s address.')
    try:
        resolved = socket.getaddrinfo(address, None, proto=socket.IPPROTO_TCP)[0][4][0]
    except OSError:
        raise ValueError(f'Cannot find {address} on this network.') from None
    if not protocol.local_address(resolved):
        raise ValueError('Home training only connects to computers on your local network.')
    return address


class Connection:
    """One HTTPS connection whose certificate is checked before use."""

    def __init__(self, address, port, *, fingerprint=None, fingerprint_prefix=None, timeout=30.0):
        self.address, self.port, self.timeout = address, int(port), timeout
        self.fingerprint, self.fingerprint_prefix = fingerprint, fingerprint_prefix
        self.seen_fingerprint = None

    def open(self):
        connection = http.client.HTTPSConnection(self.address, self.port, timeout=self.timeout, context=_context())
        try:
            connection.connect()
        except (OSError, ssl.SSLError) as exc:
            connection.close()
            raise HelperUnreachable(f'Cannot reach {self.address}:{self.port}. Is helper mode on there? ({exc})') from None
        der = connection.sock.getpeercert(binary_form=True)
        seen = protocol.fingerprint(der)
        self.seen_fingerprint = seen
        if self.fingerprint and seen != self.fingerprint:
            connection.close()
            raise HelperError('The other computer\'s identity changed since pairing. Pair it again if you reinstalled ModelAnvil there.')
        if self.fingerprint_prefix and protocol.fingerprint_part(seen) != self.fingerprint_prefix:
            connection.close()
            raise HelperError('This code belongs to a different computer, or someone on the network is in the way.')
        return connection


class HelperClient:
    def __init__(self, address, port, fingerprint, token, *, timeout=60.0):
        self.address, self.port, self.fingerprint, self.token, self.timeout = address, int(port), fingerprint, token, timeout

    def _connection(self, timeout=None):
        return Connection(self.address, self.port, fingerprint=self.fingerprint, timeout=timeout or self.timeout).open()

    def request(self, method, path, body=None, *, timeout=None, raw=False):
        connection = self._connection(timeout)
        try:
            headers = {'Authorization': f'Bearer {self.token}'}
            data = None
            if body is not None:
                data = json.dumps(body).encode()
                headers['Content-Type'] = 'application/json'
            try:
                connection.request(method, path, body=data, headers=headers)
                response = connection.getresponse()
                payload = response.read()
            except (OSError, ssl.SSLError, http.client.HTTPException) as exc:
                raise HelperUnreachable(f'Lost the connection to {self.address}: {exc}') from None
            if raw:
                return response.status, payload
            value = json.loads(payload or b'{}') if payload else {}
            if response.status >= 400:
                raise HelperError(value.get('error') or f'The other computer answered {response.status}.', response.status)
            return value
        finally:
            connection.close()

    # -------------------------------------------------------------- status

    def hello(self):
        return self.request('GET', '/v1/hello', timeout=10)

    def unpair(self):
        return self.request('POST', '/v1/unpair', {}, timeout=10)

    # -------------------------------------------------------------- files

    def has_file(self, sha):
        status, _ = self.request('HEAD', f'/v1/files/{sha}', raw=True, timeout=15)
        return status == 200

    def upload(self, path: Path, sha: str | None = None, progress=None):
        """Send one file unless the helper already has it. Returns the number of bytes sent."""
        path = Path(path)
        if sha is None:
            digest = hashlib.sha256()
            with path.open('rb') as stream:
                while block := stream.read(1024 * 1024):
                    digest.update(block)
            sha = digest.hexdigest()
        if self.has_file(sha):
            return sha, 0
        size = path.stat().st_size
        connection = self._connection(timeout=max(self.timeout, 300))
        try:
            connection.putrequest('PUT', f'/v1/files/{sha}')
            connection.putheader('Authorization', f'Bearer {self.token}')
            connection.putheader('Content-Length', str(size))
            connection.putheader('Content-Type', 'application/octet-stream')
            connection.endheaders()
            with path.open('rb') as stream:
                while block := stream.read(1024 * 1024):
                    connection.send(block)
                    if progress:
                        progress(len(block))
            response = connection.getresponse()
            payload = response.read()
        except (OSError, ssl.SSLError, http.client.HTTPException) as exc:
            raise HelperUnreachable(f'Lost the connection to {self.address} while sending {path.name}: {exc}') from None
        finally:
            connection.close()
        if response.status >= 400:
            raise HelperError((json.loads(payload or b'{}') or {}).get('error') or f'Upload refused ({response.status}).', response.status)
        return sha, size

    def upload_tree(self, root: Path, names, progress=None):
        """Upload files under root (relative names). Returns ({relative: sha256}, bytes sent)."""
        mapping, sent = {}, 0
        for name in names:
            sha, count = self.upload(Path(root) / name, progress=progress)
            mapping[Path(name).as_posix()] = sha
            sent += count
        return mapping, sent

    # -------------------------------------------------------------- jobs

    def start(self, spec, files, devices=1):
        return self.request('POST', '/v1/jobs', {'spec': spec, 'files': files, 'devices': devices})['job_id']

    def events(self, job_id, after=0, wait=10.0):
        return self.request('GET', f'/v1/jobs/{job_id}/events?' + urlencode({'after': after, 'wait': wait}), timeout=wait + 30)

    def stop(self, job_id):
        return self.request('POST', f'/v1/jobs/{job_id}/stop', {})

    def remove(self, job_id):
        with contextlib.suppress(HelperError):
            self.request('DELETE', f'/v1/jobs/{job_id}', timeout=60)

    def list_files(self, job_id, directory):
        return self.request('GET', f'/v1/jobs/{job_id}/files?' + urlencode({'dir': directory}))['files']

    def download(self, job_id, relative, target: Path):
        connection = self._connection(timeout=max(self.timeout, 300))
        try:
            connection.request('GET', f'/v1/jobs/{job_id}/file?path={quote(relative)}', headers={'Authorization': f'Bearer {self.token}'})
            response = connection.getresponse()
            if response.status >= 400:
                payload = response.read()
                raise HelperError((json.loads(payload or b'{}') or {}).get('error') or 'Download refused.', response.status)
            expected = int(response.getheader('Content-Length') or -1)
            target.parent.mkdir(parents=True, exist_ok=True)
            received = 0
            with target.open('wb') as stream:
                while block := response.read(1024 * 1024):
                    stream.write(block)
                    received += len(block)
            if expected >= 0 and received != expected:
                raise HelperUnreachable(f'Download of {relative} ended early.')
            return received
        except (OSError, ssl.SSLError, http.client.HTTPException) as exc:
            raise HelperUnreachable(f'Lost the connection to {self.address} while downloading: {exc}') from None
        finally:
            connection.close()

    def download_dir(self, job_id, directory, target: Path):
        total, root = 0, Path(target).resolve()
        for row in self.list_files(job_id, directory):
            name = row.get('name') if isinstance(row, dict) else None
            # The helper names the files; never let a name step outside the job folder on this computer.
            try:
                clean = protocol.relative_path(name)
            except ValueError:
                raise HelperError(f'The helper sent an unsafe file name: {str(name)[:80]!r}.') from None
            local = (root / clean).resolve()
            if not local.is_relative_to(root):
                raise HelperError(f'The helper sent an unsafe file name: {str(name)[:80]!r}.')
            total += self.download(job_id, f'{directory}/{clean}', local)
        return total


def pair(address, port, code, client_name, *, timeout=15.0):
    """Pair with a helper. Returns what to store: name, ids, fingerprint and token."""
    address = check_address(address)
    prefix, secret = protocol.split_code(code)
    link = Connection(address, port, fingerprint_prefix=prefix, timeout=timeout)
    connection = link.open()
    try:
        connection.request('POST', '/v1/pair', body=json.dumps({'secret': secret, 'client_name': client_name}).encode(),
                           headers={'Content-Type': 'application/json'})
        response = connection.getresponse()
        value = json.loads(response.read() or b'{}')
    except (OSError, ssl.SSLError, http.client.HTTPException) as exc:
        raise HelperUnreachable(f'Lost the connection to {address}: {exc}') from None
    finally:
        connection.close()
    if response.status >= 400:
        raise HelperError(value.get('error') or f'Pairing refused ({response.status}).', response.status)
    if value.get('protocol') != protocol.PROTOCOL:
        raise HelperError('The other computer runs a different ModelAnvil version. Update both to the same version.')
    return {'name': value['name'], 'helper_id': value['helper_id'], 'client_id': value['client_id'], 'token': value['token'],
            'fingerprint': link.seen_fingerprint, 'address': address, 'port': int(port)}


def discover(timeout=1.5, port=protocol.DISCOVERY_PORT, targets=None):
    """Broadcast on the local network and collect helpers that answer."""
    found = {}
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as udp:
        udp.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        udp.settimeout(0.2)
        for target in targets or ('255.255.255.255', '<broadcast>'):
            with contextlib.suppress(OSError):
                udp.sendto(protocol.DISCOVERY_PROBE, (target, port))
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                data, address = udp.recvfrom(1024)
            except (TimeoutError, socket.timeout):
                continue
            except OSError:
                break
            if not data.startswith(protocol.DISCOVERY_REPLY) or not protocol.local_address(address[0]):
                continue
            try:
                info = json.loads(data[len(protocol.DISCOVERY_REPLY):])
            except ValueError:
                continue
            if isinstance(info, dict) and isinstance(info.get('helper_id'), str) and type(info.get('port')) is int:
                found[info['helper_id']] = {'name': str(info.get('name', ''))[:80], 'helper_id': info['helper_id'],
                                            'address': address[0], 'port': info['port']}
    return list(found.values())
