"""Outbound HTTP for remote MCP servers and their sign-in servers.

Every request goes to an address checked just before connecting (so DNS
rebinding cannot swap in a private host): HTTPS only, public addresses only,
no redirects, short timeouts and a size cap. Installations can narrow the
destinations further with ``MODELANVIL_MCP_CONNECT_ORIGINS``. Loopback over
plain HTTP is allowed only in DEBUG, for local development servers.
"""
from __future__ import annotations

import http.client
import ipaddress
import json
import socket
import ssl
from dataclasses import dataclass
from urllib.parse import urlencode, urlsplit

from django.conf import settings

from modelanvil.core.privacy import PrivacyRefused, origin

MAX_BYTES = 256 * 1024
TIMEOUT = 8
LOOPBACK = ("127.0.0.1", "::1", "localhost")


class RemoteError(ValueError):
    pass


@dataclass
class Target:
    url: str
    scheme: str
    host: str
    port: int
    address: str
    path: str

    @property
    def origin(self) -> str:
        return origin(self.url)


@dataclass
class Response:
    status: int
    headers: dict
    body: bytes

    def json(self):
        try:
            return json.loads(self.body or b"null")
        except ValueError as exc:
            raise RemoteError("The server did not return JSON.") from exc


def _loopback_dev(scheme: str, host: str) -> bool:
    return bool(settings.DEBUG) and host in LOOPBACK and scheme in ("http", "https")


def check(url: str) -> Target:
    """Validate ``url`` and resolve it to the address we will connect to."""
    if getattr(settings, "MODELANVIL_OFFLINE", False):
        raise RemoteError("This installation is offline, so it can't reach remote MCP servers.")
    try:
        destination = origin(url)
    except PrivacyRefused:
        raise RemoteError("Use an https address without a user name or password.") from None
    parts = urlsplit(url)
    host = parts.hostname.lower()
    allowed = getattr(settings, "MODELANVIL_MCP_CONNECT_ORIGINS", [])
    if allowed and destination not in allowed:
        raise RemoteError(f"{destination} isn't on this installation's list of allowed MCP servers.")
    port = parts.port or (443 if parts.scheme == "https" else 80)
    if _loopback_dev(parts.scheme, host):
        address = "::1" if host == "::1" else "127.0.0.1"
    else:
        if parts.scheme != "https":
            raise RemoteError("Remote MCP servers must use https.")
        address = _public_address(host, port)
    path = (parts.path or "/") + (f"?{parts.query}" if parts.query else "")
    return Target(url=url, scheme=parts.scheme, host=host, port=port, address=address, path=path)


def _public_address(host: str, port: int) -> str:
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise RemoteError(f"{host} could not be resolved.") from exc
    private_ok = getattr(settings, "MODELANVIL_MCP_ALLOW_PRIVATE", False)
    for info in infos:
        address = info[4][0]
        if ipaddress.ip_address(address.split("%")[0]).is_global or private_ok:
            return address
    raise RemoteError(f"{host} resolves to a private address. Ask the installation owner to allow private MCP servers.")


class _Pinned(http.client.HTTPSConnection):
    def __init__(self, target: Target):
        super().__init__(target.host, target.port, timeout=TIMEOUT, context=ssl.create_default_context())
        self._address = target.address

    def connect(self):
        sock = socket.create_connection((self._address, self.port), self.timeout)
        self.sock = self._context.wrap_socket(sock, server_hostname=self.host)


class _PinnedPlain(http.client.HTTPConnection):
    def __init__(self, target: Target):
        super().__init__(target.host, target.port, timeout=TIMEOUT)
        self._address = target.address

    def connect(self):
        self.sock = socket.create_connection((self._address, self.port), self.timeout)


def request(method: str, url: str, *, headers: dict | None = None, data: bytes | None = None,
            form: dict | None = None, max_bytes: int = MAX_BYTES) -> Response:
    target = check(url)
    headers = {"User-Agent": "ModelAnvil", "Accept": "application/json", **(headers or {})}
    if form is not None:
        data = urlencode({k: v for k, v in form.items() if v not in (None, "")}).encode()
        headers["Content-Type"] = "application/x-www-form-urlencoded"
    connection = (_Pinned if target.scheme == "https" else _PinnedPlain)(target)
    try:
        connection.request(method, target.path, body=data, headers=headers)
        response = connection.getresponse()
        body = response.read(max_bytes + 1)
        result = Response(response.status, {k.lower(): v for k, v in response.getheaders()}, body)
    except (OSError, http.client.HTTPException) as exc:
        raise RemoteError(f"{target.host} could not be reached.") from exc
    finally:
        connection.close()
    if len(result.body) > max_bytes:
        raise RemoteError("The server's response is too large.")
    return result
