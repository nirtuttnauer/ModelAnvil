"""Fetch OAuth client metadata documents (client IDs that are HTTPS URLs).

The fetch is deliberately narrow: HTTPS only, public addresses only (the
address checked is the address connected to, so DNS rebinding cannot swap in
a private host), no redirects, a short timeout and a small size cap.
"""
from __future__ import annotations

import http.client
import ipaddress
import json
import socket
import ssl
from urllib.parse import urlsplit

from django.conf import settings

MAX_BYTES = 32 * 1024
TIMEOUT = 5


class MetadataError(ValueError):
    pass


def _split(url: str):
    """Parse a URL, or None when urlsplit can't read it (the port is checked lazily and raises)."""
    try:
        parts = urlsplit(url)
        _ = parts.port
    except ValueError:
        return None
    return parts


def is_metadata_url(value: str) -> bool:
    parts = _split(value or "")
    return bool(parts) and parts.scheme == "https" and bool(parts.hostname) and parts.path not in ("", "/")


def _public_address(host: str, port: int) -> str:
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise MetadataError("The client metadata host could not be resolved.") from exc
    for info in infos:
        address = info[4][0]
        ip = ipaddress.ip_address(address.split("%")[0])
        if ip.is_global or getattr(settings, "MODELANVIL_AGENT_METADATA_ALLOW_PRIVATE", False):
            return address
    raise MetadataError("Client metadata must be served from a public address.")


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    def __init__(self, host: str, address: str, port: int):
        super().__init__(host, port, timeout=TIMEOUT, context=ssl.create_default_context())
        self._address = address

    def connect(self):  # connect to the checked address, verify the certificate for the host name
        sock = socket.create_connection((self._address, self.port), self.timeout)
        self.sock = self._context.wrap_socket(sock, server_hostname=self.host)


def fetch(url: str) -> dict:
    """Return the validated metadata document published at ``url``."""
    if getattr(settings, "MODELANVIL_OFFLINE", False):
        raise MetadataError("This installation is offline, so it cannot read client metadata documents.")
    parts = _split(url)
    if parts is None or not is_metadata_url(url) or parts.username or parts.password or parts.fragment:
        raise MetadataError("A client ID URL must be an https URL with a path.")
    port = parts.port or 443
    address = _public_address(parts.hostname, port)
    connection = _PinnedHTTPSConnection(parts.hostname, address, port)
    target = parts.path + (f"?{parts.query}" if parts.query else "")
    try:
        connection.request("GET", target, headers={"Accept": "application/json", "User-Agent": "ModelAnvil"})
        response = connection.getresponse()
        if response.status != 200:
            raise MetadataError(f"The client metadata document returned HTTP {response.status}.")
        body = response.read(MAX_BYTES + 1)
    except (OSError, http.client.HTTPException) as exc:
        raise MetadataError("The client metadata document could not be fetched.") from exc
    finally:
        connection.close()
    if len(body) > MAX_BYTES:
        raise MetadataError("The client metadata document is too large.")
    try:
        document = json.loads(body)
    except ValueError as exc:
        raise MetadataError("The client metadata document is not valid JSON.") from exc
    return validate(document, url)


def validate(document, url: str) -> dict:
    if not isinstance(document, dict):
        raise MetadataError("The client metadata document must be a JSON object.")
    if document.get("client_id") != url:
        raise MetadataError("The client metadata document's client_id does not match its URL.")
    name = document.get("client_name")
    if not isinstance(name, str) or not name.strip():
        raise MetadataError("The client metadata document needs a client_name.")
    uris = document.get("redirect_uris")
    if not isinstance(uris, list) or not uris or not all(isinstance(uri, str) for uri in uris):
        raise MetadataError("The client metadata document needs redirect_uris.")
    method = document.get("token_endpoint_auth_method", "none")
    if method != "none":
        raise MetadataError("Only public clients (token_endpoint_auth_method none) are supported.")
    return document
