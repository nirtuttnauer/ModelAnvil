"""Bounded JSON over HTTPS for operator-configured cluster APIs.

One fixed origin per connector, certificate verification always on (with an
optional operator CA bundle), no redirects, no ambient proxy and bounded bodies.
Provider responses never reach logs or API callers; failures become short codes.
"""
import json
import os
import re
import ssl
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, HTTPSHandler, ProxyHandler, Request, build_opener

from django.conf import settings

from modelanvil.compute.plugins import ProviderError

MAX_BODY = 4 * 1024 * 1024
SECRET_PATTERN = re.compile(r"mkw_[A-Za-z0-9_-]{8,}|mkv_[A-Za-z0-9_-]{8,}")


def require_enabled():
    if not getattr(settings, "MODELANVIL_EXPERIMENTAL_CLUSTER_CONNECTORS", False):
        raise ValueError("Kubernetes and Slurm connectors are experimental. Set MODELANVIL_EXPERIMENTAL_CLUSTER_CONNECTORS=1 to use them.")


def require_origin(url):
    parts = urlsplit(url or "")
    if (parts.scheme != "https" or not parts.hostname or parts.username or parts.password or parts.query
            or parts.fragment or "\\" in url or any(ord(c) <= 32 for c in url)):
        raise ValueError("Cluster API address must be a plain https:// URL.")
    return url.rstrip("/")


def redact(text):
    """Remove worker and API credentials from text before it leaves the server."""
    return SECRET_PATTERN.sub("[redacted]", text)


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class ClusterHTTP:
    def __init__(self, origin, headers, ca_file=""):
        self.origin = require_origin(origin)
        if ca_file and not os.path.isfile(ca_file):
            raise ValueError("Cluster CA bundle file was not found.")
        context = ssl.create_default_context(cafile=ca_file or None)
        self._headers = dict(headers)
        self._opener = build_opener(ProxyHandler({}), NoRedirect(), HTTPSHandler(context=context))

    def request(self, method, path, payload=None, *, raw=False, content_type="application/json", missing_ok=True):
        if not path.startswith("/") or ".." in path or "//" in path:
            raise ProviderError("provider_invalid_identity", uncertain=False)
        body = None if payload is None else json.dumps(payload).encode()
        request = Request(self.origin + path, data=body, method=method,
                          headers={**self._headers, "Accept": "application/json", "Content-Type": content_type})
        try:
            with self._opener.open(request, timeout=30) as response:
                status = response.status
                data = response.read(MAX_BODY + 1)
        except HTTPError as exc:
            status = exc.code
            exc.close()
            if status == 404 and missing_ok and method in ("GET", "DELETE"):
                return None
            codes = {400: "provider_request_rejected", 401: "provider_auth_failed", 403: "provider_forbidden",
                     409: "provider_conflict", 422: "provider_request_rejected", 429: "provider_rate_limited"}
            raise ProviderError(codes.get(status, "provider_unavailable"), uncertain=status >= 500 or 300 <= status < 400) from None
        except (URLError, OSError, ValueError):
            raise ProviderError("provider_transport_uncertain") from None
        if len(data) > MAX_BODY or status not in (200, 201, 202, 204):
            raise ProviderError("provider_invalid_response")
        if raw:
            return data.decode("utf-8", "replace")
        if not data:
            return None
        try:
            return json.loads(data)
        except ValueError:
            raise ProviderError("provider_invalid_response") from None


def tail(text, lines):
    """Last ``lines`` lines of text, redacted, capped at 64 KiB."""
    kept = text.splitlines()[-lines:]
    joined = "\n".join(kept)
    truncated = len(joined.encode()) > 65536
    if truncated:
        joined = joined.encode()[-65536:].decode("utf-8", "ignore")
    return {"available": True, "text": redact(joined), "truncated": truncated or len(text.splitlines()) > lines}
