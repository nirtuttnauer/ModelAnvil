"""Connect this project to remote MCP servers, signing in with OAuth when they ask.

Sign-in follows the MCP authorization spec: an unauthenticated request returns
401 with ``WWW-Authenticate: Bearer resource_metadata=...``; the protected
resource metadata (RFC 9728) names the authorization server, whose metadata
(RFC 8414 or OpenID discovery) gives the endpoints. ModelAnvil identifies
itself with a client ID metadata document when the server supports them and
this installation has a public https address, otherwise it registers itself
(RFC 7591), otherwise it uses a client ID the person typed. The browser is sent
to the authorization endpoint with PKCE (S256), ``state`` and ``resource``
(RFC 8707), and comes back to ``/oauth/mcp-callback``. Tokens are stored
sealed, refreshed shortly before they expire and revoked on disconnect.

Servers that take an API key use a header instead. Every outbound request goes
through :mod:`modelanvil.agent_access.safe_http`.
"""
from __future__ import annotations

import base64
import hashlib
import json
import re
import secrets
from datetime import timedelta
from urllib.parse import urlencode, urlsplit, urlunsplit

from django.conf import settings as django_settings
from django.db import transaction
from django.utils import timezone

from modelanvil.agent_access import safe_http, secret_box
from modelanvil.agent_access.models import RemoteMcpServer, digest
from modelanvil.agent_access.safe_http import RemoteError
from modelanvil.core.privacy import PrivacyRefused, refuse_when_offline

CALLBACK_PATH = "/oauth/mcp-callback"
CLIENT_DOCUMENT_PATH = "/oauth/mcp-client.json"
CLIENT_NAME = "ModelAnvil"
REFRESH_MARGIN = timedelta(seconds=90)
HEADER_NAME = re.compile(r"[A-Za-z0-9-]{1,64}")
FORBIDDEN_HEADERS = {"host", "content-type", "content-length", "accept", "connection", "cookie",
                     "mcp-protocol-version", "mcp-session-id", "mcp-method", "mcp-name", "transfer-encoding"}
_PARAM = re.compile(r'([A-Za-z_][A-Za-z0-9_-]*)\s*=\s*(?:"((?:[^"\\]|\\.)*)"|([^\s,]+))')


class ConnectError(ValueError):
    pass


# ---------------------------------------------------------------- helpers

def canonical_endpoint(value: str) -> str:
    """Lower-case scheme and host, no fragment, no trailing slash: the resource indicator."""
    if not isinstance(value, str) or not value.strip() or len(value) > 2048:
        raise ConnectError("Enter the server's MCP address, for example https://mcp.example.com/mcp.")
    try:
        parts = urlsplit(value.strip())
    except ValueError:
        raise ConnectError("Enter the server's MCP address, for example https://mcp.example.com/mcp.") from None
    if parts.scheme not in ("https", "http") or not parts.hostname or parts.username or parts.password or parts.fragment:
        raise ConnectError("Enter an https address without a user name, password or #fragment.")
    try:
        port = parts.port
    except ValueError:
        raise ConnectError("Enter the server's MCP address with a valid port, for example https://mcp.example.com/mcp.") from None
    netloc = parts.hostname.lower() + (f":{port}" if port else "")
    path = parts.path.rstrip("/") if parts.path not in ("", "/") else ""
    return urlunsplit((parts.scheme.lower(), netloc, path, parts.query, ""))


def _origin(url: str) -> str:
    parts = urlsplit(url)
    return f"{parts.scheme}://{parts.netloc}"


def _challenge(header: str) -> dict:
    """Parse the parameters of a Bearer WWW-Authenticate challenge."""
    if not header:
        return {}
    match = re.search(r"Bearer\s+(.*)", header, re.IGNORECASE | re.DOTALL)
    if not match:
        return {}
    return {m.group(1).lower(): (m.group(2) if m.group(2) is not None else m.group(3)).replace('\\"', '"')
            for m in _PARAM.finditer(match.group(1))}


def _json(response: safe_http.Response, what: str) -> dict:
    if response.status != 200:
        raise RemoteError(f"{what} returned HTTP {response.status}.")
    value = response.json()
    if not isinstance(value, dict):
        raise RemoteError(f"{what} is not a JSON object.")
    return value


def _initialize_body() -> bytes:
    return (b'{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-11-25",'
            b'"capabilities":{},"clientInfo":{"name":"ModelAnvil","version":"1"}}}')


def _probe(endpoint: str, headers: dict | None = None) -> safe_http.Response:
    return safe_http.request("POST", endpoint, data=_initialize_body(), headers={
        "Content-Type": "application/json", "Accept": "application/json, text/event-stream",
        "MCP-Protocol-Version": "2025-11-25", **(headers or {})}, max_bytes=64 * 1024)


# ---------------------------------------------------------------- discovery

def _resource_metadata(endpoint: str, hint: str) -> dict | None:
    parts = urlsplit(endpoint)
    candidates = [hint] if hint else []
    path = parts.path.rstrip("/")
    if path:
        candidates.append(f"{_origin(endpoint)}/.well-known/oauth-protected-resource{path}")
    candidates.append(f"{_origin(endpoint)}/.well-known/oauth-protected-resource")
    for url in candidates:
        try:
            response = safe_http.request("GET", url, max_bytes=64 * 1024)
        except RemoteError:
            if url == hint:
                raise
            continue
        if response.status == 200:
            document = _json(response, "The server's resource metadata")
            resource = document.get("resource")
            if resource and canonical_endpoint(resource) not in (canonical_endpoint(endpoint), canonical_endpoint(_origin(endpoint))):
                raise RemoteError("The server's resource metadata names a different server.")
            return document
    return None


def _server_metadata(issuer: str) -> dict:
    parts = urlsplit(issuer)
    base = _origin(issuer)
    path = parts.path.rstrip("/")
    if path:
        candidates = [f"{base}/.well-known/oauth-authorization-server{path}",
                      f"{base}/.well-known/openid-configuration{path}",
                      f"{base}{path}/.well-known/openid-configuration"]
    else:
        candidates = [f"{base}/.well-known/oauth-authorization-server", f"{base}/.well-known/openid-configuration"]
    for url in candidates:
        response = safe_http.request("GET", url, max_bytes=64 * 1024)
        if response.status != 200:
            continue
        document = _json(response, "The sign-in server's metadata")
        if document.get("issuer") and document["issuer"].rstrip("/") != issuer.rstrip("/"):
            raise RemoteError("The sign-in server's metadata names a different issuer.")
        return document
    raise RemoteError("The sign-in server doesn't publish its OAuth metadata.")


def discover(endpoint: str) -> dict:
    """Ask the server whether it needs sign-in, and if so where.

    Returns ``{"auth": "none"}`` when the server answers without a credential,
    or the OAuth settings to use.
    """
    response = _probe(endpoint)
    if response.status in (200, 202):
        return {"auth": "none"}
    if response.status not in (401, 403):
        raise RemoteError(f"The server answered HTTP {response.status} instead of speaking MCP.")
    challenge = _challenge(response.headers.get("www-authenticate", ""))
    resource = _resource_metadata(endpoint, challenge.get("resource_metadata", ""))
    issuers = (resource or {}).get("authorization_servers") or [_origin(endpoint)]
    if not isinstance(issuers, list) or not all(isinstance(i, str) for i in issuers):
        raise RemoteError("The server's resource metadata lists no sign-in server.")
    issuer = issuers[0]
    safe_http.check(issuer)
    metadata = _server_metadata(issuer)
    if "S256" not in (metadata.get("code_challenge_methods_supported") or []):
        raise RemoteError("The sign-in server doesn't support PKCE (S256), so ModelAnvil can't sign in safely.")
    for key in ("authorization_endpoint", "token_endpoint"):
        if not isinstance(metadata.get(key), str):
            raise RemoteError("The sign-in server's metadata is missing its endpoints.")
        safe_http.check(metadata[key])
    scope = challenge.get("scope") or " ".join((resource or {}).get("scopes_supported") or [])
    return {
        "auth": "oauth",
        "issuer": issuer,
        "authorization_endpoint": metadata["authorization_endpoint"],
        "token_endpoint": metadata["token_endpoint"],
        "revocation_endpoint": metadata.get("revocation_endpoint") or "",
        "registration_endpoint": metadata.get("registration_endpoint") or "",
        "client_id_metadata_document_supported": metadata.get("client_id_metadata_document_supported") is True,
        "iss_supported": metadata.get("authorization_response_iss_parameter_supported") is True,
        "auth_methods": metadata.get("token_endpoint_auth_methods_supported") or ["client_secret_basic"],
        "scope": scope[:1000],
        "resource": canonical_endpoint((resource or {}).get("resource") or endpoint),
    }


# ---------------------------------------------------------------- client identity

def callback_url(base: str) -> str:
    return base + CALLBACK_PATH


def client_document(base: str) -> dict:
    """The client ID metadata document ModelAnvil publishes for itself."""
    return {
        "client_id": base + CLIENT_DOCUMENT_PATH,
        "client_name": CLIENT_NAME,
        "client_uri": base,
        "redirect_uris": [callback_url(base)],
        "grant_types": ["authorization_code", "refresh_token"],
        "response_types": ["code"],
        "token_endpoint_auth_method": "none",
    }


def _publicly_reachable(base: str) -> bool:
    try:
        target = safe_http.check(base)
    except RemoteError:
        return False
    return target.scheme == "https" and target.host not in safe_http.LOOPBACK


def _identify(settings_: dict, base: str, manual_client_id: str, manual_secret: str) -> tuple[dict, dict]:
    """Pick the client ID: typed, metadata document, or dynamic registration."""
    if manual_client_id:
        return {"client_id": manual_client_id, "client_kind": "manual",
                "auth_method": "client_secret_post" if manual_secret else "none"}, {"client_secret": manual_secret}
    if settings_["client_id_metadata_document_supported"] and _publicly_reachable(base):
        return {"client_id": base + CLIENT_DOCUMENT_PATH, "client_kind": "metadata_document", "auth_method": "none"}, {}
    if settings_["registration_endpoint"]:
        body = {**client_document(base), "application_type": "web"}
        body.pop("client_id")
        if settings_["scope"]:
            body["scope"] = settings_["scope"]
        response = safe_http.request("POST", settings_["registration_endpoint"], data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"}, max_bytes=64 * 1024)
        if response.status not in (200, 201):
            raise RemoteError(f"The sign-in server refused to register ModelAnvil (HTTP {response.status}).")
        registered = response.json()
        if not isinstance(registered, dict) or not isinstance(registered.get("client_id"), str):
            raise RemoteError("The sign-in server's registration response has no client ID.")
        secret = registered.get("client_secret") if isinstance(registered.get("client_secret"), str) else ""
        method = registered.get("token_endpoint_auth_method") or ("client_secret_basic" if secret else "none")
        return {"client_id": registered["client_id"], "client_kind": "registered", "auth_method": method}, {"client_secret": secret}
    raise ConnectError("This server's sign-in needs a client ID. Ask the server's owner for one and enter it under Advanced.")


# ---------------------------------------------------------------- connect and sign in

def _pkce() -> tuple[str, str]:
    verifier = secrets.token_urlsafe(48)
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
    return verifier, challenge


def validate_header(name: str, value: str) -> tuple[str, str]:
    name = (name or "Authorization").strip()
    if not HEADER_NAME.fullmatch(name) or name.lower() in FORBIDDEN_HEADERS:
        raise ConnectError("Use a header name such as Authorization or X-API-Key.")
    if not isinstance(value, str) or not value.strip() or len(value) > 4096 or "\r" in value or "\n" in value:
        raise ConnectError("Enter the header value, such as Bearer followed by your API key.")
    return name, value.strip()


def create(*, tenant, project, user, name: str, endpoint: str, auth: str = "auto", header_name: str = "",
           header_value: str = "", client_id: str = "", client_secret: str = "", base: str) -> tuple[RemoteMcpServer, str]:
    """Add a server. Returns the row and, for OAuth, the URL to send the browser to."""
    endpoint = canonical_endpoint(endpoint)
    _refuse_offline(tenant, project)
    safe_http.check(endpoint)
    name = (name or "").strip() or urlsplit(endpoint).hostname
    if len(name) > 80:
        raise ConnectError("Use a name of 80 characters or fewer.")
    if RemoteMcpServer.objects.filter(project_id=project).count() >= RemoteMcpServer.MAX_PER_PROJECT:
        raise ConnectError(f"A project can connect up to {RemoteMcpServer.MAX_PER_PROJECT} servers. Remove one first.")
    if RemoteMcpServer.objects.filter(project_id=project, endpoint=endpoint).exists():
        raise ConnectError("This server is already connected to the project.")
    if auth not in ("auto", "oauth", "header", "none"):
        raise ConnectError("Choose how to sign in.")
    row = RemoteMcpServer(tenant_id=tenant, project_id=project, created_by=user, name=name, endpoint=endpoint)
    if auth == "header":
        row.header_name, value = validate_header(header_name, header_value)
        row.auth_kind = RemoteMcpServer.Auth.HEADER
        row.sealed = secret_box.seal({"header_value": value})
        row.save()
        _first_connect(row)
        return row, ""
    found = discover(endpoint)
    if found["auth"] == "none":
        if auth == "oauth":
            raise ConnectError("This server answered without asking for sign-in.")
        row.auth_kind = RemoteMcpServer.Auth.NONE
        row.save()
        _first_connect(row)
        return row, ""
    if auth == "none":
        raise ConnectError("This server asks for sign-in. Choose Sign in or API key.")
    row.auth_kind = RemoteMcpServer.Auth.OAUTH
    identity, client_secrets = _identify(found, base, (client_id or "").strip()[:500], (client_secret or "").strip()[:500])
    row.oauth = {**{k: v for k, v in found.items() if k != "auth"}, **identity, "redirect_uri": callback_url(base)}
    row.sealed = secret_box.seal(client_secrets)
    row.save()
    return row, begin_sign_in(row)


def _first_connect(row: RemoteMcpServer) -> None:
    """Don't keep a server whose first connection failed; the person fixes the details and tries again."""
    try:
        _finish_connect(row)
    except ConnectError:
        _disable_in_project(row)
        row.delete()
        raise


def begin_sign_in(row: RemoteMcpServer) -> str:
    """Store a fresh state and PKCE verifier; return the authorization URL."""
    if row.auth_kind != RemoteMcpServer.Auth.OAUTH:
        raise ConnectError("This server doesn't use sign-in.")
    state = secrets.token_urlsafe(32)
    verifier, challenge = _pkce()
    stored = secret_box.unseal(row.sealed)
    stored["code_verifier"] = verifier
    row.sealed = secret_box.seal(stored)
    row.pending_state = digest(state)
    row.pending_expires_at = timezone.now() + RemoteMcpServer.PENDING_TTL
    if row.status != RemoteMcpServer.Status.CONNECTED:
        row.status = RemoteMcpServer.Status.PENDING
    row.save(update_fields=["sealed", "pending_state", "pending_expires_at", "status", "updated_at"])
    oauth = row.oauth
    params = {"response_type": "code", "client_id": oauth["client_id"], "redirect_uri": oauth["redirect_uri"],
              "state": state, "code_challenge": challenge, "code_challenge_method": "S256",
              "resource": oauth["resource"]}
    if oauth.get("scope"):
        params["scope"] = oauth["scope"]
    separator = "&" if "?" in oauth["authorization_endpoint"] else "?"
    return oauth["authorization_endpoint"] + separator + urlencode(params)


def _token_request(row: RemoteMcpServer, form: dict, stored: dict) -> dict:
    _refuse_offline(row.tenant_id, row.project_id)
    oauth = row.oauth
    headers = {}
    form = {**form, "resource": oauth["resource"]}
    secret = stored.get("client_secret", "")
    method = oauth.get("auth_method", "none")
    if secret and method == "client_secret_basic":
        from urllib.parse import quote
        pair = f"{quote(oauth['client_id'], safe='')}:{quote(secret, safe='')}"
        headers["Authorization"] = "Basic " + base64.b64encode(pair.encode()).decode()
    else:
        form["client_id"] = oauth["client_id"]
        if secret:
            form["client_secret"] = secret
    response = safe_http.request("POST", oauth["token_endpoint"], form=form, headers=headers, max_bytes=64 * 1024)
    value = response.json() if response.body else {}
    if response.status != 200 or not isinstance(value, dict) or not isinstance(value.get("access_token"), str):
        error = value.get("error") if isinstance(value, dict) else None
        raise RemoteError(f"The sign-in server refused the token request ({error or f'HTTP {response.status}'}).")
    if str(value.get("token_type", "bearer")).lower() != "bearer":
        raise RemoteError("The sign-in server issued a token type ModelAnvil can't use.")
    return value


def _store_tokens(row: RemoteMcpServer, stored: dict, value: dict) -> None:
    stored["access_token"] = value["access_token"]
    if isinstance(value.get("refresh_token"), str):
        stored["refresh_token"] = value["refresh_token"]
    expires = value.get("expires_in")
    row.token_expires_at = timezone.now() + timedelta(seconds=int(expires)) if isinstance(expires, (int, float)) and expires > 0 else None
    row.sealed = secret_box.seal(stored)


def complete_sign_in(*, state: str, code: str, iss: str, error: str) -> RemoteMcpServer:
    """Handle the browser coming back from the sign-in server."""
    if not state:
        raise ConnectError("The sign-in response is missing its state.")
    with transaction.atomic():
        row = RemoteMcpServer.objects.select_for_update().filter(pending_state=digest(state)).first()
        if row is None or not row.pending_expires_at or row.pending_expires_at < timezone.now():
            raise ConnectError("This sign-in link has expired. Start again from Settings.")
        stored = secret_box.unseal(row.sealed)
        verifier = stored.pop("code_verifier", "")
        row.pending_state = ""
        row.pending_expires_at = None
        row.sealed = secret_box.seal(stored)
        row.save(update_fields=["pending_state", "pending_expires_at", "sealed", "updated_at"])
    if iss and iss.rstrip("/") != row.oauth.get("issuer", "").rstrip("/") or row.oauth.get("iss_supported") and not iss:
        _fail(row, "The sign-in response came from a different server.")
        raise ConnectError("The sign-in response came from a different server.")
    if error:
        message = "Sign-in was cancelled." if error == "access_denied" else f"The sign-in server returned {error[:60]}."
        _fail(row, message)
        raise ConnectError(message)
    if not code or not verifier:
        _fail(row, "The sign-in response is incomplete.")
        raise ConnectError("The sign-in response is incomplete.")
    try:
        value = _token_request(row, {"grant_type": "authorization_code", "code": code,
                                     "redirect_uri": row.oauth["redirect_uri"], "code_verifier": verifier}, stored)
    except RemoteError as exc:
        _fail(row, str(exc))
        raise ConnectError(str(exc)) from exc
    _store_tokens(row, stored, value)
    row.credential_epoch += 1
    row.save(update_fields=["sealed", "token_expires_at", "credential_epoch", "updated_at"])
    _finish_connect(row)
    return row


def _fail(row: RemoteMcpServer, message: str, status: str | None = None) -> None:
    row.last_error = message[:500]
    if status or row.status != RemoteMcpServer.Status.CONNECTED:
        row.status = status or RemoteMcpServer.Status.ERROR
    row.save(update_fields=["last_error", "status", "updated_at"])


def _refuse_offline(tenant, project) -> None:
    try:
        refuse_when_offline("A connected tool server", tenant, project)
    except PrivacyRefused as exc:
        raise ConnectError(str(exc)) from None


def _transport_for(row: RemoteMcpServer) -> dict:
    _refuse_offline(row.tenant_id, row.project_id)
    target = safe_http.check(row.endpoint)
    return {"credential": credential(row), "resolve_to": target.address}


def _finish_connect(row: RemoteMcpServer) -> None:
    """Read the tool list and mark the server connected; keep earlier tool choices that still exist."""
    from modelanvil.runners import mcp_connections
    _refuse_offline(row.tenant_id, row.project_id)  # before the try: being offline is not a fault of the server
    try:
        value = {"id": str(row.id), "name": row.name, "kind": "http", "endpoint": row.endpoint, "available": True,
                 "read_only": True, "source": "connected", "allowed_tools": [],
                 "auth_header": row.header_name if row.auth_kind == "header" else "Authorization",
                 "raw_header": row.auth_kind == "header",
                 "allow_http_loopback": bool(django_settings.DEBUG) and urlsplit(row.endpoint).scheme == "http",
                 **_transport_for(row)}
        found = mcp_connections.full_catalog(value)
    except (ValueError, secret_box.SecretUnavailable) as exc:
        _fail(row, _plain(exc), RemoteMcpServer.Status.ERROR)
        raise ConnectError(row.last_error) from exc
    tools = found["tools"]
    names = {tool["name"] for tool in tools}
    kept = [name for name in row.allowed_tools if name in names]
    if not row.connected_at:
        # First connection: pre-select up to eight read-only tools; people opt in to tools that change data.
        kept = [tool["name"] for tool in tools if tool["read_only"]][:RemoteMcpServer.MAX_ALLOWED_TOOLS]
    row.catalog = tools
    row.allowed_tools = kept
    row.server_info = {**found["server_info"], "protocol_version": found["protocol_version"]}
    row.status = RemoteMcpServer.Status.CONNECTED
    row.last_error = ""
    row.connected_at = row.connected_at or timezone.now()
    row.save()
    _enable_in_project(row)


def _plain(exc: Exception) -> str:
    text = str(exc)
    if "did not complete" in text or "incomplete" in text:
        return "The server didn't answer the MCP tool list. Check the address and sign-in."
    return text[:500]


def _enable_in_project(row: RemoteMcpServer) -> None:
    """Connecting is the administrator's choice to let this project's chats use the server."""
    from modelanvil.core.models import ProjectPrivacyPolicy
    policy, _ = ProjectPrivacyPolicy.all_objects.get_or_create(tenant_id=row.tenant_id, project_id=row.project_id)
    if str(row.id) not in policy.mcp_targets:
        policy.mcp_targets = [*policy.mcp_targets, str(row.id)]
        policy.save(update_fields=["mcp_targets", "updated_at"])


def _disable_in_project(row: RemoteMcpServer) -> None:
    from modelanvil.core.models import ProjectPrivacyPolicy
    policy = ProjectPrivacyPolicy.all_objects.filter(tenant_id=row.tenant_id, project_id=row.project_id).first()
    if policy and str(row.id) in policy.mcp_targets:
        policy.mcp_targets = [v for v in policy.mcp_targets if v != str(row.id)]
        policy.save(update_fields=["mcp_targets", "updated_at"])


# ---------------------------------------------------------------- use, refresh, revoke

def credential(row: RemoteMcpServer) -> str:
    """The value to send, refreshing an OAuth access token that is about to expire."""
    if row.auth_kind == RemoteMcpServer.Auth.NONE:
        return ""
    if row.auth_kind == RemoteMcpServer.Auth.HEADER:
        return secret_box.unseal(row.sealed).get("header_value", "")
    stored = secret_box.unseal(row.sealed)
    if row.token_expires_at is None or row.token_expires_at - REFRESH_MARGIN > timezone.now():
        if stored.get("access_token"):
            return stored["access_token"]
    return refresh(row)


def refresh(row: RemoteMcpServer) -> str:
    # Mark the row before raising: an exception inside the atomic block would roll the mark back.
    failure = ""
    with transaction.atomic():
        row = RemoteMcpServer.objects.select_for_update().get(pk=row.pk)
        stored = secret_box.unseal(row.sealed)
        if row.token_expires_at and row.token_expires_at - REFRESH_MARGIN > timezone.now() and stored.get("access_token"):
            return stored["access_token"]  # someone else refreshed while we waited for the lock
        if not stored.get("refresh_token"):
            failure = "The sign-in expired. Sign in again."
        else:
            try:
                value = _token_request(row, {"grant_type": "refresh_token", "refresh_token": stored["refresh_token"]}, stored)
            except RemoteError:
                failure = "The sign-in expired or was revoked. Sign in again."
        if failure:
            row.status = RemoteMcpServer.Status.NEEDS_SIGN_IN
            row.last_error = failure
            row.save(update_fields=["status", "last_error", "updated_at"])
        else:
            _store_tokens(row, stored, value)
            row.save(update_fields=["sealed", "token_expires_at", "updated_at"])
    if failure:
        raise ConnectError(failure)
    return stored["access_token"]


def transport(identifier, tenant, project) -> dict:
    """Credential and pinned address for one use of a connected server."""
    row = RemoteMcpServer.objects.get(pk=identifier, tenant_id=tenant, project_id=project)
    if row.status != RemoteMcpServer.Status.CONNECTED:
        raise ConnectError("Sign in to this server again in Settings.")
    try:
        result = _transport_for(row)
    except secret_box.SecretUnavailable as exc:
        _fail(row, str(exc), RemoteMcpServer.Status.NEEDS_SIGN_IN)
        raise
    RemoteMcpServer.objects.filter(pk=row.pk).update(last_used_at=timezone.now())
    return result


def refresh_tools(row: RemoteMcpServer) -> RemoteMcpServer:
    _finish_connect(row)
    row.credential_epoch += 1
    row.save(update_fields=["credential_epoch", "updated_at"])
    return row


def set_allowed_tools(row: RemoteMcpServer, names: list) -> RemoteMcpServer:
    if not isinstance(names, list) or any(not isinstance(n, str) for n in names) or len(set(names)) != len(names):
        raise ConnectError("Choose tools from the list.")
    if len(names) > RemoteMcpServer.MAX_ALLOWED_TOOLS:
        raise ConnectError(f"Chat can use up to {RemoteMcpServer.MAX_ALLOWED_TOOLS} tools from one server.")
    known = {tool["name"] for tool in row.catalog}
    if set(names) - known:
        raise ConnectError("Some of those tools aren't offered by this server. Refresh the tool list.")
    row.allowed_tools = sorted(names)
    row.credential_epoch += 1
    row.save(update_fields=["allowed_tools", "credential_epoch", "updated_at"])
    return row


def disconnect(row: RemoteMcpServer) -> None:
    """Revoke tokens at the sign-in server (best effort), then forget the server."""
    if row.auth_kind == RemoteMcpServer.Auth.OAUTH and row.oauth.get("revocation_endpoint"):
        try:
            stored = secret_box.unseal(row.sealed)
        except secret_box.SecretUnavailable:
            stored = {}
        for kind in ("refresh_token", "access_token"):
            if stored.get(kind):
                try:
                    form = {"token": stored[kind], "token_type_hint": kind, "client_id": row.oauth["client_id"]}
                    if stored.get("client_secret"):
                        form["client_secret"] = stored["client_secret"]
                    _refuse_offline(row.tenant_id, row.project_id)
                    safe_http.request("POST", row.oauth["revocation_endpoint"], form=form, max_bytes=16 * 1024)
                except (RemoteError, ConnectError):
                    pass
    _disable_in_project(row)
    row.delete()


def public(row: RemoteMcpServer) -> dict:
    """What the web app may see: never a credential."""
    oauth = row.oauth or {}
    return {
        "id": str(row.id),
        "name": row.name,
        "endpoint": row.endpoint,
        "auth": row.auth_kind,
        "header_name": row.header_name if row.auth_kind == "header" else "",
        "status": row.status,
        "last_error": row.last_error,
        "sign_in_server": urlsplit(oauth["issuer"]).hostname if oauth.get("issuer") else "",
        "client_kind": oauth.get("client_kind", ""),
        "scope": oauth.get("scope", ""),
        "token_expires_at": row.token_expires_at.isoformat() if row.token_expires_at else None,
        "server_info": row.server_info,
        "tools": row.catalog,
        "allowed_tools": row.allowed_tools,
        "read_only": row.read_only,
        "connected_at": row.connected_at.isoformat() if row.connected_at else None,
        "last_used_at": row.last_used_at.isoformat() if row.last_used_at else None,
        "created_by": getattr(row.created_by, "email", "") if row.created_by_id else "",
    }
