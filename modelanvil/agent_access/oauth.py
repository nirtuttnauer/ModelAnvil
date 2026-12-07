"""OAuth 2.1 authorization server logic for agents (authorization code + PKCE).

Supports client ID metadata documents (HTTPS URL client IDs), dynamic client
registration (RFC 7591) as a fallback, resource indicators (RFC 8707) bound to
the MCP endpoint, issuer identification in redirects (RFC 9207), refresh token
rotation with reuse detection, and token revocation (RFC 7009).
"""
from __future__ import annotations

import base64
import hashlib
import secrets
from datetime import timedelta
from urllib.parse import urlencode, urlsplit, urlunsplit, parse_qsl

from django.conf import settings
from django.db import transaction
from django.utils import timezone

from modelanvil.agent_access import client_metadata, scopes as scope_catalog
from modelanvil.agent_access.models import (
    ACCESS_TTL, CODE_TTL, REFRESH_TTL, REQUEST_TTL,
    AgentAuthorizationCode, AgentAuthorizationRequest, AgentClient, AgentGrant, AgentToken, digest, new_secret,
)
from modelanvil.identity.models import ApiKey, Project, Role, generate_api_key, role_at_least

METADATA_CACHE = timedelta(hours=1)
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "[::1]", "::1"}
BLOCKED_SCHEMES = {"javascript", "data", "file", "vbscript", "about", "blob", "ftp"}


class OAuthError(Exception):
    def __init__(self, error: str, description: str, status: int = 400):
        super().__init__(description)
        self.error, self.description, self.status = error, description, status

    def body(self) -> dict:
        return {"error": self.error, "error_description": self.description}


# ---------------------------------------------------------------------------
# URLs
# ---------------------------------------------------------------------------
def base_url(request) -> str:
    configured = getattr(settings, "MODELANVIL_PUBLIC_URL", "")
    if configured:
        return configured.rstrip("/")
    return f"{request.scheme}://{request.get_host()}"


def resource_url(request) -> str:
    return base_url(request) + "/mcp"


def same_resource(value: str, request) -> bool:
    return not value or value.rstrip("/") == resource_url(request)


# ---------------------------------------------------------------------------
# Clients
# ---------------------------------------------------------------------------
def _valid_redirect(uri: str) -> bool:
    if not isinstance(uri, str) or not 0 < len(uri) <= 2048:
        return False
    parts = urlsplit(uri)
    scheme = parts.scheme.lower()
    if not scheme or parts.fragment or scheme in BLOCKED_SCHEMES:
        return False
    if scheme == "https":
        return bool(parts.hostname)
    if scheme == "http":
        return parts.hostname in LOOPBACK_HOSTS or (parts.hostname or "").endswith(".localhost")
    # Private-use schemes for native apps (RFC 8252 section 7.1).
    return "." in scheme or scheme.isalnum()


def register_client(data: dict) -> AgentClient:
    if not isinstance(data, dict):
        raise OAuthError("invalid_client_metadata", "Send client metadata as a JSON object.")
    uris = data.get("redirect_uris")
    if not isinstance(uris, list) or not 1 <= len(uris) <= 10 or not all(_valid_redirect(uri) for uri in uris):
        raise OAuthError("invalid_redirect_uri",
                         "Give 1 to 10 redirect URIs: https, http on localhost, or an app scheme, without fragments.")
    method = data.get("token_endpoint_auth_method", "none")
    if method != "none":
        raise OAuthError("invalid_client_metadata", "Only public clients are supported (token_endpoint_auth_method none).")
    grant_types = data.get("grant_types", ["authorization_code", "refresh_token"])
    if not isinstance(grant_types, list) or set(grant_types) - {"authorization_code", "refresh_token"}:
        raise OAuthError("invalid_client_metadata", "Supported grant types are authorization_code and refresh_token.")
    name = str(data.get("client_name") or "").strip()[:200] or "Unnamed agent"
    application_type = data.get("application_type", "native")
    if application_type not in ("native", "web"):
        raise OAuthError("invalid_client_metadata", "application_type must be native or web.")
    client_uri = data.get("client_uri", "")
    if client_uri and (not isinstance(client_uri, str) or urlsplit(client_uri).scheme != "https"):
        client_uri = ""
    return AgentClient.objects.create(
        client_id="mac_" + secrets.token_urlsafe(18), kind=AgentClient.Kind.REGISTERED, name=name,
        client_uri=client_uri[:512], redirect_uris=uris, application_type=application_type,
        metadata={"grant_types": grant_types, "token_endpoint_auth_method": "none"},
    )


def resolve_client(client_id: str) -> AgentClient:
    if not client_id or len(client_id) > 512:
        raise OAuthError("invalid_client", "Unknown client.", 401)
    client = AgentClient.objects.filter(client_id=client_id).first()
    if not client_metadata.is_metadata_url(client_id):
        if client is None:
            raise OAuthError("invalid_client", "Unknown client. Register it first.", 401)
        return client
    if client and client.fetched_at and timezone.now() - client.fetched_at < METADATA_CACHE:
        return client
    try:
        document = client_metadata.fetch(client_id)
    except client_metadata.MetadataError as exc:
        raise OAuthError("invalid_client", str(exc), 401) from exc
    uris = [uri for uri in document["redirect_uris"] if _valid_redirect(uri)][:10]
    if not uris:
        raise OAuthError("invalid_client", "The client metadata document has no usable redirect URIs.", 401)
    fields = {"kind": AgentClient.Kind.METADATA_DOCUMENT, "name": document["client_name"].strip()[:200],
              "client_uri": str(document.get("client_uri") or "")[:512], "redirect_uris": uris,
              "application_type": document.get("application_type", "native") if document.get("application_type") in ("native", "web") else "native",
              "metadata": {key: document[key] for key in ("grant_types", "response_types", "scope") if key in document},
              "fetched_at": timezone.now()}
    client, _ = AgentClient.objects.update_or_create(client_id=client_id, defaults=fields)
    return client


def redirect_allowed(client: AgentClient, uri: str) -> bool:
    if uri in client.redirect_uris:
        return True
    # Loopback redirects may use any port (RFC 8252 section 7.3).
    parts = urlsplit(uri)
    if parts.scheme != "http" or parts.hostname not in LOOPBACK_HOSTS:
        return False
    for registered in client.redirect_uris:
        other = urlsplit(registered)
        if other.scheme == "http" and other.hostname == parts.hostname and other.path == parts.path and other.query == parts.query:
            return True
    return False


def with_params(uri: str, params: dict) -> str:
    parts = urlsplit(uri)
    query = parse_qsl(parts.query, keep_blank_values=True) + [(k, v) for k, v in params.items() if v not in (None, "")]
    return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(query), ""))


# ---------------------------------------------------------------------------
# Authorization
# ---------------------------------------------------------------------------
def start_authorization(params, request) -> AgentAuthorizationRequest:
    """Validate an authorization request.

    Raises :class:`OAuthError` with ``status`` 400 when the client or redirect
    is untrustworthy (show an error page). Raises a ``RedirectError`` when the
    error can safely go back to the client.
    """
    client = resolve_client(params.get("client_id", ""))
    redirect_uri = params.get("redirect_uri") or (client.redirect_uris[0] if len(client.redirect_uris) == 1 else "")
    if not redirect_uri or not redirect_allowed(client, redirect_uri):
        raise OAuthError("invalid_request", "This redirect URI is not registered for the client.")
    state = params.get("state", "")[:1024]
    def back(error, description):
        return RedirectError(with_params(redirect_uri, {"error": error, "error_description": description, "state": state,
                                                        "iss": base_url(request)}))
    if params.get("response_type") != "code":
        raise back("unsupported_response_type", "Only response_type=code is supported.")
    challenge, method = params.get("code_challenge", ""), params.get("code_challenge_method", "")
    if method != "S256" or not 43 <= len(challenge) <= 128:
        raise back("invalid_request", "PKCE with code_challenge_method=S256 is required.")
    resource = params.get("resource", "")
    if not same_resource(resource, request):
        raise back("invalid_target", "This server only issues tokens for its MCP endpoint.")
    requested = scope_catalog.parse(params.get("scope"))
    if not requested:
        raise back("invalid_scope", "None of the requested scopes exist on this server.")
    AgentAuthorizationRequest.objects.filter(expires_at__lt=timezone.now()).delete()
    return AgentAuthorizationRequest.objects.create(
        handle=secrets.token_urlsafe(32), client=client, redirect_uri=redirect_uri, state=state,
        code_challenge=challenge, scopes=scope_catalog.normalize(requested), resource=resource or resource_url(request),
        expires_at=timezone.now() + REQUEST_TTL,
    )


class RedirectError(Exception):
    def __init__(self, location: str):
        super().__init__(location)
        self.location = location


def pending_request(handle: str) -> AgentAuthorizationRequest:
    item = AgentAuthorizationRequest.objects.select_related("client").filter(handle=handle or "").first()
    if item is None or item.is_expired():
        raise OAuthError("invalid_request", "This sign-in request expired. Start the connection from your agent again.", 404)
    return item


def approver(request) -> dict:
    """Describe who is approving: tenant, user, role and any project restriction."""
    key: ApiKey = request.auth
    return {"tenant_id": request.modelanvil_tenant, "user": key.created_by if key.created_by_id else None,
            "role": request.modelanvil_role, "key_id": key.pk, "key_project_id": key.project_id}


@transaction.atomic
def approve(item: AgentAuthorizationRequest, who: dict, project_id, chosen_scopes, request) -> str:
    if who["key_project_id"] and str(project_id or "") != str(who["key_project_id"]):
        raise OAuthError("access_denied", "Your sign-in is limited to one project; connect the agent to that project.", 403)
    project = None
    if project_id:
        project = Project.all_objects.filter(pk=project_id, tenant_id=who["tenant_id"]).first()
        if project is None:
            raise OAuthError("invalid_request", "Choose a project in this workspace.", 400)
    granted = scope_catalog.allowed_by_role(scope_catalog.normalize(
        [name for name in chosen_scopes if name in item.scopes]), who["role"])
    if not granted:
        raise OAuthError("invalid_scope", "Choose at least one permission you are allowed to grant.", 400)
    role = scope_catalog.cap_role(scope_catalog.required_role(granted), who["role"])
    user = who["user"]
    grant = (AgentGrant.objects.select_for_update().select_related("api_key")
             .filter(tenant_id=who["tenant_id"], client=item.client, user=user, project=project, revoked_at__isnull=True)
             .first() if user else None)
    if grant is None:
        _, hashed = generate_api_key()  # the agent never sees this secret; tokens resolve to the key
        key = ApiKey.objects.create(tenant_id=who["tenant_id"], project=project, name=f"Agent: {item.client.name}"[:200],
                                    secret_hash=hashed, role=role, created_by=user)
        grant = AgentGrant.objects.create(tenant_id=who["tenant_id"], project=project, client=item.client, user=user,
                                          approved_by_key=who["key_id"], api_key=key, scopes=granted, role=role)
    else:
        grant.scopes, grant.role, grant.approved_by_key = granted, role, who["key_id"]
        grant.save(update_fields=["scopes", "role", "approved_by_key", "updated_at"])
        grant.api_key.role, grant.api_key.is_active = role, True
        grant.api_key.save(update_fields=["role", "is_active"])
    code, code_hash = new_secret("mkc_")
    AgentAuthorizationCode.objects.create(grant=grant, code_hash=code_hash, redirect_uri=item.redirect_uri,
                                          code_challenge=item.code_challenge, resource=item.resource,
                                          expires_at=timezone.now() + CODE_TTL)
    from modelanvil.core.models import record_audit
    record_audit("agent.connect", "agent_grant", grant.pk, actor_id=who["key_id"], actor_kind="api_key",
                 tenant_id=who["tenant_id"], input_snapshot={"client": item.client.name, "scopes": granted, "role": role,
                                                             "project": str(project.pk) if project else None})
    location = with_params(item.redirect_uri, {"code": code, "state": item.state, "iss": base_url(request)})
    item.delete()
    return location


def deny(item: AgentAuthorizationRequest, request) -> str:
    location = with_params(item.redirect_uri, {"error": "access_denied", "error_description": "The request was declined.",
                                               "state": item.state, "iss": base_url(request)})
    item.delete()
    return location


# ---------------------------------------------------------------------------
# Tokens
# ---------------------------------------------------------------------------
def _pkce_ok(verifier: str, challenge: str) -> bool:
    if not isinstance(verifier, str) or not 43 <= len(verifier) <= 128:
        return False
    computed = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
    return secrets.compare_digest(computed, challenge)


def _issue(grant: AgentGrant, resource: str) -> dict:
    access, access_hash = new_secret("mka_")
    refresh, refresh_hash = new_secret("mkr_")
    now = timezone.now()
    AgentToken.objects.create(grant=grant, kind=AgentToken.Kind.ACCESS, token_hash=access_hash, resource=resource,
                              expires_at=now + ACCESS_TTL)
    AgentToken.objects.create(grant=grant, kind=AgentToken.Kind.REFRESH, token_hash=refresh_hash, resource=resource,
                              expires_at=now + REFRESH_TTL)
    return {"access_token": access, "token_type": "Bearer", "expires_in": int(ACCESS_TTL.total_seconds()),
            "refresh_token": refresh, "scope": " ".join(grant.scopes)}


def exchange(params, request) -> dict:
    grant_type = params.get("grant_type")
    if grant_type == "authorization_code":
        return _exchange_code(params, request)
    if grant_type == "refresh_token":
        return _refresh(params, request)
    raise OAuthError("unsupported_grant_type", "Use authorization_code or refresh_token.")


def _exchange_code(params, request) -> dict:
    # Consume the code in its own transaction so a failed check below still burns it.
    with transaction.atomic():
        record = (AgentAuthorizationCode.objects.select_for_update().select_related("grant__client", "grant__api_key")
                  .filter(code_hash=digest(params.get("code", ""))).first())
        if record is None:
            raise OAuthError("invalid_grant", "The authorization code is invalid.")
        replayed = record.used_at is not None
        if not replayed:
            record.used_at = timezone.now()
            record.save(update_fields=["used_at"])
    grant = record.grant
    if replayed:
        grant.revoke()  # a replayed code means it leaked; cut the connection
        raise OAuthError("invalid_grant", "The authorization code was already used.")
    if timezone.now() >= record.expires_at:
        raise OAuthError("invalid_grant", "The authorization code expired.")
    if params.get("client_id") != grant.client.client_id:
        raise OAuthError("invalid_grant", "The code was issued to a different client.")
    if params.get("redirect_uri", record.redirect_uri) != record.redirect_uri:
        raise OAuthError("invalid_grant", "redirect_uri does not match the authorization request.")
    if not _pkce_ok(params.get("code_verifier", ""), record.code_challenge):
        raise OAuthError("invalid_grant", "PKCE verification failed.")
    resource = params.get("resource") or record.resource
    if not same_resource(resource, request) or (record.resource and resource.rstrip("/") != record.resource.rstrip("/")):
        raise OAuthError("invalid_target", "Tokens can only be issued for this server's MCP endpoint.")
    if not grant.is_active:
        raise OAuthError("invalid_grant", "This connection was revoked.")
    return _issue(grant, record.resource)


def _refresh(params, request) -> dict:
    with transaction.atomic():
        token = (AgentToken.objects.select_for_update().select_related("grant__client", "grant__api_key")
                 .filter(token_hash=digest(params.get("refresh_token", "")), kind=AgentToken.Kind.REFRESH).first())
        if token is None:
            raise OAuthError("invalid_grant", "The refresh token is invalid.")
        grant = token.grant
        if params.get("client_id") and params["client_id"] != grant.client.client_id:
            raise OAuthError("invalid_grant", "The refresh token was issued to a different client.")
        reused = token.rotated_at is not None
        if reused:
            # Reuse of a rotated refresh token: someone else has a copy. End every session for the grant.
            grant.tokens.filter(revoked_at__isnull=True).update(revoked_at=timezone.now())
        elif token.usable() and grant.is_active:
            if params.get("scope") and set(scope_catalog.parse(params["scope"])) - set(grant.scopes):
                raise OAuthError("invalid_scope", "A refresh cannot add permissions. Reconnect the agent instead.")
            token.rotated_at = timezone.now()
            token.save(update_fields=["rotated_at"])
            return _issue(grant, token.resource)
    if reused:
        raise OAuthError("invalid_grant", "The refresh token was already used. Sign in again.")
    raise OAuthError("invalid_grant", "The refresh token expired or was revoked. Sign in again.")


def revoke_token(value: str) -> None:
    token = AgentToken.objects.select_related("grant").filter(token_hash=digest(value or "")).first()
    if token is None:
        return
    if token.kind == AgentToken.Kind.REFRESH:
        token.grant.tokens.filter(revoked_at__isnull=True).update(revoked_at=timezone.now())
    elif token.revoked_at is None:
        token.revoked_at = timezone.now()
        token.save(update_fields=["revoked_at"])


def authenticate_access(value: str, request):
    """Return the active grant for an access token, or None."""
    if not value.startswith("mka_"):
        return None
    token = (AgentToken.objects.select_related("grant__api_key", "grant__client", "grant__tenant")
             .filter(token_hash=digest(value), kind=AgentToken.Kind.ACCESS).first())
    if token is None or not token.usable() or not token.grant.is_active:
        return None
    if token.resource and token.resource.rstrip("/") != resource_url(request):
        return None
    if not token.grant.tenant.is_active():
        return None
    return token.grant


def effective_scopes(grant: AgentGrant) -> list[str]:
    """Scopes still usable given the key's current role (memberships can be lowered later)."""
    role = grant.api_key.role
    if grant.user_id:
        current = grant.user.role_in(grant.tenant_id)
        role = scope_catalog.cap_role(role, current) if current else Role.WORKER
    return scope_catalog.allowed_by_role(grant.scopes, role) if role_at_least(role, Role.VIEWER) else []
