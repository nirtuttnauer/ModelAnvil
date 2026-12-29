"""Authentication and authorization for the identity app.

:class:`ApiKeyAuthentication` resolves an ``Authorization: Bearer mkv_...``
credential to a tenant + role. :class:`TenantRBAC` enforces that the active
tenant (from the principal) has at least the required role for the action.

The DRF auth/permission wiring in ``settings.py`` references these.
"""

from __future__ import annotations

import uuid
from datetime import timedelta
from typing import Optional

from django.urls import Resolver404, resolve
from rest_framework import authentication, exceptions, permissions
from rest_framework.request import Request
from django.utils import timezone

from modelanvil.core.tenancy import ActiveActor, set_active_actor, set_active_project, set_active_tenant
from modelanvil.identity import browser_keys
from modelanvil.identity.models import ApiKey, Role, Tenant, grant_denied, grant_role_for, hash_api_key, role_at_least


# Polling clients authenticate every few seconds. Recording use at most once per
# interval keeps every read request from also writing the credential row.
LAST_USED_INTERVAL = timedelta(seconds=60)


def touch_last_used(credential) -> None:
    now = timezone.now()
    if credential.last_used_at is None or now - credential.last_used_at >= LAST_USED_INTERVAL:
        credential.last_used_at = now
        credential.save(update_fields=["last_used_at"])


class ApiKeyAuthentication(authentication.BaseAuthentication):
    """Authenticate bearer API keys and set the active tenant."""

    keyword = "Bearer"

    def authenticate(self, request: Request) -> Optional[tuple[object, ApiKey]]:
        # Agent tool calls are dispatched in-process by the MCP endpoint, which
        # pins the grant's backing key on the Django request. No header or
        # cookie can set this attribute.
        agent_key_id = getattr(getattr(request, "_request", request), "modelanvil_agent_key_id", None)
        if agent_key_id is not None:
            key = ApiKey.objects.filter(pk=agent_key_id).first()
            if key is None:
                raise exceptions.AuthenticationFailed("Agent connection is no longer available.")
            return self._authenticate_key(request, key, cookie=None)
        auth = authentication.get_authorization_header(request)
        try:
            browser_key = "" if auth else browser_keys.chosen(request)
        except browser_keys.NotConnected:
            raise exceptions.AuthenticationFailed("This workspace is no longer connected in this browser.") from None
        cookie = None if auth or browser_key else request.COOKIES.get("modelanvil_session")
        if browser_key:
            # The key a person connected in this browser. It keeps its own role and project, as in a header.
            authentication.SessionAuthentication().enforce_csrf(request)
            auth = f"Bearer {browser_key}".encode()
        elif cookie:
            authentication.SessionAuthentication().enforce_csrf(request)
            auth = f"Bearer {cookie}".encode()
            request.modelanvil_cookie_auth = True
        if not auth:
            return None
        try:
            parts = auth.split()
        except Exception:  # noqa: BLE001
            return None
        if len(parts) != 2 or parts[0].lower() != self.keyword.lower().encode():
            return None
        token = parts[1].decode()
        if token.startswith("mkw_"):
            return self._authenticate_worker_token(request, token)
        if not token.startswith("mkv_"):
            return None

        digest = hash_api_key(token)
        key = ApiKey.objects.filter(secret_hash=digest).first()
        if key is None:
            raise exceptions.AuthenticationFailed("Invalid API key.")
        return self._authenticate_key(request, key, cookie=cookie)

    def _authenticate_key(self, request: Request, key: ApiKey, *, cookie) -> tuple[object, ApiKey]:
        if not key.is_active or key.is_expired():
            raise exceptions.AuthenticationFailed("API key is inactive or expired.")

        # Resolve the active tenant from the key's tenant.
        tenant = key.tenant
        if not tenant.is_active():
            raise exceptions.AuthenticationFailed("Tenant is not active.")

        if cookie or key.created_by_id:
            from modelanvil.identity.models import Membership
            membership = Membership.objects.filter(tenant=tenant, user=key.created_by, user__is_active=True).first()
            if membership is None:
                raise exceptions.AuthenticationFailed("Workspace access is no longer available.")
            if cookie or not role_at_least(membership.role, key.role):
                key.role = membership.role

        # Resolve project scope from key or request header
        project_id = key.project_id
        header_project = request.headers.get("X-Project-ID") or request.headers.get("X-Project")
        if header_project:
            try:
                parsed_project_id = uuid.UUID(str(header_project).strip())
                if project_id and project_id != parsed_project_id:
                    raise exceptions.AuthenticationFailed("Key is restricted to a different project.")
                from modelanvil.identity.models import Project
                # all_objects: the active tenant is not set to this key's tenant yet.
                if not Project.all_objects.filter(tenant_id=tenant.tenant_id, id=parsed_project_id).exists():
                    raise exceptions.AuthenticationFailed("Project not found in active tenant.")
                project_id = parsed_project_id
            except (ValueError, TypeError):
                raise exceptions.AuthenticationFailed("Invalid X-Project-ID header.") from None

        set_active_tenant(tenant.tenant_id)
        if project_id:
            set_active_project(project_id)
        else:
            set_active_project(None)

        request.modelanvil_tenant = tenant.tenant_id  # type: ignore[attr-defined]
        request.modelanvil_project_id = project_id  # type: ignore[attr-defined]
        request.modelanvil_actor_id = key.id  # type: ignore[attr-defined]
        request.modelanvil_actor_kind = "api_key"  # type: ignore[attr-defined]
        set_active_actor(ActiveActor("api_key", key.id, signed_in=bool(cookie)))
        request.modelanvil_role = key.role  # type: ignore[attr-defined]

        touch_last_used(key)

        # DRF's IsAuthenticated permission checks request.user.is_authenticated.
        # API keys are the authenticated principal, so mark the instance for
        # the lifetime of this request.
        key.is_authenticated = True
        return (key, key)

    @staticmethod
    def _authenticate_worker_token(request: Request, token: str):
        """Resolve a revocable token to exactly one registered worker."""
        try:
            route_name = resolve(request.path_info).url_name
        except Resolver404 as exc:
            raise exceptions.AuthenticationFailed("Worker credentials cannot access this endpoint.") from exc
        if route_name not in {"worker-claim", "worker-heartbeat", "worker-result", "worker-artifact-download",
                              "worker-artifact-grant-discover"}:
            raise exceptions.AuthenticationFailed("Worker credentials cannot access this endpoint.")

        from modelanvil.jobs.models import WorkerCredential

        credential = WorkerCredential.all_objects.select_related("worker").filter(
            secret_hash=hash_api_key(token),
            revoked_at__isnull=True,
        ).first()
        if credential is None or credential.expires_at <= timezone.now():
            raise exceptions.AuthenticationFailed("Worker credential is invalid, revoked, or expired.")
        tenant = Tenant.objects.filter(tenant_id=credential.tenant_id).first()
        if tenant is None or not tenant.is_active():
            raise exceptions.AuthenticationFailed("Tenant is not active.")
        if credential.worker.tenant_id != credential.tenant_id:
            raise exceptions.AuthenticationFailed("Worker credential scope is invalid.")

        set_active_tenant(tenant.tenant_id)
        set_active_project(None)
        request.modelanvil_tenant = tenant.tenant_id  # type: ignore[attr-defined]
        request.modelanvil_project_id = None  # type: ignore[attr-defined]
        request.modelanvil_actor_id = credential.id  # type: ignore[attr-defined]
        request.modelanvil_actor_kind = "worker_credential"  # type: ignore[attr-defined]
        set_active_actor(ActiveActor("worker", credential.id))
        request.modelanvil_role = Role.WORKER  # type: ignore[attr-defined]
        request.modelanvil_worker_id = credential.worker_id  # type: ignore[attr-defined]

        touch_last_used(credential)
        credential.worker.is_authenticated = True
        return (credential.worker, credential)

    def authenticate_header(self, request: Request) -> str:
        return self.keyword


class TenantRBAC(permissions.BasePermission):
    """Enforce a minimum role for the active tenant.

    Views declare the required role by setting ``required_role`` (a
    :class:`Role` value). The active tenant/role come from the
    authenticated principal set by :class:`ApiKeyAuthentication`.
    """

    message = "Insufficient role for this action."

    def has_permission(self, request: Request, view: object) -> bool:
        required = getattr(view, "required_role", None)
        if required is None:
            return True
        role = getattr(request, "modelanvil_role", None)
        # Remembered so a change to another project's granted resource made
        # later in this request is checked against the grant's role too.
        raw = getattr(request, "_request", request)
        try:
            raw.modelanvil_required_role = required
        except AttributeError:
            pass
        return role_at_least(role, required)

    def has_object_permission(self, request: Request, view: object, obj: object) -> bool:
        if request.method in permissions.SAFE_METHODS:
            return True
        required = getattr(view, "required_role", None)
        if required is None or not hasattr(obj, "_meta"):
            return True
        grant_role = grant_role_for(obj)
        if grant_role is None:
            return True
        if not role_at_least(grant_role, required):
            raise grant_denied(grant_role, required)
        return True
