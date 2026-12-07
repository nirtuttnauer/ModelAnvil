"""HTTP views: OAuth endpoints, discovery metadata, consent and connection management."""
from __future__ import annotations

import json

from django.http import HttpResponse, HttpResponseRedirect, JsonResponse
from django.utils.html import escape
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_http_methods
from rest_framework import permissions, serializers, status
from rest_framework.response import Response
from rest_framework.throttling import AnonRateThrottle
from rest_framework.views import APIView

from modelanvil.agent_access import oauth, scopes as scope_catalog
from modelanvil.agent_access.models import AgentGrant
from modelanvil.agent_access.tools import TOOLS
from modelanvil.core.models import AuditEvent, record_audit
from modelanvil.identity.auth import TenantRBAC
from modelanvil.identity.models import Project, Role, role_at_least


def _json(data, status_code=200, *, no_store=False):
    response = JsonResponse(data, status=status_code)
    if no_store:
        response["Cache-Control"] = "no-store"
        response["Pragma"] = "no-cache"
    return response


def _params(request) -> dict:
    if request.content_type == "application/json":
        try:
            data = json.loads(request.body or b"{}")
            return {k: str(v) for k, v in data.items()} if isinstance(data, dict) else {}
        except ValueError:
            return {}
    return {key: request.POST.get(key, "") for key in request.POST}


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------
def protected_resource(request):
    base = oauth.base_url(request)
    return _json({"resource": base + "/mcp", "authorization_servers": [base], "scopes_supported": list(scope_catalog.ALL),
                  "bearer_methods_supported": ["header"], "resource_name": "ModelAnvil",
                  "resource_documentation": base + "/#settings/agents"})


def authorization_server(request):
    base = oauth.base_url(request)
    return _json({
        "issuer": base,
        "authorization_endpoint": base + "/oauth/authorize",
        "token_endpoint": base + "/oauth/token",
        "registration_endpoint": base + "/oauth/register",
        "revocation_endpoint": base + "/oauth/revoke",
        "scopes_supported": list(scope_catalog.ALL),
        "response_types_supported": ["code"],
        "response_modes_supported": ["query"],
        "grant_types_supported": ["authorization_code", "refresh_token"],
        "code_challenge_methods_supported": ["S256"],
        "token_endpoint_auth_methods_supported": ["none"],
        "revocation_endpoint_auth_methods_supported": ["none"],
        "client_id_metadata_document_supported": True,
        "authorization_response_iss_parameter_supported": True,
    })


# ---------------------------------------------------------------------------
# OAuth endpoints
# ---------------------------------------------------------------------------
def _error_page(message: str, status_code: int = 400) -> HttpResponse:
    body = ("<!doctype html><meta charset=utf-8><meta name=viewport content='width=device-width'>"
            "<title>Connection problem · ModelAnvil</title>"
            "<body style=\"font:16px/1.5 system-ui,sans-serif;max-width:32rem;margin:15vh auto;padding:0 1.5rem;color:#1f2328\">"
            f"<h1 style='font-size:1.25rem'>This agent can't connect</h1><p>{escape(message)}</p>"
            "<p style='color:#57606a'>Start the connection again from your agent. Nothing was shared.</p></body>")
    return HttpResponse(body, status=status_code, content_type="text/html; charset=utf-8")


@require_http_methods(["GET"])
def authorize(request):
    try:
        item = oauth.start_authorization(request.GET, request)
    except oauth.RedirectError as exc:
        return HttpResponseRedirect(exc.location)
    except oauth.OAuthError as exc:
        return _error_page(exc.description)
    response = HttpResponseRedirect(f"/#authorize-agent?request={item.handle}")
    response["Cache-Control"] = "no-store"
    response["Referrer-Policy"] = "no-referrer"
    return response


class RegistrationThrottle(AnonRateThrottle):
    scope = "agent_registration"


@csrf_exempt
@require_http_methods(["POST", "OPTIONS"])
def register(request):
    if request.method == "OPTIONS":
        return HttpResponse(status=204)
    throttle = RegistrationThrottle()
    from rest_framework.request import Request
    if not throttle.allow_request(Request(request), None):
        return _json({"error": "slow_down", "error_description": "Too many registrations. Try again later."}, 429)
    try:
        data = json.loads(request.body or b"{}")
        client = oauth.register_client(data)
    except ValueError:
        return _json({"error": "invalid_client_metadata", "error_description": "Send JSON."}, 400)
    except oauth.OAuthError as exc:
        return _json(exc.body(), exc.status)
    return _json({"client_id": client.client_id, "client_id_issued_at": int(client.created_at.timestamp()),
                  "client_name": client.name, "redirect_uris": client.redirect_uris,
                  "grant_types": client.metadata.get("grant_types"), "response_types": ["code"],
                  "token_endpoint_auth_method": "none", "application_type": client.application_type}, 201, no_store=True)


@csrf_exempt
@require_http_methods(["POST", "OPTIONS"])
def token(request):
    if request.method == "OPTIONS":
        return HttpResponse(status=204)
    try:
        return _json(oauth.exchange(_params(request), request), no_store=True)
    except oauth.OAuthError as exc:
        return _json(exc.body(), exc.status, no_store=True)


@csrf_exempt
@require_http_methods(["POST", "OPTIONS"])
def revoke(request):
    if request.method == "OPTIONS":
        return HttpResponse(status=204)
    oauth.revoke_token(_params(request).get("token", ""))
    return HttpResponse(status=200)


# ---------------------------------------------------------------------------
# Consent (called by the web app, signed in)
# ---------------------------------------------------------------------------
def _scope_rows(names, role):
    allowed = set(scope_catalog.allowed_by_role(scope_catalog.ALL, role))
    return [{"name": s.name, "label": s.label, "description": s.description, "requested": s.name in names,
             "allowed": s.name in allowed, "role": s.role} for s in scope_catalog.SCOPES]


def _client_view(client, redirect_uri=""):
    from urllib.parse import urlsplit
    return {"name": client.name, "client_id": client.client_id, "verified_domain": urlsplit(client.client_id).hostname
            if client.kind == client.Kind.METADATA_DOCUMENT else None,
            "client_uri": client.client_uri, "redirect_host": urlsplit(redirect_uri).netloc or urlsplit(redirect_uri).scheme}


class _Signed(APIView):
    permission_classes = [permissions.IsAuthenticated, TenantRBAC]
    required_role = Role.VIEWER

    def handle_oauth(self, exc: oauth.OAuthError):
        return Response({"error": {"code": exc.error, "message": exc.description}}, status=exc.status)


class AuthorizationRequestView(_Signed):
    def get(self, request, handle):
        try:
            item = oauth.pending_request(handle)
        except oauth.OAuthError as exc:
            return self.handle_oauth(exc)
        who = oauth.approver(request)
        projects = Project.all_objects.filter(tenant_id=who["tenant_id"])
        if who["key_project_id"]:
            projects = projects.filter(pk=who["key_project_id"])
        return Response({
            "client": _client_view(item.client, item.redirect_uri),
            "scopes": _scope_rows(item.scopes, who["role"]),
            "projects": [{"id": str(p.pk), "name": p.name} for p in projects.order_by("name")],
            "any_project_allowed": not who["key_project_id"],
            "role": who["role"],
            "expires_at": item.expires_at,
        })


class AuthorizationDecisionView(_Signed):
    def post(self, request, handle, decision):
        try:
            item = oauth.pending_request(handle)
            if decision == "deny":
                return Response({"redirect_to": oauth.deny(item, request)})
            project_id = request.data.get("project_id") or None
            if project_id:
                project_id = serializers.UUIDField().run_validation(project_id)
            chosen = request.data.get("scopes")
            if not isinstance(chosen, list) or not all(isinstance(s, str) for s in chosen):
                raise serializers.ValidationError("Choose the permissions to grant.")
            return Response({"redirect_to": oauth.approve(item, oauth.approver(request), project_id, chosen, request)})
        except oauth.OAuthError as exc:
            return self.handle_oauth(exc)


# ---------------------------------------------------------------------------
# Connections (Settings → Agents)
# ---------------------------------------------------------------------------
def _grants_for(request):
    qs = AgentGrant.objects.select_related("client", "project", "user", "api_key").filter(tenant_id=request.modelanvil_tenant)
    key = request.auth
    if key.project_id:
        qs = qs.filter(project_id=key.project_id)
    if role_at_least(request.modelanvil_role, Role.ADMIN):
        return qs
    if key.created_by_id:
        return qs.filter(user_id=key.created_by_id)
    return qs.filter(approved_by_key=key.pk)


def _grant_view(grant: AgentGrant, request) -> dict:
    mine = bool(request.auth.created_by_id and grant.user_id == request.auth.created_by_id)
    return {"id": str(grant.pk), "client": _client_view(grant.client), "project": {"id": str(grant.project_id), "name": grant.project.name}
            if grant.project_id else None, "scopes": grant.scopes, "role": grant.role,
            "approved_by": (grant.user.name or grant.user.email) if grant.user_id else "API key",
            "mine": mine, "status": "revoked" if grant.revoked_at else "active", "call_count": grant.call_count,
            "last_used_at": grant.last_used_at, "created_at": grant.created_at, "revoked_at": grant.revoked_at}


class AgentAccessInfo(_Signed):
    def get(self, request):
        base = oauth.base_url(request)
        return Response({"mcp_url": base + "/mcp", "authorization_server": base,
                         "scopes": _scope_rows(scope_catalog.ALL, request.modelanvil_role),
                         "tools": [{"name": t.name, "title": t.title, "scope": t.scope, "description": t.description,
                                    "read_only": t.read_only, "destructive": t.destructive} for t in TOOLS]})


class GrantList(_Signed):
    def get(self, request):
        include_revoked = request.query_params.get("include_revoked") == "1"
        qs = _grants_for(request)
        if not include_revoked:
            qs = qs.filter(revoked_at__isnull=True)
        return Response({"results": [_grant_view(g, request) for g in qs[:200]]})


class GrantDetail(_Signed):
    def _grant(self, request, grant_id):
        return _grants_for(request).filter(pk=grant_id).first()

    def patch(self, request, grant_id):
        grant = self._grant(request, grant_id)
        if grant is None or grant.revoked_at:
            return Response({"error": {"code": "not_found", "message": "Connection not found."}}, status=404)
        chosen = request.data.get("scopes")
        if not isinstance(chosen, list) or not chosen or set(chosen) - set(grant.scopes):
            return Response({"error": {"code": "invalid", "message": "You can only remove permissions here. Reconnect the agent to add more."}}, status=400)
        grant.scopes = scope_catalog.normalize(chosen)
        grant.role = scope_catalog.cap_role(scope_catalog.required_role(grant.scopes), grant.role)
        grant.save(update_fields=["scopes", "role", "updated_at"])
        grant.api_key.role = grant.role
        grant.api_key.save(update_fields=["role"])
        record_audit("agent.update", "agent_grant", grant.pk, actor_id=request.modelanvil_actor_id, actor_kind="api_key",
                     input_snapshot={"scopes": grant.scopes, "role": grant.role})
        return Response(_grant_view(grant, request))

    def delete(self, request, grant_id):
        grant = self._grant(request, grant_id)
        if grant is None:
            return Response({"error": {"code": "not_found", "message": "Connection not found."}}, status=404)
        if not grant.revoked_at:
            grant.revoke()
            record_audit("agent.revoke", "agent_grant", grant.pk, actor_id=request.modelanvil_actor_id, actor_kind="api_key",
                         input_snapshot={"client": grant.client.name})
        return Response(status=status.HTTP_204_NO_CONTENT)


class GrantActivity(_Signed):
    def get(self, request, grant_id):
        grant = _grants_for(request).filter(pk=grant_id).first()
        if grant is None:
            return Response({"error": {"code": "not_found", "message": "Connection not found."}}, status=404)
        events = AuditEvent.all_objects.filter(tenant_id=grant.tenant_id, resource_type="agent_grant", resource_id=grant.pk)[:50]
        return Response({"results": [{"action": e.action, "tool": e.input_snapshot.get("tool"), "result": e.result,
                                      "error": e.input_snapshot.get("error"), "at": e.created_at} for e in events]})
