"""The MCP endpoint (Streamable HTTP, JSON responses).

Speaks the stateless 2026-07-28 revision (``server/discover``, per-request
``_meta``, header validation) and the earlier initialize-based revisions
(2025-03-26 through 2025-11-25) so current agents connect either way. No
sessions are minted; every request is authenticated on its own.
"""
from __future__ import annotations

import base64
import json
import logging
from urllib.parse import urlsplit

import jsonschema
from django.conf import settings
from django.db.models import F
from django.http import HttpResponse, JsonResponse
from django.utils import timezone
from django.views.decorators.csrf import csrf_exempt

from modelanvil.agent_access import oauth, scopes as scope_catalog
from modelanvil.agent_access.dispatch import Dispatcher
from modelanvil.agent_access.tools import BY_NAME, INSTRUCTIONS, TOOLS, Context, ToolError
from modelanvil.build_info import build_info
from modelanvil.core.tenancy import reset_context

log = logging.getLogger(__name__)

MODERN = "2026-07-28"
LEGACY = ("2025-11-25", "2025-06-18", "2025-03-26")
SUPPORTED = (MODERN, *LEGACY)
HEADER_MISMATCH, MISSING_CAPABILITY, UNSUPPORTED_VERSION = -32020, -32021, -32022
MAX_BODY = 6 * 1024 * 1024


def server_info() -> dict:
    return {"name": "modelanvil", "title": "ModelAnvil", "version": build_info().get("version") or "dev"}


# ---------------------------------------------------------------------------
# Authentication
# ---------------------------------------------------------------------------
class Principal:
    def __init__(self, *, grant=None, key=None, authorization=None, scopes=(), project_id=None, tenant_id=None):
        self.grant, self.key, self.authorization = grant, key, authorization
        self.scopes, self.project_id, self.tenant_id = list(scopes), project_id, tenant_id


def authenticate(request) -> Principal | None:
    header = request.headers.get("Authorization", "")
    scheme, _, value = header.partition(" ")
    if scheme.lower() != "bearer" or not value.strip():
        return None
    value = value.strip()
    if value.startswith("mka_"):
        grant = oauth.authenticate_access(value, request)
        if grant is None:
            return None
        return Principal(grant=grant, scopes=oauth.effective_scopes(grant), project_id=grant.project_id, tenant_id=grant.tenant_id)
    if value.startswith("mkv_"):
        # API keys work too (for agents without OAuth): every scope, still capped by the key's role.
        from rest_framework.exceptions import AuthenticationFailed
        from rest_framework.request import Request
        from modelanvil.identity.auth import ApiKeyAuthentication
        try:
            result = ApiKeyAuthentication().authenticate(Request(request))
        except AuthenticationFailed:
            return None
        if result is None:
            return None
        key = result[1]
        role = getattr(request, "modelanvil_role", None) or key.role
        return Principal(key=key, authorization=f"Bearer {value}", scopes=scope_catalog.allowed_by_role(scope_catalog.ALL, role),
                         project_id=key.project_id, tenant_id=key.tenant_id)
    return None


def challenge(request, *, error: str | None = None, scope: str | None = None) -> str:
    parts = [f'resource_metadata="{oauth.base_url(request)}/.well-known/oauth-protected-resource/mcp"']
    if error:
        parts.append(f'error="{error}"')
    parts.append(f'scope="{scope or " ".join(scope_catalog.ALL)}"')
    return "Bearer " + ", ".join(parts)


def origin_allowed(request) -> bool:
    origin = request.headers.get("Origin")
    if not origin:
        return True
    allowed = {oauth.base_url(request).rstrip("/"), *getattr(settings, "CORS_ALLOWED_ORIGINS", []),
               *getattr(settings, "MODELANVIL_MCP_ALLOWED_ORIGINS", [])}
    return origin.rstrip("/") in allowed or (settings.DEBUG and urlsplit(origin).hostname in ("localhost", "127.0.0.1"))


# ---------------------------------------------------------------------------
# JSON-RPC helpers
# ---------------------------------------------------------------------------
def rpc_error(message_id, code: int, message: str, *, status: int = 200, data=None, headers=None) -> JsonResponse:
    error = {"code": code, "message": message}
    if data is not None:
        error["data"] = data
    body = {"jsonrpc": "2.0", "error": error}
    if message_id is not None:
        body["id"] = message_id
    response = JsonResponse(body, status=status)
    for name, value in (headers or {}).items():
        response[name] = value
    return response


def rpc_result(message_id, result: dict, version: str) -> JsonResponse:
    if version == MODERN:
        result = {"resultType": "complete", **result}
        result.setdefault("_meta", {})["io.modelcontextprotocol/serverInfo"] = server_info()
    return JsonResponse({"jsonrpc": "2.0", "id": message_id, "result": result})


def decode_header(value: str) -> str:
    if value.startswith("=?base64?") and value.endswith("?="):
        try:
            return base64.b64decode(value[9:-2]).decode()
        except (ValueError, UnicodeDecodeError):
            return "\x00invalid"
    return value


def visible_tools(principal: Principal):
    return [item for item in TOOLS if item.scope in principal.scopes]


# ---------------------------------------------------------------------------
# Endpoint
# ---------------------------------------------------------------------------
@csrf_exempt
def endpoint(request):
    if request.method == "OPTIONS":
        return HttpResponse(status=204)
    if not origin_allowed(request):
        return rpc_error(None, -32600, "Origin not allowed.", status=403)
    if request.method != "POST":
        response = HttpResponse(status=405)
        response["Allow"] = "POST"
        return response
    principal = authenticate(request)
    if principal is None:
        response = JsonResponse({"error": "invalid_token", "error_description": "Sign in to ModelAnvil to use its tools."}, status=401)
        response["WWW-Authenticate"] = challenge(request, error="invalid_token" if request.headers.get("Authorization") else None)
        return response
    try:
        return handle(request, principal)
    finally:
        reset_context()


def handle(request, principal: Principal):
    if len(request.body) > MAX_BODY:
        return rpc_error(None, -32600, "Request too large.", status=413)
    try:
        message = json.loads(request.body or b"null")
    except ValueError:
        return rpc_error(None, -32700, "Parse error.", status=400)
    if isinstance(message, list):
        return rpc_error(None, -32600, "Batched requests are not supported.", status=400)
    if not isinstance(message, dict) or message.get("jsonrpc") != "2.0" or not isinstance(message.get("method"), str):
        if isinstance(message, dict) and ("result" in message or "error" in message):
            return HttpResponse(status=202)  # a client response to nothing we asked; accept and ignore
        return rpc_error(None, -32600, "Invalid request.", status=400)
    method, message_id = message["method"], message.get("id")
    params = message.get("params") if isinstance(message.get("params"), dict) else {}
    if "id" not in message:
        return HttpResponse(status=202)  # notifications (initialized, cancelled, …) need no answer
    if method == "initialize":
        requested = params.get("protocolVersion")
        version = requested if requested in LEGACY else LEGACY[0]
        return rpc_result(message_id, {"protocolVersion": version, "capabilities": {"tools": {"listChanged": False}},
                                       "serverInfo": server_info(), "instructions": INSTRUCTIONS}, version)

    meta = params.get("_meta") if isinstance(params.get("_meta"), dict) else {}
    header_version = request.headers.get("MCP-Protocol-Version")
    body_version = meta.get("io.modelcontextprotocol/protocolVersion")
    version = header_version or body_version or "2025-03-26"
    if version not in SUPPORTED:
        return rpc_error(message_id, UNSUPPORTED_VERSION, "Unsupported protocol version.", status=400,
                         data={"supported": list(SUPPORTED), "requested": version})
    if version == MODERN:
        mismatch = validate_headers(request, method, params, header_version, body_version)
        if mismatch:
            return rpc_error(message_id, HEADER_MISMATCH, mismatch, status=400)

    if method == "server/discover":
        return rpc_result(message_id, {"supportedVersions": list(SUPPORTED), "capabilities": {"tools": {}},
                                       "instructions": INSTRUCTIONS, "ttlMs": 300000, "cacheScope": "private"}, version)
    if method == "ping" and version != MODERN:
        return rpc_result(message_id, {}, version)
    if method == "tools/list":
        result = {"tools": [item.definition() for item in visible_tools(principal)]}
        if version == MODERN:
            result.update(ttlMs=60000, cacheScope="private")
        return rpc_result(message_id, result, version)
    if method == "tools/call":
        return call_tool(request, principal, message_id, params, version)
    if method in ("resources/list", "prompts/list") and version != MODERN:
        return rpc_result(message_id, {method.split("/")[0]: []}, version)
    return rpc_error(message_id, -32601, f"Method not found: {method}", status=404 if version == MODERN else 200)


def validate_headers(request, method, params, header_version, body_version) -> str | None:
    if not header_version:
        return "Header mismatch: MCP-Protocol-Version header is required."
    if body_version and body_version != header_version:
        return "Header mismatch: MCP-Protocol-Version does not match _meta protocolVersion."
    sent_method = request.headers.get("Mcp-Method")
    if sent_method is None:
        return "Header mismatch: Mcp-Method header is required."
    if sent_method != method:
        return f"Header mismatch: Mcp-Method header value '{sent_method[:80]}' does not match body value '{method[:80]}'"
    if method in ("tools/call", "resources/read", "prompts/get"):
        expected = params.get("name") if method != "resources/read" else params.get("uri")
        sent = request.headers.get("Mcp-Name")
        if sent is None:
            return "Header mismatch: Mcp-Name header is required."
        if decode_header(sent) != expected:
            return "Header mismatch: Mcp-Name header does not match the request body."
    return None


def call_tool(request, principal: Principal, message_id, params: dict, version: str):
    name = params.get("name")
    item = BY_NAME.get(name) if isinstance(name, str) else None
    if item is None:
        return rpc_error(message_id, -32602, f"Unknown tool: {name}")
    if item.scope not in principal.scopes:
        return rpc_error(message_id, -32001, f"This connection does not allow '{item.scope}'. Reconnect and grant it.",
                         status=403, data={"required_scope": item.scope},
                         headers={"WWW-Authenticate": challenge(request, error="insufficient_scope",
                                                                scope=" ".join(sorted({*principal.scopes, item.scope})))})
    arguments = params.get("arguments") or {}
    try:
        jsonschema.validate(arguments, item.input_schema())
    except jsonschema.ValidationError as exc:
        return rpc_error(message_id, -32602, f"Invalid arguments for {name}: {exc.message}")
    project = arguments.get("project_id")
    if principal.project_id and project and str(project) != str(principal.project_id):
        return tool_result(message_id, version, error="This connection is limited to another project.")
    dispatcher = Dispatcher(request, agent_key_id=principal.grant.api_key_id if principal.grant else None,
                            authorization=principal.authorization, project_id=project or principal.project_id)
    ctx = Context(dispatcher=dispatcher, project_id=str(project or principal.project_id or "") or None,
                  scopes=tuple(principal.scopes))
    args = {key: value for key, value in arguments.items() if key != "project_id"}
    try:
        data = item.handler(ctx, args)
        error = None
    except ToolError as exc:
        data, error = exc.details, exc.message
    record_use(principal, item, error)
    return tool_result(message_id, version, data=data, error=error)


def tool_result(message_id, version, *, data=None, error=None):
    if error:
        text = error + (("\n" + json.dumps(data, default=str)[:4000]) if data else "")
        result = {"content": [{"type": "text", "text": text}], "isError": True}
    else:
        structured = data if isinstance(data, dict) else {"result": data}
        result = {"content": [{"type": "text", "text": json.dumps(structured, default=str)}], "structuredContent": structured,
                  "isError": False}
    return rpc_result(message_id, result, version)


def record_use(principal: Principal, item, error):
    if principal.grant is None:
        return
    from modelanvil.agent_access.models import AgentGrant
    AgentGrant.objects.filter(pk=principal.grant.pk).update(call_count=F("call_count") + 1, last_used_at=timezone.now())
    if not item.read_only:
        from modelanvil.core.models import record_audit
        record_audit("agent.tool_call", "agent_grant", principal.grant.pk, actor_id=principal.grant.api_key_id,
                     actor_kind="api_key", tenant_id=principal.grant.tenant_id,
                     input_snapshot={"tool": item.name, "ok": error is None, **({"error": error[:300]} if error else {})},
                     result="ok" if error is None else "error")
