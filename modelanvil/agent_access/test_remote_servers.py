"""Connecting remote MCP servers: sign-in, sealed tokens, refresh, revoke, network rules and chat use."""
from __future__ import annotations

import base64
import hashlib
import json
import threading
from datetime import timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

from django.test import TestCase, override_settings
from django.utils import timezone

from modelanvil.agent_access import remote, safe_http, secret_box
from modelanvil.agent_access.models import RemoteMcpServer
from modelanvil.core.models import ProjectPrivacyPolicy
from modelanvil.core.tenancy import reset_context
from modelanvil.identity.models import ApiKey, Membership, Project, Role, Team, Tenant, User, generate_api_key
from modelanvil.runners import mcp_connections as mcp

TOOLS = [
    {"name": "search_issues", "title": "Search issues", "description": "Find issues.", "annotations": {"readOnlyHint": True},
     "inputSchema": {"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"], "additionalProperties": False}},
    {"name": "create_issue", "description": "Open an issue.", "annotations": {"readOnlyHint": False, "destructiveHint": False},
     "inputSchema": {"type": "object", "properties": {"title": {"type": "string"}}, "required": ["title"], "additionalProperties": False}},
]


class FakeServer:
    """A remote MCP server with its own OAuth sign-in server, on loopback."""

    def __init__(self, *, oauth=True, header=None):
        self.oauth = oauth
        self.header = header  # (name, value) the MCP endpoint expects instead of OAuth
        self.codes = {}
        self.access = set()
        self.refresh = {}
        self.revoked = []
        self.registrations = []
        self.token_requests = []
        self.calls = []
        self.fail_refresh = False
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, status, body=None, headers=None):
                raw = json.dumps(body).encode() if body is not None else b""
                self.send_response(status)
                for key, value in (headers or {}).items():
                    self.send_header(key, value)
                if body is not None:
                    self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _body(self):
                return self.rfile.read(int(self.headers.get("Content-Length") or 0))

            def do_GET(self):
                if self.path == "/.well-known/oauth-protected-resource/mcp":
                    return self._send(200, {"resource": server.url + "/mcp", "authorization_servers": [server.url + "/auth"],
                                            "scopes_supported": ["issues:read", "issues:write"]})
                if self.path == "/.well-known/oauth-authorization-server/auth":
                    return self._send(200, {"issuer": server.url + "/auth", "authorization_endpoint": server.url + "/auth/authorize",
                                            "token_endpoint": server.url + "/auth/token", "registration_endpoint": server.url + "/auth/register",
                                            "revocation_endpoint": server.url + "/auth/revoke", "code_challenge_methods_supported": ["S256"],
                                            "authorization_response_iss_parameter_supported": True})
                return self._send(404, {"error": "not_found"})

            def do_POST(self):
                body = self._body()
                if self.path == "/auth/register":
                    data = json.loads(body)
                    server.registrations.append(data)
                    return self._send(201, {"client_id": "client-123", **data})
                if self.path == "/auth/token":
                    form = {k: v[0] for k, v in parse_qs(body.decode()).items()}
                    server.token_requests.append(form)
                    if form.get("grant_type") == "authorization_code":
                        expected = server.codes.pop(form.get("code"), None)
                        challenge = base64.urlsafe_b64encode(hashlib.sha256(form.get("code_verifier", "").encode()).digest()).rstrip(b"=").decode()
                        if not expected or expected != challenge or form.get("resource") != server.url + "/mcp":
                            return self._send(400, {"error": "invalid_grant"})
                        return self._send(200, server.issue())
                    if form.get("grant_type") == "refresh_token":
                        if server.fail_refresh or form.get("refresh_token") not in server.refresh:
                            return self._send(400, {"error": "invalid_grant"})
                        server.refresh.pop(form["refresh_token"])
                        return self._send(200, server.issue())
                    return self._send(400, {"error": "unsupported_grant_type"})
                if self.path == "/auth/revoke":
                    form = {k: v[0] for k, v in parse_qs(body.decode()).items()}
                    server.revoked.append(form.get("token"))
                    return self._send(200, {})
                if self.path == "/mcp":
                    return self._mcp(json.loads(body))
                return self._send(404, {"error": "not_found"})

            def _mcp(self, message):
                if server.header:
                    if self.headers.get(server.header[0]) != server.header[1]:
                        return self._send(401, {"error": "unauthorized"})
                elif server.oauth:
                    token = (self.headers.get("Authorization") or "").removeprefix("Bearer ")
                    if token not in server.access:
                        return self._send(401, {"error": "unauthorized"}, {
                            "WWW-Authenticate": f'Bearer resource_metadata="{server.url}/.well-known/oauth-protected-resource/mcp", scope="issues:read"'})
                if "id" not in message:
                    return self._send(202)
                method = message["method"]
                if method == "initialize":
                    result = {"protocolVersion": "2025-06-18", "capabilities": {"tools": {}}, "serverInfo": {"name": "Issue tracker", "version": "2"}}
                elif method == "tools/list":
                    result = {"tools": TOOLS}
                elif method == "tools/call":
                    server.calls.append(message["params"])
                    result = {"content": [{"type": "text", "text": "ok"}], "structuredContent": {"done": message["params"]["name"]}}
                else:
                    return self._send(200, {"jsonrpc": "2.0", "id": message["id"], "error": {"code": -32601, "message": "no"}})
                return self._send(200, {"jsonrpc": "2.0", "id": message["id"], "result": result})

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def issue(self):
        access, refresh = f"at-{len(self.access)}-secret", f"rt-{len(self.refresh) + len(self.access)}-secret"
        self.access.add(access)
        self.refresh[refresh] = True
        return {"access_token": access, "refresh_token": refresh, "token_type": "Bearer", "expires_in": 3600}

    def approve(self, authorize_url):
        """Play the person signing in: return the callback query the browser would bring back."""
        params = {k: v[0] for k, v in parse_qs(urlsplit(authorize_url).query).items()}
        code = f"code-{len(self.codes)}"
        self.codes[code] = params["code_challenge"]
        return {"code": code, "state": params["state"], "iss": self.url + "/auth"}

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


@override_settings(DEBUG=True, MODELANVIL_PUBLIC_URL="http://localhost:8000")
class RemoteServerTests(TestCase):
    def setUp(self):
        self.addCleanup(reset_context)
        self.tenant = Tenant.objects.create(slug="acme", name="Acme")
        team = Team.objects.create(tenant_id=self.tenant.pk, slug="team", name="Team")
        self.project = Project.objects.create(tenant_id=self.tenant.pk, team=team, slug="one", name="One")
        self.user = User.objects.create_user("dana@example.com", "pw-12345678")
        Membership.objects.create(tenant=self.tenant, user=self.user, role=Role.ADMIN)
        self.secret = self.key_for(Role.ADMIN)
        self.fake = FakeServer()
        self.addCleanup(self.fake.close)

    def key_for(self, role):
        secret, hashed = generate_api_key()
        ApiKey.objects.create(tenant=self.tenant, name="session", role=role, secret_hash=hashed, created_by=self.user)
        return secret

    def api(self, method, path, body=None, secret=None):
        return getattr(self.client, method)(f"/api/v1/agent-access/{path}", json.dumps(body) if body is not None else None,
                                            content_type="application/json", HTTP_AUTHORIZATION=f"Bearer {secret or self.secret}",
                                            HTTP_X_PROJECT_ID=str(self.project.pk))

    def connect(self):
        response = self.api("post", "servers/", {"name": "Issues", "endpoint": self.fake.url + "/mcp/"})
        self.assertEqual(response.status_code, 201, response.content)
        query = self.fake.approve(response.json()["authorize_url"])
        callback = self.client.get("/oauth/mcp-callback", query)
        self.assertEqual(callback.status_code, 302)
        return response, callback

    def test_sign_in_registers_uses_pkce_and_seals_tokens(self):
        response, callback = self.connect()
        authorize = parse_qs(urlsplit(response.json()["authorize_url"]).query)
        self.assertEqual(authorize["code_challenge_method"], ["S256"])
        self.assertEqual(authorize["resource"], [self.fake.url + "/mcp"])
        self.assertEqual(authorize["client_id"], ["client-123"])
        self.assertEqual(authorize["scope"], ["issues:read"])
        self.assertEqual(self.fake.registrations[0]["redirect_uris"], ["http://localhost:8000/oauth/mcp-callback"])
        self.assertEqual(self.fake.registrations[0]["token_endpoint_auth_method"], "none")
        row = RemoteMcpServer.objects.get()
        self.assertIn(f"connected={row.pk}", callback["Location"])
        self.assertEqual(row.status, "connected")
        self.assertEqual(row.endpoint, self.fake.url + "/mcp")
        self.assertEqual(row.allowed_tools, ["search_issues"])  # read-only tools are pre-selected; write tools are opt-in
        self.assertEqual(row.server_info["protocol_version"], "2025-06-18")
        self.assertNotIn("at-0-secret", row.sealed)
        self.assertEqual(secret_box.unseal(row.sealed)["access_token"], "at-0-secret")
        self.assertEqual(row.pending_state, "")
        listing = self.api("get", "servers/").json()
        self.assertNotIn("secret", json.dumps(listing).replace("client_secret", ""))
        self.assertEqual(listing["results"][0]["tools"][1]["name"], "search_issues")
        policy = ProjectPrivacyPolicy.all_objects.get(project=self.project)
        self.assertIn(str(row.pk), policy.mcp_targets)

    def test_an_offline_project_never_contacts_its_connected_servers(self):
        self.connect()
        row = RemoteMcpServer.objects.get()
        ProjectPrivacyPolicy.all_objects.filter(project=self.project).update(offline=True)
        with patch("socket.create_connection") as connection:
            response = self.api("post", "servers/", {"name": "Other", "endpoint": self.fake.url + "/mcp"})
            self.assertEqual(response.status_code, 400, response.content)
            self.assertIn("offline", response.content.decode())
            with self.assertRaisesRegex(remote.ConnectError, "offline"):
                remote.refresh_tools(row)
            RemoteMcpServer.objects.filter(pk=row.pk).update(token_expires_at=timezone.now() - timedelta(minutes=5))
            with self.assertRaisesRegex(remote.ConnectError, "offline"):
                remote.refresh(row)
            row.refresh_from_db()
            self.assertEqual(row.status, "connected")  # being offline is not a fault of the server
            remote.disconnect(row)
            connection.assert_not_called()
        self.assertFalse(RemoteMcpServer.objects.exists())

    def test_state_is_single_use_and_checked(self):
        response = self.api("post", "servers/", {"endpoint": self.fake.url + "/mcp"})
        query = self.fake.approve(response.json()["authorize_url"])
        bad = self.client.get("/oauth/mcp-callback", {**query, "iss": "https://elsewhere.example"})
        self.assertIn("error=", bad["Location"])
        self.assertEqual(RemoteMcpServer.objects.get().status, "error")
        again = self.client.get("/oauth/mcp-callback", query)
        self.assertIn("expired", again["Location"])
        unknown = self.client.get("/oauth/mcp-callback", {"state": "nope", "code": "x"})
        self.assertIn("error=", unknown["Location"])

    def test_access_token_refreshes_before_expiry_and_failed_refresh_needs_sign_in(self):
        self.connect()
        row = RemoteMcpServer.objects.get()
        row.token_expires_at = timezone.now() + timedelta(seconds=30)
        row.save(update_fields=["token_expires_at"])
        token = remote.credential(row)
        self.assertNotEqual(token, "at-0-secret")
        self.assertEqual(self.fake.token_requests[-1]["grant_type"], "refresh_token")
        self.assertEqual(self.fake.token_requests[-1]["resource"], self.fake.url + "/mcp")
        row.refresh_from_db()
        epoch = row.credential_epoch
        self.assertEqual(secret_box.unseal(row.sealed)["access_token"], token)
        row.token_expires_at = timezone.now() - timedelta(seconds=1)
        row.save(update_fields=["token_expires_at"])
        self.fake.fail_refresh = True
        with self.assertRaises(remote.ConnectError):
            remote.credential(row)
        row.refresh_from_db()
        self.assertEqual(row.status, "needs_sign_in")
        self.assertEqual(row.credential_epoch, epoch)
        self.assertFalse(mcp.configured(self.tenant.pk, self.project.pk)[str(row.pk)]["available"])
        again = self.api("post", f"servers/{row.pk}/sign-in/")
        self.assertIn("code_challenge=", again.json()["authorize_url"])

    def test_chat_uses_allowed_tools_and_writes_need_approval(self):
        self.connect()
        row = RemoteMcpServer.objects.get()
        identifier = str(row.pk)
        listing = mcp.discover(identifier, self.tenant.pk, self.project.pk)
        self.assertEqual(set(listing["result"]["tools"]), {"search_issues"})
        result = mcp.call(identifier, self.tenant.pk, self.project.pk, name="search_issues", arguments={"q": "bug"},
                          catalog_digest=listing["result"]["catalog_digest"], configuration_signature=listing["configuration_signature"])
        self.assertEqual(result["result"]["structured_content"], {"done": "search_issues"})
        self.assertNotIn("at-0-secret", json.dumps(result))
        changed = self.api("patch", f"servers/{row.pk}/", {"allowed_tools": ["search_issues", "create_issue"]})
        self.assertEqual(changed.status_code, 200, changed.content)
        self.assertFalse(changed.json()["read_only"])
        with self.assertRaisesRegex(ValueError, "changed"):  # pinned chats stop when the tool list changes
            mcp.call(identifier, self.tenant.pk, self.project.pk, name="search_issues", arguments={"q": "bug"},
                     catalog_digest=listing["result"]["catalog_digest"], configuration_signature=listing["configuration_signature"])
        listing = mcp.discover(identifier, self.tenant.pk, self.project.pk)
        args = dict(name="create_issue", arguments={"title": "Hi"}, catalog_digest=listing["result"]["catalog_digest"],
                    configuration_signature=listing["configuration_signature"])
        with self.assertRaisesRegex(ValueError, "consequential"):
            mcp.call(identifier, self.tenant.pk, self.project.pk, **args)
        self.assertEqual(mcp.call(identifier, self.tenant.pk, self.project.pk, consequential_ok=True, **args)["result"]["is_error"], False)
        from modelanvil.runners import tool_jobs
        with self.assertRaisesRegex(ValueError, "Ask before each tool call"):
            tool_jobs.catalog(self.tenant.pk, self.project.pk, [identifier], False, approval="auto")
        offered = tool_jobs.catalog(self.tenant.pk, self.project.pk, [identifier], False, approval="ask")
        self.assertEqual({t["function"]["name"] for t in offered["tools"]}, {"search_issues", "create_issue"})
        too_many = self.api("patch", f"servers/{row.pk}/", {"allowed_tools": ["unknown_tool"]})
        self.assertEqual(too_many.status_code, 400)

    def test_disconnect_revokes_tokens_and_project_access(self):
        self.connect()
        row = RemoteMcpServer.objects.get()
        response = self.api("delete", f"servers/{row.pk}/")
        self.assertEqual(response.status_code, 204)
        self.assertEqual(set(self.fake.revoked), {"at-0-secret", "rt-0-secret"})
        self.assertFalse(RemoteMcpServer.objects.exists())
        self.assertNotIn(str(row.pk), ProjectPrivacyPolicy.all_objects.get(project=self.project).mcp_targets)

    def test_api_key_header_servers(self):
        header = FakeServer(oauth=False, header=("X-API-Key", "k-123"))
        self.addCleanup(header.close)
        wrong = self.api("post", "servers/", {"endpoint": header.url + "/mcp", "auth": "header", "header_name": "X-API-Key", "header_value": "nope"})
        self.assertEqual(wrong.status_code, 400)
        self.assertFalse(RemoteMcpServer.objects.filter(endpoint=header.url + "/mcp", status="connected").exists())
        RemoteMcpServer.objects.filter(endpoint=header.url + "/mcp").delete()
        ok = self.api("post", "servers/", {"endpoint": header.url + "/mcp", "auth": "header", "header_name": "X-API-Key", "header_value": "k-123"})
        self.assertEqual(ok.status_code, 201, ok.content)
        self.assertEqual(ok.json()["server"]["status"], "connected")
        self.assertEqual(ok.json()["authorize_url"], "")
        self.assertNotIn("k-123", json.dumps(ok.json()))
        refused = self.api("post", "servers/", {"endpoint": "https://example.com/mcp", "auth": "header", "header_name": "Cookie", "header_value": "x"})
        self.assertEqual(refused.status_code, 400)

    def test_only_admins_connect(self):
        engineer = self.key_for(Role.ENGINEER)
        response = self.api("post", "servers/", {"endpoint": self.fake.url + "/mcp"}, secret=engineer)
        self.assertEqual(response.status_code, 403)
        self.assertFalse(self.api("get", "servers/", secret=engineer).json()["can_manage"])

    def test_bad_endpoint_port_is_refused_with_a_message(self):
        for endpoint in ("https://example.com:99999/mcp", "https://example.com:abc/mcp"):
            with self.subTest(endpoint=endpoint):
                response = self.api("post", "servers/", {"endpoint": endpoint})
                self.assertEqual(response.status_code, 400, response.content)
                self.assertIn("valid port", response.json()["error"]["message"])

    def test_client_metadata_document(self):
        document = self.client.get("/oauth/mcp-client.json").json()
        self.assertEqual(document["client_id"], "http://localhost:8000/oauth/mcp-client.json")
        self.assertEqual(document["redirect_uris"], ["http://localhost:8000/oauth/mcp-callback"])
        self.assertEqual(document["token_endpoint_auth_method"], "none")


class NetworkRuleTests(TestCase):
    @override_settings(DEBUG=False)
    def test_private_and_plain_http_addresses_are_refused(self):
        for url in ("http://example.com/mcp", "https://user:pw@example.com/mcp", "http://127.0.0.1:9/mcp"):
            with self.assertRaises(safe_http.RemoteError):
                safe_http.check(url)
        with patch("socket.getaddrinfo", return_value=[(2, 1, 6, "", ("10.0.0.5", 443))]):
            with self.assertRaisesRegex(safe_http.RemoteError, "private address"):
                safe_http.check("https://intranet.example/mcp")
            with override_settings(MODELANVIL_MCP_ALLOW_PRIVATE=True):
                self.assertEqual(safe_http.check("https://intranet.example/mcp").address, "10.0.0.5")
        with patch("socket.getaddrinfo", return_value=[(2, 1, 6, "", ("93.184.215.14", 443))]):
            self.assertEqual(safe_http.check("https://mcp.example.com/mcp").address, "93.184.215.14")
            with override_settings(MODELANVIL_MCP_CONNECT_ORIGINS=["https://approved.example"]):
                with self.assertRaisesRegex(safe_http.RemoteError, "allowed"):
                    safe_http.check("https://mcp.example.com/mcp")

    @override_settings(MODELANVIL_OFFLINE=True)
    def test_offline_installations_do_not_connect(self):
        with self.assertRaisesRegex(safe_http.RemoteError, "offline"):
            safe_http.check("https://mcp.example.com/mcp")

    def test_secret_box_round_trip_and_key_change(self):
        sealed = secret_box.seal({"access_token": "abc", "empty": ""})
        self.assertNotIn("abc", sealed)
        self.assertEqual(secret_box.unseal(sealed), {"access_token": "abc"})
        # A first key of its own keeps what the main secret sealed; with neither secret the value is unavailable.
        with override_settings(MODELANVIL_SECRETS_KEY="another-key"):
            self.assertEqual(secret_box.unseal(sealed), {"access_token": "abc"})
        with override_settings(MODELANVIL_SECRETS_KEY="another-key", SECRET_KEY="another-main-secret"):
            with self.assertRaises(secret_box.SecretUnavailable):
                secret_box.unseal(sealed)

    def test_a_bad_port_is_a_connection_error(self):
        for endpoint in ("https://example.com:99999/mcp", "https://example.com:abc/mcp"):
            with self.subTest(endpoint=endpoint):
                with self.assertRaises(remote.ConnectError):
                    remote.canonical_endpoint(endpoint)

    def test_challenge_parsing(self):
        parsed = remote._challenge('Bearer error="invalid_token", resource_metadata="https://a.example/.well-known/x", scope="a b"')
        self.assertEqual(parsed["resource_metadata"], "https://a.example/.well-known/x")
        self.assertEqual(parsed["scope"], "a b")
        self.assertEqual(remote._challenge("Basic realm=x"), {})
