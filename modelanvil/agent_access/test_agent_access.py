"""Agents sign in with OAuth (PKCE) and drive ModelAnvil through MCP tools."""
import base64
import hashlib
import json
import secrets
from datetime import timedelta
from unittest import mock
from urllib.parse import parse_qs, urlsplit

from django.test import TestCase, override_settings
from django.utils import timezone

from modelanvil.agent_access import client_metadata
from modelanvil.agent_access.models import AgentClient, AgentGrant, AgentToken
from modelanvil.core.tenancy import reset_context
from modelanvil.identity.models import ApiKey, Membership, Project, Role, Team, Tenant, User, generate_api_key

HOST = "testserver"
RESOURCE = f"http://{HOST}/mcp"
REDIRECT = "http://127.0.0.1:33418/callback"


def pkce():
    verifier = secrets.token_urlsafe(48)
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
    return verifier, challenge


class AgentAccessTestCase(TestCase):
    def setUp(self):
        self.addCleanup(reset_context)
        self.tenant = Tenant.objects.create(slug="acme", name="Acme")
        team = Team.objects.create(tenant_id=self.tenant.pk, slug="team", name="Team")
        self.project = Project.objects.create(tenant_id=self.tenant.pk, team=team, slug="one", name="One")
        self.other_project = Project.objects.create(tenant_id=self.tenant.pk, team=team, slug="two", name="Two")
        self.user = User.objects.create_user("dana@example.com", "pw-12345678")
        Membership.objects.create(tenant=self.tenant, user=self.user, role=Role.MANAGER)
        self.secret = self.key_for(self.user, role=Role.MANAGER)

    def key_for(self, user, role=Role.MANAGER, project=None):
        secret, hashed = generate_api_key()
        ApiKey.objects.create(tenant=self.tenant, name="session", role=role, secret_hash=hashed, created_by=user, project=project)
        return secret

    def signed(self, secret=None):
        return {"HTTP_AUTHORIZATION": f"Bearer {secret or self.secret}"}

    def register(self, **extra):
        body = {"client_name": "Desk Agent", "redirect_uris": [REDIRECT], "application_type": "native", **extra}
        response = self.client.post("/oauth/register", json.dumps(body), content_type="application/json")
        self.assertEqual(response.status_code, 201, response.content)
        return response.json()["client_id"]

    def authorize(self, client_id, challenge, *, scope=None, state="xyz", redirect=REDIRECT, resource=RESOURCE):
        params = {"response_type": "code", "client_id": client_id, "redirect_uri": redirect, "state": state,
                  "code_challenge": challenge, "code_challenge_method": "S256", "resource": resource}
        if scope is not None:
            params["scope"] = scope
        return self.client.get("/oauth/authorize", params)

    def handle_from(self, response):
        self.assertEqual(response.status_code, 302, response.content)
        location = response["Location"]
        self.assertTrue(location.startswith("/#authorize-agent?request="), location)
        return location.split("request=")[1]

    def approve(self, handle, scopes, project=None, secret=None):
        return self.client.post(f"/api/v1/agent-access/requests/{handle}/approve/",
                                json.dumps({"scopes": scopes, "project_id": str(project.pk) if project else None}),
                                content_type="application/json", **self.signed(secret))

    def connect(self, scopes=("modelanvil:read",), project=None):
        client_id = self.register()
        verifier, challenge = pkce()
        handle = self.handle_from(self.authorize(client_id, challenge))
        approved = self.approve(handle, list(scopes), project or self.project)
        self.assertEqual(approved.status_code, 200, approved.content)
        query = parse_qs(urlsplit(approved.json()["redirect_to"]).query)
        tokens = self.client.post("/oauth/token", {"grant_type": "authorization_code", "code": query["code"][0],
                                                   "client_id": client_id, "redirect_uri": REDIRECT,
                                                   "code_verifier": verifier, "resource": RESOURCE})
        self.assertEqual(tokens.status_code, 200, tokens.content)
        return client_id, tokens.json()

    def rpc(self, token, method, params=None, *, version="2025-11-25", headers=None, message_id=1):
        body = {"jsonrpc": "2.0", "id": message_id, "method": method, "params": params or {}}
        extra = {"HTTP_AUTHORIZATION": f"Bearer {token}", "HTTP_MCP_PROTOCOL_VERSION": version,
                 "HTTP_ACCEPT": "application/json, text/event-stream"}
        if version == "2026-07-28":
            body["params"].setdefault("_meta", {})["io.modelcontextprotocol/protocolVersion"] = version
            extra["HTTP_MCP_METHOD"] = method
            if method == "tools/call":
                extra["HTTP_MCP_NAME"] = body["params"]["name"]
        extra.update(headers or {})
        return self.client.post("/mcp", json.dumps(body), content_type="application/json", **extra)


class DiscoveryTests(AgentAccessTestCase):
    def test_unauthenticated_mcp_points_to_metadata(self):
        response = self.client.post("/mcp", "{}", content_type="application/json")
        self.assertEqual(response.status_code, 401)
        self.assertIn('resource_metadata="http://testserver/.well-known/oauth-protected-resource/mcp"', response["WWW-Authenticate"])
        resource = self.client.get("/.well-known/oauth-protected-resource/mcp").json()
        self.assertEqual(resource["resource"], RESOURCE)
        server = self.client.get("/.well-known/oauth-authorization-server").json()
        self.assertEqual(server["issuer"], "http://testserver")
        self.assertEqual(server["code_challenge_methods_supported"], ["S256"])
        self.assertTrue(server["client_id_metadata_document_supported"])

    def test_get_is_not_allowed_and_foreign_origin_is_refused(self):
        self.assertEqual(self.client.get("/mcp", **self.signed()).status_code, 405)
        response = self.client.post("/mcp", "{}", content_type="application/json", HTTP_ORIGIN="https://evil.example", **self.signed())
        self.assertEqual(response.status_code, 403)


class OAuthFlowTests(AgentAccessTestCase):
    def test_full_flow_issues_tokens_bound_to_a_grant(self):
        _, tokens = self.connect(["modelanvil:read", "training:write"])
        self.assertTrue(tokens["access_token"].startswith("mka_"))
        self.assertEqual(tokens["scope"], "modelanvil:read training:write")
        grant = AgentGrant.objects.get()
        self.assertEqual((grant.role, grant.project_id, grant.user_id), (Role.ENGINEER, self.project.pk, self.user.pk))
        self.assertFalse(AgentToken.objects.filter(token_hash=tokens["access_token"]).exists())  # only hashes are stored

    def test_pkce_and_code_replay_are_enforced(self):
        client_id = self.register()
        verifier, challenge = pkce()
        handle = self.handle_from(self.authorize(client_id, challenge))
        code = parse_qs(urlsplit(self.approve(handle, ["modelanvil:read"], self.project).json()["redirect_to"]).query)["code"][0]
        bad = self.client.post("/oauth/token", {"grant_type": "authorization_code", "code": code, "client_id": client_id,
                                                "redirect_uri": REDIRECT, "code_verifier": "x" * 50})
        self.assertEqual(bad.json()["error"], "invalid_grant")
        # The failed attempt burned the code; a retry is a replay and revokes the connection.
        replay = self.client.post("/oauth/token", {"grant_type": "authorization_code", "code": code, "client_id": client_id,
                                                   "redirect_uri": REDIRECT, "code_verifier": verifier})
        self.assertEqual(replay.json()["error"], "invalid_grant")
        self.assertIsNotNone(AgentGrant.objects.get().revoked_at)

    def test_authorize_rejects_unknown_redirects_and_missing_pkce(self):
        client_id = self.register()
        _, challenge = pkce()
        page = self.authorize(client_id, challenge, redirect="https://attacker.example/cb")
        self.assertEqual(page.status_code, 400)
        self.assertIn(b"This agent can", page.content)
        response = self.client.get("/oauth/authorize", {"response_type": "code", "client_id": client_id, "redirect_uri": REDIRECT, "state": "s"})
        location = response["Location"]
        self.assertTrue(location.startswith(REDIRECT))
        self.assertEqual(parse_qs(urlsplit(location).query)["error"], ["invalid_request"])
        self.assertEqual(parse_qs(urlsplit(location).query)["iss"], ["http://testserver"])

    def test_loopback_redirect_may_change_port(self):
        client_id = self.register()
        _, challenge = pkce()
        self.handle_from(self.authorize(client_id, challenge, redirect="http://127.0.0.1:50123/callback"))

    def test_wrong_resource_is_refused(self):
        client_id = self.register()
        _, challenge = pkce()
        response = self.authorize(client_id, challenge, resource="https://elsewhere.example/mcp")
        self.assertEqual(parse_qs(urlsplit(response["Location"]).query)["error"], ["invalid_target"])

    def test_registration_validates_redirects(self):
        for uris in ([], ["javascript:alert(1)"], ["http://example.com/cb"], ["https://a.example/cb#frag"]):
            with self.subTest(uris=uris):
                response = self.client.post("/oauth/register", json.dumps({"redirect_uris": uris}), content_type="application/json")
                self.assertEqual(response.status_code, 400)
        self.register(redirect_uris=["cursor://anysphere.cursor-mcp/oauth/callback"])

    def test_refresh_rotates_and_reuse_ends_sessions(self):
        client_id, tokens = self.connect()
        first = self.client.post("/oauth/token", {"grant_type": "refresh_token", "refresh_token": tokens["refresh_token"], "client_id": client_id})
        self.assertEqual(first.status_code, 200, first.content)
        self.assertNotEqual(first.json()["refresh_token"], tokens["refresh_token"])
        reuse = self.client.post("/oauth/token", {"grant_type": "refresh_token", "refresh_token": tokens["refresh_token"], "client_id": client_id})
        self.assertEqual(reuse.json()["error"], "invalid_grant")
        self.assertEqual(self.rpc(first.json()["access_token"], "tools/list").status_code, 401)

    def test_revoke_endpoint_and_expiry(self):
        _, tokens = self.connect()
        self.assertEqual(self.rpc(tokens["access_token"], "tools/list").status_code, 200)
        self.client.post("/oauth/revoke", {"token": tokens["access_token"]})
        self.assertEqual(self.rpc(tokens["access_token"], "tools/list").status_code, 401)
        _, tokens = self.connect()
        AgentToken.objects.filter(kind="access").update(expires_at=timezone.now() - timedelta(seconds=1))
        self.assertEqual(self.rpc(tokens["access_token"], "tools/list").status_code, 401)

    def test_viewer_cannot_grant_write_scopes(self):
        viewer = User.objects.create_user("vic@example.com", "pw-12345678")
        Membership.objects.create(tenant=self.tenant, user=viewer, role=Role.VIEWER)
        secret = self.key_for(viewer, role=Role.VIEWER)
        client_id = self.register()
        _, challenge = pkce()
        handle = self.handle_from(self.authorize(client_id, challenge))
        rows = self.client.get(f"/api/v1/agent-access/requests/{handle}/", **self.signed(secret)).json()["scopes"]
        self.assertEqual([r["name"] for r in rows if r["allowed"]], ["modelanvil:read"])
        response = self.approve(handle, ["training:write"], self.project, secret)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(AgentGrant.objects.get(user=viewer).scopes, ["modelanvil:read"])

    def test_project_key_can_only_connect_its_project(self):
        secret = self.key_for(self.user, project=self.project)
        client_id = self.register()
        _, challenge = pkce()
        handle = self.handle_from(self.authorize(client_id, challenge))
        self.assertEqual(self.approve(handle, ["modelanvil:read"], self.other_project, secret).status_code, 403)
        self.assertEqual(self.client.post(f"/api/v1/agent-access/requests/{handle}/approve/", json.dumps({"scopes": ["modelanvil:read"]}),
                                          content_type="application/json", **self.signed(secret)).status_code, 403)

    def test_deny_redirects_with_access_denied(self):
        client_id = self.register()
        _, challenge = pkce()
        handle = self.handle_from(self.authorize(client_id, challenge))
        response = self.client.post(f"/api/v1/agent-access/requests/{handle}/deny/", "{}", content_type="application/json", **self.signed())
        self.assertEqual(parse_qs(urlsplit(response.json()["redirect_to"]).query)["error"], ["access_denied"])
        self.assertFalse(AgentGrant.objects.exists())


@override_settings(MODELANVIL_OFFLINE=False)
class ClientMetadataDocumentTests(AgentAccessTestCase):
    URL = "https://agent.example/oauth/client.json"

    def document(self, **extra):
        return {"client_id": self.URL, "client_name": "Hosted Agent", "redirect_uris": [REDIRECT], "token_endpoint_auth_method": "none", **extra}

    def test_url_client_id_is_fetched_and_validated(self):
        _, challenge = pkce()
        with mock.patch.object(client_metadata, "fetch", return_value=self.document()) as fetch:
            handle = self.handle_from(self.authorize(self.URL, challenge))
            fetch.assert_called_once_with(self.URL)
        info = self.client.get(f"/api/v1/agent-access/requests/{handle}/", **self.signed()).json()
        self.assertEqual(info["client"]["verified_domain"], "agent.example")
        self.assertEqual(AgentClient.objects.get().kind, "metadata_document")

    def test_mismatched_document_is_refused(self):
        with self.assertRaises(client_metadata.MetadataError):
            client_metadata.validate(self.document(client_id="https://other.example/c.json"), self.URL)
        with self.assertRaises(client_metadata.MetadataError):
            client_metadata.validate(self.document(redirect_uris=[]), self.URL)

    def test_private_addresses_are_refused(self):
        with mock.patch("socket.getaddrinfo", return_value=[(2, 1, 6, "", ("10.0.0.5", 443))]):
            with self.assertRaises(client_metadata.MetadataError):
                client_metadata.fetch(self.URL)

    def test_a_bad_port_is_a_metadata_error(self):
        for url in ("https://agent.example:99999/oauth/client.json", "https://agent.example:abc/oauth/client.json"):
            with self.subTest(url=url):
                with self.assertRaises(client_metadata.MetadataError):
                    client_metadata.fetch(url)

    def test_authorize_with_a_bad_port_client_id_is_a_clean_error(self):
        _, challenge = pkce()
        response = self.authorize("https://agent.example:99999/oauth/client.json", challenge)
        self.assertEqual(response.status_code, 400)
        self.assertIn(b"This agent can", response.content)


class McpProtocolTests(AgentAccessTestCase):
    def test_legacy_initialize_and_tool_list_follow_scopes(self):
        _, tokens = self.connect(["modelanvil:read"])
        init = self.rpc(tokens["access_token"], "initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                                               "clientInfo": {"name": "t", "version": "1"}}).json()["result"]
        self.assertEqual(init["protocolVersion"], "2025-06-18")
        self.assertNotIn("Mcp-Session-Id", self.rpc(tokens["access_token"], "initialize", {"protocolVersion": "2025-11-25"}))
        names = [t["name"] for t in self.rpc(tokens["access_token"], "tools/list").json()["result"]["tools"]]
        self.assertIn("list_projects", names)
        self.assertNotIn("start_fine_tune", names)
        self.assertEqual(names, sorted(names))

    def test_notifications_are_accepted(self):
        _, tokens = self.connect()
        response = self.client.post("/mcp", json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
                                    content_type="application/json", HTTP_AUTHORIZATION=f"Bearer {tokens['access_token']}")
        self.assertEqual(response.status_code, 202)

    def test_modern_revision_discover_and_header_checks(self):
        _, tokens = self.connect()
        found = self.rpc(tokens["access_token"], "server/discover", version="2026-07-28").json()["result"]
        self.assertEqual(found["resultType"], "complete")
        self.assertIn("2026-07-28", found["supportedVersions"])
        self.assertEqual(found["_meta"]["io.modelcontextprotocol/serverInfo"]["name"], "modelanvil")
        listed = self.rpc(tokens["access_token"], "tools/list", version="2026-07-28").json()["result"]
        self.assertEqual(listed["cacheScope"], "private")
        mismatch = self.rpc(tokens["access_token"], "tools/list", version="2026-07-28", headers={"HTTP_MCP_METHOD": "tools/call"})
        self.assertEqual((mismatch.status_code, mismatch.json()["error"]["code"]), (400, -32020))
        unknown = self.rpc(tokens["access_token"], "tools/list", version="1999-01-01")
        self.assertEqual((unknown.status_code, unknown.json()["error"]["code"]), (400, -32022))
        missing = self.rpc(tokens["access_token"], "nope/nope", version="2026-07-28")
        self.assertEqual((missing.status_code, missing.json()["error"]["code"]), (404, -32601))

    def test_encoded_tool_name_header(self):
        _, tokens = self.connect()
        encoded = "=?base64?" + base64.b64encode(b"list_projects").decode() + "?="
        response = self.rpc(tokens["access_token"], "tools/call", {"name": "list_projects", "arguments": {}}, version="2026-07-28",
                            headers={"HTTP_MCP_NAME": encoded})
        self.assertEqual(response.status_code, 200, response.content)

    def test_tool_call_runs_through_the_api_as_the_grant(self):
        _, tokens = self.connect(["modelanvil:read"])
        result = self.rpc(tokens["access_token"], "tools/call", {"name": "list_projects", "arguments": {}}).json()["result"]
        self.assertFalse(result["isError"], result)
        names = {p["name"] for p in result["structuredContent"]["items"]}
        self.assertIn("One", names)
        self.assertEqual(AgentGrant.objects.get().call_count, 1)

    def test_missing_scope_is_a_403_with_step_up_challenge(self):
        _, tokens = self.connect(["modelanvil:read"])
        response = self.rpc(tokens["access_token"], "tools/call", {"name": "cancel_training_run",
                                                                    "arguments": {"run_id": "00000000-0000-0000-0000-000000000000"}})
        self.assertEqual(response.status_code, 403)
        self.assertIn('error="insufficient_scope"', response["WWW-Authenticate"])
        self.assertIn("training:write", response["WWW-Authenticate"])

    def test_invalid_arguments_and_unknown_tools(self):
        _, tokens = self.connect(["modelanvil:read", "training:write"])
        bad = self.rpc(tokens["access_token"], "tools/call", {"name": "cancel_training_run", "arguments": {"run": 1}}).json()
        self.assertEqual(bad["error"]["code"], -32602)
        self.assertEqual(self.rpc(tokens["access_token"], "tools/call", {"name": "rm_rf", "arguments": {}}).json()["error"]["code"], -32602)

    def test_project_restriction_holds_for_tools(self):
        _, tokens = self.connect(["modelanvil:read"], project=self.project)
        result = self.rpc(tokens["access_token"], "tools/call", {"name": "list_datasets",
                                                                  "arguments": {"project_id": str(self.other_project.pk)}}).json()["result"]
        self.assertTrue(result["isError"])

    def test_api_errors_come_back_as_tool_errors(self):
        _, tokens = self.connect(["modelanvil:read", "training:write"])
        result = self.rpc(tokens["access_token"], "tools/call", {"name": "cancel_training_run",
                                                                  "arguments": {"run_id": "00000000-0000-0000-0000-000000000000"}}).json()["result"]
        self.assertTrue(result["isError"])
        self.assertIn("HTTP 404", result["content"][0]["text"])

    def test_api_key_fallback_gets_role_capped_scopes(self):
        viewer = User.objects.create_user("v2@example.com", "pw-12345678")
        Membership.objects.create(tenant=self.tenant, user=viewer, role=Role.VIEWER)
        secret = self.key_for(viewer, role=Role.VIEWER, project=self.project)
        names = [t["name"] for t in self.rpc(secret, "tools/list").json()["result"]["tools"]]
        self.assertIn("list_datasets", names)
        self.assertNotIn("upload_dataset", names)

    def test_demoted_member_loses_write_tools(self):
        _, tokens = self.connect(["modelanvil:read", "training:write"])
        Membership.objects.filter(user=self.user).update(role=Role.VIEWER)
        names = [t["name"] for t in self.rpc(tokens["access_token"], "tools/list").json()["result"]["tools"]]
        self.assertNotIn("start_fine_tune", names)


class ConnectionManagementTests(AgentAccessTestCase):
    def test_list_narrow_and_revoke(self):
        _, tokens = self.connect(["modelanvil:read", "training:write", "deploy:write"])
        listed = self.client.get("/api/v1/agent-access/grants/", **self.signed()).json()["results"]
        self.assertEqual(len(listed), 1)
        grant_id = listed[0]["id"]
        self.assertEqual(listed[0]["role"], Role.MANAGER)
        widened = self.client.patch(f"/api/v1/agent-access/grants/{grant_id}/", json.dumps({"scopes": ["models:write"]}),
                                    content_type="application/json", **self.signed())
        self.assertEqual(widened.status_code, 400)
        narrowed = self.client.patch(f"/api/v1/agent-access/grants/{grant_id}/", json.dumps({"scopes": ["training:write"]}),
                                     content_type="application/json", **self.signed()).json()
        self.assertEqual((narrowed["scopes"], narrowed["role"]), (["modelanvil:read", "training:write"], Role.ENGINEER))
        self.rpc(tokens["access_token"], "tools/call", {"name": "cancel_training_run", "arguments": {"run_id": "00000000-0000-0000-0000-000000000000"}})
        activity = self.client.get(f"/api/v1/agent-access/grants/{grant_id}/activity/", **self.signed()).json()["results"]
        self.assertIn("cancel_training_run", [a["tool"] for a in activity])
        self.assertEqual(self.client.delete(f"/api/v1/agent-access/grants/{grant_id}/", **self.signed()).status_code, 204)
        self.assertEqual(self.rpc(tokens["access_token"], "tools/list").status_code, 401)
        self.assertFalse(ApiKey.objects.get(pk=AgentGrant.objects.get().api_key_id).is_active)

    def test_members_only_see_their_own_connections(self):
        self.connect()
        other = User.objects.create_user("eng@example.com", "pw-12345678")
        Membership.objects.create(tenant=self.tenant, user=other, role=Role.ENGINEER)
        secret = self.key_for(other, role=Role.ENGINEER)
        self.assertEqual(self.client.get("/api/v1/agent-access/grants/", **self.signed(secret)).json()["results"], [])
        grant_id = AgentGrant.objects.get().pk
        self.assertEqual(self.client.delete(f"/api/v1/agent-access/grants/{grant_id}/", **self.signed(secret)).status_code, 404)

    def test_reconnecting_reuses_the_connection(self):
        self.connect(["modelanvil:read"])
        client = AgentClient.objects.get()
        _, challenge = pkce()
        handle = self.handle_from(self.authorize(client.client_id, challenge))
        self.approve(handle, ["modelanvil:read", "datasets:write"], self.project)
        self.assertEqual(AgentGrant.objects.count(), 1)
        self.assertEqual(AgentGrant.objects.get().scopes, ["modelanvil:read", "datasets:write"])

    def test_info_lists_tools_and_url(self):
        info = self.client.get("/api/v1/agent-access/", **self.signed()).json()
        self.assertEqual(info["mcp_url"], RESOURCE)
        self.assertGreater(len(info["tools"]), 20)


class WorkflowToolTests(AgentAccessTestCase):
    def test_agent_uploads_a_training_dataset_and_finds_it(self):
        _, tokens = self.connect(["modelanvil:read", "datasets:write"])
        lines = "\n".join(json.dumps({"messages": [{"role": "user", "content": f"Question {i}?"},
                                                   {"role": "assistant", "content": f"Answer {i}."}], "group_id": f"g{i}"}) for i in range(12))
        result = self.rpc(tokens["access_token"], "tools/call", {"name": "upload_dataset", "arguments": {
            "name": "Support answers", "content": lines, "purpose": "training"}}).json()["result"]
        self.assertFalse(result["isError"], result["content"][0]["text"])
        revision = result["structuredContent"]["revision"]
        self.assertEqual((revision["state"], revision["row_count"]), ("published", 12))
        listed = self.rpc(tokens["access_token"], "tools/call", {"name": "list_datasets", "arguments": {}}).json()["result"]
        self.assertEqual([d["name"] for d in listed["structuredContent"]["items"]], ["Support answers"])
        inspected = self.rpc(tokens["access_token"], "tools/call", {"name": "get_dataset_revision",
                                                                     "arguments": {"revision_id": revision["revision_id"]}}).json()["result"]
        self.assertFalse(inspected["isError"], inspected)
