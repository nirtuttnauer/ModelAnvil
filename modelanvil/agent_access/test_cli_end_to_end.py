"""The `anvil` CLI against a live ModelAnvil server: sign-in, the training journey and the stdio bridge.

The CLI is a separate package (cli/); these tests import it from source and
talk to a real server over HTTP, the way Claude Code or a person would.
"""
import io
import json
import os
import sys
import tempfile
import threading
import urllib.request
from pathlib import Path
from unittest import mock
from urllib.parse import parse_qs, urlsplit

from django.conf import settings
from django.core.cache import cache
from django.test import LiveServerTestCase, override_settings

from modelanvil.core.tenancy import reset_context, set_active_tenant
from modelanvil.identity.models import ApiKey, Membership, Project, Role, Team, Tenant, User, generate_api_key
from modelanvil.runners.models import Model, ModelVersion, TokenizerVersion, TrainingRun

CLI_SRC = Path(settings.BASE_DIR) / "cli" / "src"
if str(CLI_SRC) not in sys.path:
    sys.path.insert(0, str(CLI_SRC))

from modelanvil_cli import bridge, login as login_flow, main as cli  # noqa: E402
from modelanvil_cli.client import Credentials, McpClient  # noqa: E402


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


@override_settings(ALLOWED_HOSTS=["*"])
class CliEndToEndTests(LiveServerTestCase):
    def setUp(self):
        cache.clear()
        self.addCleanup(reset_context)
        self.tenant = Tenant.objects.create(slug="cli", name="CLI")
        team = Team.objects.create(tenant_id=self.tenant.pk, slug="team", name="Team")
        self.project = Project.objects.create(tenant_id=self.tenant.pk, team=team, slug="slm", name="Support SLM")
        self.user = User.objects.create_user("dana@example.com", "pw-12345678")
        Membership.objects.create(tenant=self.tenant, user=self.user, role=Role.OWNER)
        self.key, hashed = generate_api_key()
        ApiKey.objects.create(tenant=self.tenant, name="cli", role=Role.OWNER, secret_hash=hashed, created_by=self.user)
        self.home = tempfile.TemporaryDirectory()
        self.addCleanup(self.home.cleanup)
        env = mock.patch.dict(os.environ, {"MODELANVIL_CLI_CONFIG": os.path.join(self.home.name, "cli.json")})
        env.start()
        self.addCleanup(env.stop)
        for name in ("MODELANVIL_URL", "MODELANVIL_API_KEY", "MODELANVIL_TOKEN", "MODELANVIL_PROJECT"):
            os.environ.pop(name, None)

    def anvil(self, *argv, expect=0):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(sys, "stdout", out), mock.patch.object(sys, "stderr", err):
            code = cli.main(["--json", "--url", self.live_server_url, *argv])
        self.assertEqual(code, expect, f"anvil {' '.join(argv)} -> {code}\n{out.getvalue()}\n{err.getvalue()}")
        return json.loads(out.getvalue()) if out.getvalue().strip() else None

    def seeded_run(self):
        set_active_tenant(self.tenant.pk)
        tokenizer = TokenizerVersion.objects.create(tenant_id=self.tenant.pk, name="tok", vocabulary_size=128)
        model = Model.objects.create(tenant_id=self.tenant.pk, project_id=self.project.pk, name="base")
        base = ModelVersion.objects.create(tenant_id=self.tenant.pk, project_id=self.project.pk, model=model, revision_no=1,
                                           tokenizer=tokenizer, architecture_ref="cpu-character-sft")
        run = TrainingRun.objects.create(
            tenant_id=self.tenant.pk, project_id=self.project.pk, recipe_type=TrainingRun.RecipeType.FULL_SFT,
            base_model_version=base, tokenizer_version=tokenizer, status="completed", total_steps=30, current_step=30,
            hardware_config={"execution_mode": "simulation"},
            metrics_log=[{"step": i + 1, "loss": 2.0 - i * 0.05} for i in range(30)])
        reset_context()
        return run, base, tokenizer

    def test_journey_with_an_api_key(self):
        signed_in = self.anvil("login", "--api-key", self.key)
        self.assertEqual(signed_in["default_project"], str(self.project.pk))
        status = self.anvil("status")
        self.assertEqual((status["auth"], status["server"]["status"]), ("api_key", "ok"))
        self.assertGreaterEqual(status["tools_available"], 39)

        rows = Path(self.home.name) / "support.jsonl"
        rows.write_text("\n".join(json.dumps({"messages": [{"role": "user", "content": f"How do I reset password {i}?"},
                                                          {"role": "assistant", "content": f"Open settings, step {i}."}]})
                                  for i in range(20)), encoding="utf-8")
        uploaded = self.anvil("upload-dataset", "--name", "Support answers", "--content", f"@{rows}")
        revision = uploaded["revision"]
        self.assertEqual((revision["state"], revision["row_count"]), ("published", 20))
        listed = self.anvil("list-datasets")
        self.assertEqual([item["name"] for item in listed["items"]], ["Support answers"])
        self.anvil("get-dataset-revision", "--revision-id", revision["revision_id"])
        advice = self.anvil("get-training-advice", "--dataset-revision", str(revision["id"]), "--parameters", "135000000")
        self.assertIn(advice["apply"]["recipe_type"], ("full_sft", "lora_adapter", "qlora_adapter"))

        # No training service runs in tests: the guided fine-tune says so plainly, with exit code 1.
        refused = self.anvil("start-fine-tune", "--dataset-revision", str(revision["id"]), expect=1)
        self.assertIn("Compute is not available", refused["error"])

        run, base, tokenizer = self.seeded_run()
        report = self.anvil("get-training-report", "--run-id", str(run.run_id))
        self.assertEqual(report["verdict"], "still_improving")
        self.assertEqual(report["suggested_next"]["changes"], {"total_steps": 60})
        waited = self.anvil("get-training-run", "--run-id", str(run.run_id), "--wait")
        self.assertEqual(waited["status"], "completed")
        runs = self.anvil("list-training-runs", "--status", "completed")
        self.assertEqual([item["run_id"] for item in runs["items"]], [str(run.run_id)])

        started = self.anvil("start-training-run", "--configuration", json.dumps({
            "execution_mode": "simulation", "recipe_type": "lora_adapter", "base_model_version": base.pk,
            "tokenizer_version": tokenizer.pk, "dataset_revision": revision["id"], "total_steps": 4}))
        self.assertEqual(started["status"], "pending")
        cancelled = self.anvil("cancel-training-run", "--run-id", started["run_id"])
        self.assertEqual(cancelled["status"], "cancelled")

        self.assertEqual(self.anvil("list-deployments"), {"deployments": []})
        self.anvil("check-hub-publish", "--run-id", str(run.run_id))
        generic = self.anvil("call", "list_models", "limit=5")
        self.assertEqual(generic["returned"], 1)
        bad = self.anvil("call", "start_fine_tune", "dataset_revision=\"x\"", expect=2)
        self.assertIn("Invalid arguments", bad["error"])

    def test_stdio_bridge_serves_claude_desktop(self):
        self.anvil("login", "--api-key", self.key)
        client = cli.client_for(cli.build_parser().parse_args(["--url", self.live_server_url, "mcp"]))
        stdin = io.StringIO("\n".join(json.dumps(m) for m in [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                                                                            "clientInfo": {"name": "test", "version": "1"}}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "list_datasets", "arguments": {}}},
        ]) + "\n")
        out = io.StringIO()
        bridge.serve(client, stdin, out)
        replies = [json.loads(line) for line in out.getvalue().splitlines()]
        self.assertEqual([reply["id"] for reply in replies], [1, 2, 3])
        self.assertEqual(replies[0]["result"]["serverInfo"]["name"].lower().replace(" ", ""), "modelanvil")
        names = {tool["name"] for tool in replies[1]["result"]["tools"]}
        self.assertTrue({"get_training_report", "deploy_model", "publish_to_hub", "mix_datasets"} <= names)
        self.assertFalse(replies[2]["result"]["isError"])

    def test_browser_sign_in_and_sign_out(self):
        approver = {}

        def approve_in_browser(url):
            def run():
                opener = urllib.request.build_opener(_NoRedirect)
                try:
                    opener.open(url)
                except urllib.error.HTTPError as redirect:
                    location = redirect.headers["Location"]
                handle = location.split("request=")[1]
                body = json.dumps({"scopes": ["modelanvil:read", "datasets:write"], "project_id": str(self.project.pk)}).encode()
                request = urllib.request.Request(f"{self.live_server_url}/api/v1/agent-access/requests/{handle}/approve/", data=body,
                                                 method="POST", headers={"Authorization": f"Bearer {self.key}",
                                                                         "Content-Type": "application/json"})
                redirect_to = json.loads(urllib.request.urlopen(request).read())["redirect_to"]
                approver["code"] = parse_qs(urlsplit(redirect_to).query).get("code")
                urllib.request.urlopen(redirect_to).read()
            threading.Thread(target=run, daemon=True).start()

        with mock.patch.object(login_flow.webbrowser, "open", approve_in_browser):
            signed_in = self.anvil("login")
        self.assertEqual(signed_in["auth"], "oauth")
        self.assertTrue(approver["code"])
        self.assertEqual(signed_in["default_project"], str(self.project.pk))
        tools = McpClient(self.live_server_url, Credentials(self.live_server_url)).list_tools()
        names = {tool["name"] for tool in tools}
        self.assertIn("upload_dataset", names)
        self.assertNotIn("start_fine_tune", names)  # only the scopes the person approved
        self.anvil("list-datasets")
        self.assertEqual(self.anvil("logout")["was"], "oauth")
        self.anvil("list-datasets", expect=3)
