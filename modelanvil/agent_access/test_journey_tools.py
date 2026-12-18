"""MCP tools for the rest of the training journey: report, advice, mixing, waiting, deploy and publish."""
import json
from unittest import mock

from django.core.cache import cache
from django.core.management import call_command

from modelanvil.agent_access import tools as tool_module
from modelanvil.agent_access.test_agent_access import AgentAccessTestCase
from modelanvil.core.tenancy import reset_context, set_active_project, set_active_tenant
from modelanvil.runners.models import Model, ModelVersion, TokenizerVersion, TrainingRun


def loss_curve(points, start=2.0, end=0.6, falling_to_end=True):
    rows = []
    for index in range(points):
        loss = start - (start - end) * index / (points - 1) if falling_to_end else max(end, start - index * 0.5)
        rows.append({"step": index + 1, "loss": loss})
    return rows


class PagingContext:
    """A tool context that serves dataset revision pages and stops at the fine-tuning options read."""

    def __init__(self, pages):
        self.pages = pages
        self.calls = []

    def ok(self, method, path, step, **kwargs):
        query = kwargs.get("query") or {}
        self.calls.append((path, query))
        if path == "/dataset-revisions/":
            return self.pages[query.get("cursor", "")]
        if path == "/fine-tuning/options/":
            return {"compute": {"available": False, "message": "no GPU here"}}
        raise AssertionError(path)


class JourneyToolTests(AgentAccessTestCase):
    def setUp(self):
        super().setUp()
        cache.clear()  # registration is rate limited per address, and every test here connects
        set_active_tenant(self.tenant.pk)
        set_active_project(self.project.pk)
        self.tokenizer = TokenizerVersion.objects.create(tenant_id=self.tenant.pk, name="tok", vocabulary_size=128)
        model = Model.objects.create(tenant_id=self.tenant.pk, project_id=self.project.pk, name="base")
        self.base = ModelVersion.objects.create(tenant_id=self.tenant.pk, project_id=self.project.pk, model=model, revision_no=1,
                                                tokenizer=self.tokenizer, architecture_ref="cpu-character-sft")
        reset_context()

    def run_with(self, metrics, status="completed", steps=40, hyper=None):
        set_active_tenant(self.tenant.pk)
        run = TrainingRun.objects.create(tenant_id=self.tenant.pk, project_id=self.project.pk,
                                         recipe_type=TrainingRun.RecipeType.FULL_SFT, base_model_version=self.base,
                                         tokenizer_version=self.tokenizer, status=status, total_steps=steps, current_step=steps,
                                         hardware_config={"execution_mode": "simulation"}, metrics_log=metrics,
                                         hyperparameters=hyper or {})
        reset_context()
        return run

    def call(self, name, arguments, scopes=("modelanvil:read",)):
        if not hasattr(self, "_tokens") or self._scopes != scopes:
            _, self._tokens = self.connect(list(scopes))
            self._scopes = scopes
        response = self.rpc(self._tokens["access_token"], "tools/call", {"name": name, "arguments": arguments})
        return response.json()["result"]

    def test_report_gives_verdict_meaning_and_next_step(self):
        run = self.run_with(loss_curve(30))
        result = self.call("get_training_report", {"run_id": str(run.run_id)})
        self.assertFalse(result["isError"], result["content"][0]["text"])
        data = result["structuredContent"]
        self.assertEqual(data["verdict"], "still_improving")
        self.assertIn("Training longer", data["meaning"])
        self.assertEqual(data["suggested_next"]["fix"], "more_steps")
        self.assertEqual(data["suggested_next"]["changes"], {"total_steps": 80})
        self.assertEqual(data["base_configuration"]["total_steps"], 40)

    def test_suggestions_follow_each_verdict(self):
        self.assertEqual(tool_module.suggest_next({"total_steps": 3000}, "still_improving")["fix"], "none")
        self.assertEqual(tool_module.suggest_next({"total_steps": 10}, "overfitting")["changes"]["hyperparameters"],
                         {"early_stopping": {"patience": 2}})
        self.assertEqual(tool_module.suggest_next({"recipe_type": "full_sft", "base_model_version": 3}, "barely_learned")["fix"], "lora")
        self.assertEqual(tool_module.suggest_next({"hyperparameters": {"learning_rate": 0.001}}, "diverged")["changes"],
                         {"hyperparameters": {"learning_rate": 0.0005}})
        self.assertEqual(tool_module.suggest_next({}, "healthy")["fix"], "none")

    def test_wait_returns_at_once_for_a_finished_run_and_polls_a_running_one(self):
        done = self.run_with(loss_curve(10))
        result = self.call("get_training_run", {"run_id": str(done.run_id), "wait_seconds": 30})
        self.assertFalse(result["isError"])
        statuses = iter([{"status": "running"}, {"status": "running"}, {"status": "completed"}])
        with mock.patch.object(tool_module, "POLL_SECONDS", 0.01), mock.patch.object(tool_module.time, "sleep"):
            final = tool_module.waited(lambda: next(statuses), lambda data: data["status"], 5)
        self.assertEqual(final["status"], "completed")
        with mock.patch.object(tool_module, "POLL_SECONDS", 10):
            self.assertEqual(tool_module.waited(lambda: {"status": "running"}, lambda d: d["status"], 5)["status"], "running")

    def test_training_advice_reads_the_dataset(self):
        result = self.call("get_training_advice", {"parameters": 135000000, "goal": "balanced"}, ("modelanvil:read", "training:write"))
        self.assertFalse(result["isError"], result["content"][0]["text"])
        self.assertIn("apply", result["structuredContent"])

    def test_mixing_previews_without_confirm(self):
        scopes = ("modelanvil:read", "datasets:write")
        revisions = []
        for label in ("alpha", "beta"):
            lines = "\n".join(json.dumps({"prompt": f"{label} question {i}?", "response": f"{label} answer {i}."}) for i in range(10))
            uploaded = self.call("upload_dataset", {"name": label, "content": lines}, scopes)
            self.assertFalse(uploaded["isError"], uploaded["content"][0]["text"])
            revision = uploaded["structuredContent"]["revision"]
            self.assertEqual(revision["state"], "published")
            self.assertNotIn("metadata", revision)
            revisions.append(revision["id"])
        components = [{"dataset_revision": revisions[0], "weight": 1}, {"dataset_revision": revisions[1], "weight": 1}]
        preview = self.call("mix_datasets", {"components": components}, scopes)
        self.assertFalse(preview["isError"], preview["content"][0]["text"])
        self.assertIn("report", preview["structuredContent"])
        refused = self.call("mix_datasets", {"components": components, "confirm": True}, scopes)
        self.assertTrue(refused["isError"])

    def test_start_fine_tune_finds_a_revision_past_the_first_page(self):
        pages = {
            "": {"results": [{"id": 7, "state": "published"}],
                 "next": "http://testserver/api/v1/dataset-revisions/?cursor=second"},
            "second": {"results": [{"id": 3, "state": "published"}], "next": None},
        }
        ctx = PagingContext(pages)
        with self.assertRaises(tool_module.ToolError) as caught:
            tool_module.start_fine_tune(ctx, {"dataset_revision": 3})
        self.assertIn("Compute is not available", caught.exception.message)
        self.assertEqual([query.get("cursor") for _, query in ctx.calls], [None, "second", None])

    def test_start_fine_tune_keeps_the_error_for_a_missing_revision(self):
        ctx = PagingContext({"": {"results": [{"id": 7}], "next": None}})
        with self.assertRaises(tool_module.ToolError) as caught:
            tool_module.start_fine_tune(ctx, {"dataset_revision": 8})
        self.assertIn("Dataset revision not found", caught.exception.message)

    def test_deployments_and_hub_publish_are_reachable(self):
        scopes = ("modelanvil:read", "deploy:write")
        listed = self.call("list_deployments", {}, scopes)
        self.assertEqual(listed["structuredContent"], {"deployments": []})
        refused = self.call("deploy_model", {"name": "support-bot", "model_version": str(self.base.model_version_id)}, scopes)
        self.assertTrue(refused["isError"])
        self.assertIn("Deploying failed", refused["content"][0]["text"])
        run = self.run_with(loss_curve(10))
        check = self.call("check_hub_publish", {"run_id": str(run.run_id)}, scopes)
        self.assertFalse(check["isError"], check["content"][0]["text"])
        self.assertIn("public_allowed", check["structuredContent"])

    def test_cli_tool_snapshot_is_current(self):
        call_command("export_mcp_tools", "--check")
