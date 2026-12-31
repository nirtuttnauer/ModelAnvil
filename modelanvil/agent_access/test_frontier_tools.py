"""MCP tools for planning, sizing and saving from-scratch frontier models."""
import json

from django.core.cache import cache

from modelanvil.agent_access import tools as tool_module
from modelanvil.agent_access.test_agent_access import AgentAccessTestCase
from modelanvil.runners.models import FrontierPlan

TRAIN = ("modelanvil:read", "training:write")
PILOT_CLUSTER = {"accelerator": "h100-sxm-80", "nodes": 1, "gpus_per_node": 8, "runtime": "nebius"}


class FrontierToolTests(AgentAccessTestCase):
    def setUp(self):
        super().setUp()
        cache.clear()  # registration is rate limited per address, and every test here connects
        self._grants = {}

    def call(self, name, arguments, scopes=TRAIN):
        if scopes not in self._grants:
            self._grants[scopes] = self.connect(list(scopes))[1]["access_token"]
        response = self.rpc(self._grants[scopes], "tools/call",
                            {"name": name, "arguments": {"project_id": str(self.project.pk), **arguments}})
        return response.json().get("result") or response.json()

    def data(self, result):
        self.assertNotIn("error", result, result)
        self.assertFalse(result.get("isError"), result)
        return result["structuredContent"]

    def test_size_language_model_sizes_to_a_seven_billion_target(self):
        sized = self.data(self.call("size_language_model", {"target_parameters": 7_000_000_000}))
        self.assertEqual(sized["schema_version"], "modelanvil.frontier-sized-model.v1")
        self.assertEqual(sized["kind"], "dense")
        self.assertLess(abs(sized["actual_parameters"] - 7_000_000_000) / 7_000_000_000, 0.02)
        self.assertLess(sized["relative_error"], 0.02)
        self.assertIn("layers", sized["spec"])
        self.assertIn("breakdown", sized)

    def test_plan_preview_returns_summary_and_bundle_names_without_file_bodies(self):
        arguments = {"model": "pilot", "training": {"tokens": 1_000_000}, "cluster": PILOT_CLUSTER}
        preview = self.data(self.call("plan_from_scratch_model", arguments))
        plan = preview["plan"]
        self.assertTrue(plan["feasible"])
        for key in ("feasible", "execution", "model", "parallel", "memory", "compute", "checkpoints", "warnings", "advice"):
            self.assertIn(key, plan)
        self.assertNotIn("training", plan)
        bundle = preview["bundle"]
        self.assertEqual(bundle["execution"]["status"], "template_only")
        self.assertIn("k8s-jobset.yaml", bundle["files"])
        self.assertIn("frontier-plan.json", bundle["files"])
        self.assertNotIn("contents", bundle)
        self.assertNotIn("apiVersion", json.dumps(preview))

        full = self.data(self.call("plan_from_scratch_model", {**arguments, "include_files": True}))
        self.assertIn("k8s-jobset.yaml", full["bundle"]["files"])
        self.assertIn("kind: JobSet", full["bundle"]["files"]["k8s-jobset.yaml"])

        flavored = self.data(self.call("plan_from_scratch_model", {"flavor": "nebius-pilot-h100"}))
        self.assertTrue(flavored["plan"]["feasible"])
        self.assertEqual(flavored["bundle"]["runtime"], "nebius")

    def test_suggest_largest_models_returns_capacity_advice(self):
        advice = self.data(self.call("suggest_largest_models",
                                     {"clusters": [PILOT_CLUSTER], "constraints": {"max_wall_days": 30}}))
        self.assertEqual(advice["schema_version"], "modelanvil.frontier-capacity.v1")
        self.assertEqual(len(advice["clusters"]), 1)
        row = advice["clusters"][0]
        self.assertIsNotNone(row["largest_dense"])
        self.assertIsNotNone(row["largest_moe"])
        self.assertGreater(row["largest_dense"]["target_parameters"], 0)
        self.assertGreater(row["largest_moe"]["target_parameters"], 0)
        self.assertIn("dense", row["limited_by"])
        self.assertIn("moe", row["limited_by"])
        self.assertIsNotNone(advice["recommendation"])
        self.assertIn("limited_by", advice["recommendation"])
        self.assertTrue(advice["blockers"])

    def test_saved_plan_is_listed(self):
        saved = self.data(self.call("save_from_scratch_plan",
                                    {"name": "Pilot plan", "model": "pilot", "training": {"tokens": 1_000_000},
                                     "cluster": PILOT_CLUSTER}))
        self.assertEqual(saved["name"], "Pilot plan")
        self.assertTrue(saved["feasible"])
        self.assertIn("plan_id", saved)
        self.assertEqual(saved["plan"]["model"]["name"], "pilot")
        self.assertNotIn("bundle", saved)
        self.assertTrue(FrontierPlan.all_objects.filter(plan_id=saved["plan_id"], project_id=self.project.pk).exists())

        listed = self.data(self.call("list_from_scratch_plans", {}))
        self.assertEqual([item["plan_id"] for item in listed["plans"]], [saved["plan_id"]])
        self.assertEqual(listed["plans"][0]["name"], "Pilot plan")
        limited = self.data(self.call("list_from_scratch_plans", {"limit": 1}))
        self.assertEqual(len(limited["plans"]), 1)
        self.assertEqual(limited["returned"], 1)

    def test_missing_and_unknown_arguments_fail_cleanly(self):
        unknown = self.call("size_language_model", {"target_parameters": 7_000_000_000, "bogus": 1})
        self.assertIn("error", unknown)
        self.assertEqual(unknown["error"]["code"], -32602)
        missing = self.call("size_language_model", {})
        self.assertIn("error", missing)
        self.assertEqual(missing["error"]["code"], -32602)
        for name, arguments in (("plan_from_scratch_model", {}),
                                ("suggest_largest_models", {}),
                                ("save_from_scratch_plan", {"name": "No inputs"})):
            with self.subTest(name=name):
                refused = self.call(name, arguments)
                self.assertTrue(refused.get("isError"), refused)
        invalid = self.call("plan_from_scratch_model", {"model": "no-such-tier", "cluster": PILOT_CLUSTER})
        self.assertTrue(invalid.get("isError"), invalid)
        self.assertIn("HTTP 400", invalid["content"][0]["text"])
        with self.assertRaises(tool_module.ToolError):
            tool_module.size_language_model(None, {})
        with self.assertRaises(tool_module.ToolError):
            tool_module.size_language_model(None, {"target_parameters": 7_000_000_000, "bogus": True})
        with self.assertRaises(tool_module.ToolError):
            tool_module.save_from_scratch_plan(None, {})

    def test_read_only_scope_cannot_call_save(self):
        token = self.connect(["modelanvil:read"])[1]["access_token"]
        names = [tool["name"] for tool in self.rpc(token, "tools/list").json()["result"]["tools"]]
        self.assertNotIn("save_from_scratch_plan", names)
        response = self.rpc(token, "tools/call", {
            "name": "save_from_scratch_plan",
            "arguments": {"project_id": str(self.project.pk), "name": "Not allowed", "model": "pilot", "cluster": PILOT_CLUSTER}})
        self.assertEqual(response.status_code, 403)
        error = response.json()["error"]
        self.assertEqual(error["data"]["required_scope"], "training:write")
        self.assertFalse(FrontierPlan.all_objects.filter(project_id=self.project.pk).exists())
