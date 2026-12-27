"""MCP tools for model builds: describe a model, start a build, follow it, approve its blind test, cancel it."""
from unittest import mock

from django.core.cache import cache

from modelanvil.agent_access import tools as tool_module
from modelanvil.agent_access.test_agent_access import AgentAccessTestCase
from modelanvil.builds.models import ModelBuild
from modelanvil.runners.training.managed import training_allowance

TRAIN = ("modelanvil:read", "training:write")
DESCRIPTION = "Sort support tickets into billing, access and technical, in English."


class BuildToolTests(AgentAccessTestCase):
    def setUp(self):
        super().setUp()
        cache.clear()  # registration is rate limited per address, and every test here connects
        self._grants = {}
        training_allowance(self.tenant.pk, allow_new=True)

    def call(self, name, arguments, scopes=TRAIN):
        if scopes not in self._grants:
            self._grants[scopes] = self.connect(list(scopes))[1]["access_token"]
        response = self.rpc(self._grants[scopes], "tools/call", {"name": name, "arguments": {"project_id": str(self.project.pk), **arguments}})
        return response.json().get("result") or response.json()

    def data(self, result):
        self.assertFalse(result.get("isError"), result)
        return result["structuredContent"]

    def spec(self):
        return self.data(self.call("describe_model", {"description": DESCRIPTION}))["spec"]

    def test_describe_then_start_waits_for_approval_by_default(self):
        described = self.data(self.call("describe_model", {"description": DESCRIPTION}))
        self.assertEqual(described["spec"]["labels"], ["billing", "access", "technical"])
        self.assertEqual(len(described["plan"]["steps"]), 7)
        started = self.data(self.call("start_model_build", {"spec": described["spec"]}))
        self.assertEqual((started["status"], started["review"], started["deploy_policy"]), ("queued", "me", "never"))
        build = ModelBuild.all_objects.get(build_id=started["build_id"])
        self.assertEqual(build.project_id, self.project.pk)
        listed = self.data(self.call("list_model_builds", {}))["builds"]
        self.assertEqual([item["build_id"] for item in listed], [started["build_id"]])

    def test_an_agent_is_told_the_differences_and_must_confirm_them(self):
        described = self.data(self.call("describe_model", {"description": "A 300M model that sorts tickets into billing and bugs, on a phone, in under 100 ms"}))
        rows = {row["code"]: row["status"] for row in described["plan"]["comparison"]}
        self.assertEqual(rows, {"model_size": "different", "device": "different", "response_time": "not_measured"})
        self.assertIn("Tell the person each difference", described["next"])
        self.assertIn("300M", described["next"])
        refused = self.call("start_model_build", {"spec": described["spec"]})
        self.assertTrue(refused["isError"])
        self.assertFalse(ModelBuild.all_objects.exists())
        self.data(self.call("start_model_build", {"spec": described["spec"], "accept_differences": True}))

    def test_an_unclear_job_is_a_question_for_the_person(self):
        described = self.data(self.call("describe_model", {"description": "Help me with customers"}))
        self.assertIsNone(described["plan"])
        self.assertIn("Ask the person", described["next"])

    def test_a_finished_preview_returns_answers_without_marks(self):
        started = self.data(self.call("start_model_build", {"spec": self.spec()}))
        case = {"input": "Where is my order?", "expected": "It is on its way.", "target": "help", "base_answer": "Hi", "trained_answer": "On its way"}
        ModelBuild.all_objects.filter(build_id=started["build_id"]).update(
            status="completed", step="deploy", result={"preview": {"cases": 1, "reason": "x"}, "cases": [case],
                                                       "speed": {"requested_ms": 100, "median_ms": 250, "answers": 1, "computer": "Test", "device": "cpu"}})
        done = self.data(self.call("get_model_build", {"build_id": started["build_id"]}))
        self.assertEqual(done["cases"], [{key: case[key] for key in ("input", "expected", "base_answer", "trained_answer")}])
        self.assertNotIn("evaluation", done)
        self.assertEqual(done["speed"]["median_ms"], 250)

    def test_waiting_build_shows_its_blind_test_and_can_be_approved(self):
        started = self.data(self.call("start_model_build", {"spec": self.spec()}))
        ModelBuild.all_objects.filter(build_id=started["build_id"]).update(
            status="waiting", step="approve", test_cases=[{"input": "I was charged twice", "expected": "billing", "target": "billing"}])
        seen = self.data(self.call("get_model_build", {"build_id": started["build_id"], "wait_seconds": 30}))
        self.assertEqual(seen["test_cases"], [{"input": "I was charged twice", "expected": "billing"}])
        self.assertIn("approve_model_build", seen["next"])
        approved = self.data(self.call("approve_model_build", {"build_id": started["build_id"]}))
        self.assertEqual(approved["status"], "running")
        self.assertNotIn("test_cases", approved)

    def test_finished_build_reports_verdict_cases_and_where_it_is_served(self):
        started = self.data(self.call("start_model_build", {"spec": self.spec()}))
        evaluation = {"outcome": "better", "cases": 2, "base_passed": 0, "trained_passed": 2, "wins": 2, "losses": 0,
                      "base_score": 0.0, "trained_score": 1.0}
        cases = [{"input": "Reset link expired", "expected": "access", "target": "access", "base_answer": "Sorry!",
                  "trained_answer": "access", "base_passed": False, "trained_passed": True}] * 2
        ModelBuild.all_objects.filter(build_id=started["build_id"]).update(
            status="completed", step="deploy", result={"evaluation": evaluation, "cases": cases, "deployment": "support-ticket-triage"})
        done = self.data(self.call("get_model_build", {"build_id": started["build_id"]}))
        self.assertEqual((done["verdict"], done["deployment"]), ("better", "support-ticket-triage"))
        self.assertEqual(done["evaluation"]["trained_passed"], 2)
        self.assertEqual(done["cases"][0]["trained_answer"], "access")
        self.assertIn('"model": "support-ticket-triage"', done["next"])

    def test_deploying_needs_the_deploy_permission(self):
        refused = self.call("start_model_build", {"spec": self.spec(), "deploy": "if_better"})
        self.assertTrue(refused["isError"])
        self.assertIn("Export and deploy", refused["content"][0]["text"])
        self.assertFalse(ModelBuild.all_objects.exists())
        allowed = self.data(self.call("start_model_build", {"spec": self.spec(), "deploy": "if_better"},
                                      scopes=(*TRAIN, "deploy:write")))
        self.assertEqual(allowed["deploy_policy"], "if_better")

    def test_read_only_connection_cannot_start_or_describe(self):
        for name, arguments in (("describe_model", {"description": DESCRIPTION}), ("start_model_build", {"spec": {}})):
            with self.subTest(tool=name):
                refused = self.call(name, arguments, scopes=("modelanvil:read",))
                self.assertIn("does not allow 'training:write'", str(refused))

    def test_cancel_stops_a_build_and_bad_ids_are_refused(self):
        started = self.data(self.call("start_model_build", {"spec": self.spec(), "review": "skip"}))
        cancelled = self.data(self.call("cancel_model_build", {"build_id": started["build_id"]}))
        self.assertEqual(cancelled["status"], "cancelled")
        again = self.call("cancel_model_build", {"build_id": started["build_id"]})
        self.assertTrue(again["isError"])
        self.assertIn("already finished", again["content"][0]["text"])
        self.assertTrue(self.call("get_model_build", {"build_id": "not-a-uuid"})["isError"])

    def test_wait_stops_when_a_build_needs_someone(self):
        reads = iter([{"status": "running"}, {"status": "waiting", "step": "approve"}])
        ctx = mock.Mock()
        ctx.ok.side_effect = lambda *a, **k: next(reads)
        with mock.patch.object(tool_module, "POLL_SECONDS", 0.01), mock.patch.object(tool_module.time, "sleep"):
            view = tool_module.get_model_build(ctx, {"build_id": "01a26288-bd2f-765a-84b0-ece7c0bd9038", "wait_seconds": 5})
        self.assertEqual(view["status"], "waiting")
        self.assertEqual(ctx.ok.call_count, 2)
