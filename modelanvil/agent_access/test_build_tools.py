"""MCP tools for model builds: describe a model, start a build, follow it, approve its blind test, cancel it."""
import json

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
        # What a build needs from the computer has its own tests (builds/test_needs.py).
        ready = mock.patch("modelanvil.builds.pipeline.check_start", return_value=[])
        ready.start()
        self.addCleanup(ready.stop)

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
        started = self.data(self.call("start_model_build", {"spec": described["spec"], "teacher_model": "this_computer"}))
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
        refused = self.call("start_model_build", {"spec": described["spec"], "teacher_model": "this_computer"})
        self.assertTrue(refused["isError"])
        self.assertFalse(ModelBuild.all_objects.exists())
        keys = [f"{row['code']}:{row['actual']}" for row in described["plan"]["comparison"] if row["status"] == "different"]
        self.assertIn(json.dumps(keys), described["next"])
        self.data(self.call("start_model_build", {"spec": described["spec"], "teacher_model": "this_computer", "accept_differences": keys}))

    def test_an_agent_without_a_choice_gets_the_options(self):
        described = self.data(self.call("describe_model", {"description": DESCRIPTION}))
        self.assertEqual([item["id"] for item in described["teachers"]], ["this_computer"])
        self.assertIn('Pass teacher_model "this_computer"', described["next"])
        far = [{"id": "far", "name": "Far Model", "model": "far-1", "endpoint": "https://api.provider.example/v1/chat/completions", "credential_id": "account"}]
        with mock.patch("modelanvil.runners.external_inference.catalog", return_value=far):
            described = self.data(self.call("describe_model", {"description": DESCRIPTION}))
            self.assertIn("Ask the person who should write the examples", described["next"])
            self.assertIn("teacher_model", str(self.call("start_model_build", {"spec": described["spec"]})))
            self.assertFalse(ModelBuild.all_objects.exists())
            refused = self.call("start_model_build", {"spec": described["spec"], "teacher_model": "anyone"})
            self.assertTrue(refused["isError"])
            for words in ("this_computer", "Far Model, outside this computer: api.provider.example receives the description"):
                self.assertIn(words, str(refused))
            self.assertFalse(ModelBuild.all_objects.exists())
            self.data(self.call("start_model_build", {"spec": described["spec"], "teacher_model": "far"}))
        self.assertEqual(ModelBuild.all_objects.get().teacher_choice["host"], "api.provider.example")

    def test_an_unclear_job_is_a_question_for_the_person(self):
        described = self.data(self.call("describe_model", {"description": "Help me with customers"}))
        self.assertIsNone(described["plan"])
        self.assertIn("Ask the person", described["next"])

    def test_a_finished_preview_returns_answers_without_marks(self):
        started = self.data(self.call("start_model_build", {"spec": self.spec(), "teacher_model": "this_computer"}))
        case = {"input": "Where is my order?", "expected": "It is on its way.", "target": "help", "base_answer": "Hi", "trained_answer": "On its way"}
        ModelBuild.all_objects.filter(build_id=started["build_id"]).update(
            status="completed", step="deploy", result={"preview": {"cases": 1, "reason": "x"}, "cases": [case],
                                                       "speed": {"requested_ms": 100, "median_ms": 250, "answers": 1, "computer": "Test", "device": "cpu"}})
        done = self.data(self.call("get_model_build", {"build_id": started["build_id"]}))
        self.assertEqual(done["cases"], [{key: case[key] for key in ("input", "expected", "base_answer", "trained_answer")}])
        self.assertNotIn("evaluation", done)
        self.assertEqual(done["speed"]["median_ms"], 250)

    def test_waiting_build_shows_its_blind_test_and_can_be_approved(self):
        started = self.data(self.call("start_model_build", {"spec": self.spec(), "teacher_model": "this_computer"}))
        ModelBuild.all_objects.filter(build_id=started["build_id"]).update(
            status="waiting", step="approve", test_cases=[{"input": "I was charged twice", "expected": "billing", "target": "billing"}])
        seen = self.data(self.call("get_model_build", {"build_id": started["build_id"], "wait_seconds": 30}))
        self.assertEqual(seen["test_cases"], [{"id": "c1", "input": "I was charged twice", "expected": "billing"}])
        self.assertIn("approve_model_build", seen["next"])
        approved = self.data(self.call("approve_model_build", {"build_id": started["build_id"]}))
        self.assertEqual(approved["status"], "running")
        self.assertNotIn("test_cases", approved)

    def test_an_agent_scores_a_second_model_on_the_same_test(self):
        first = self.data(self.call("start_model_build", {"spec": self.spec(), "teacher_model": "this_computer"}))
        ModelBuild.all_objects.filter(build_id=first["build_id"]).update(
            status="waiting", step="approve", test_cases=[{"input": "I was charged twice", "expected": "billing", "target": "billing"}])
        version = self.data(self.call("approve_model_build", {"build_id": first["build_id"]}))["test_version"]
        self.assertEqual((version["version"], version["cases"], version["used"]), (1, 1, 0))
        second = self.data(self.call("start_model_build", {"spec": self.spec(), "teacher_model": "this_computer", "test_version": version["id"]}))
        self.assertEqual((second["step"], second["test_version"]["id"]), ("approve", version["id"]))
        self.assertTrue(self.call("start_model_build", {"spec": self.spec(), "teacher_model": "this_computer", "test_version": "../x"})["isError"])

    def test_an_agent_passes_on_a_correction_and_then_asks_for_approval(self):
        started = self.data(self.call("start_model_build", {"spec": self.spec(), "teacher_model": "this_computer"}))
        cases = [{"input": f"message {n}", "expected": "billing", "target": "billing", "author": "teacher"} for n in range(3)]
        ModelBuild.all_objects.filter(build_id=started["build_id"]).update(status="waiting", step="approve", test_cases=cases)
        change = lambda **arguments: self.call("change_build_test_case", {"build_id": started["build_id"], **arguments})  # noqa: E731
        corrected = self.data(change(action="correct", case_id="c2", expected="access"))
        self.assertEqual(corrected["test_cases"][1], {"id": "c2", "input": "message 1", "expected": "access"})
        self.assertEqual(corrected["status"], "waiting")
        self.assertIn("approve_model_build", corrected["next"])
        self.assertEqual(len(self.data(change(action="remove", case_id="c1"))["test_cases"]), 2)
        self.assertEqual(len(self.data(change(action="put_back", case_id="c1"))["test_cases"]), 3)
        self.assertEqual(self.data(change(action="add", input="I forgot my password", expected="access"))["test_cases"][3]["id"], "c4")
        for refused in (change(action="correct", case_id="c2", expected="sales"), change(action="correct", case_id="c2"),
                        change(action="add", input="only a message"), change(action="remove", case_id="../approve")):
            self.assertTrue(refused["isError"])
        self.assertEqual(self.data(self.call("approve_model_build", {"build_id": started["build_id"]}))["status"], "running")
        build = ModelBuild.all_objects.get(build_id=started["build_id"])
        self.assertEqual(build.approved_by, {"name": "dana", "agent": "Desk Agent"})  # the person's approval, made through the agent
        self.assertEqual(build.test_cases[1]["changed"]["by"], "dana (Desk Agent)")
        self.assertTrue(change(action="correct", case_id="c2", expected="billing")["isError"])

    def finished(self, cases, deployment=""):
        started = self.data(self.call("start_model_build", {"spec": self.spec(), "teacher_model": "this_computer"}))
        right = {side: sum(case[f"{side}_passed"] for case in cases) for side in ("base", "trained")}
        evaluation = {"outcome": "better", "cases": len(cases), "base_passed": right["base"], "trained_passed": right["trained"],
                      "wins": right["trained"], "losses": 0, "base_score": 0.0, "trained_score": 1.0}
        ModelBuild.all_objects.filter(build_id=started["build_id"]).update(
            status="completed", step="deploy", result={"evaluation": evaluation, "cases": cases, "deployment": deployment})
        return self.data(self.call("get_model_build", {"build_id": started["build_id"]}))

    case = {"input": "Reset link expired", "expected": "access", "target": "access", "base_answer": "Sorry!",
            "trained_answer": "access", "base_passed": False, "trained_passed": True}

    def test_finished_build_reports_verdict_cases_and_where_it_is_served(self):
        done = self.finished([self.case] * 30, "support-ticket-triage")
        self.assertEqual((done["verdict"], done["deployment"]), ("better", "support-ticket-triage"))
        self.assertEqual((done["evaluation"]["trained_passed"], done["evaluation"]["cases"]), (30, 30))
        self.assertIn("30 cases won and 0 lost", done["reason"])
        self.assertEqual(done["cases"][0]["trained_answer"], "access")
        self.assertIn('"model": "support-ticket-triage"', done["next"])

    def test_a_build_with_a_small_blind_test_is_never_called_better(self):
        # Saved as "better" by an older version: two wins out of two show nothing.
        done = self.finished([self.case] * 2)
        self.assertEqual((done["verdict"], done["evaluation"]["outcome"]), ("too_few_cases", "too_few_cases"))
        self.assertIn("at least 30 are needed", done["reason"])
        self.assertNotIn("better", done["verdict_meaning"].split(";")[0])
        listed = self.data(self.call("list_model_builds", {}))["builds"]
        self.assertEqual(listed[0]["verdict"], "too_few_cases")

    def test_deploying_needs_the_deploy_permission(self):
        refused = self.call("start_model_build", {"spec": self.spec(), "teacher_model": "this_computer", "deploy": "if_better"})
        self.assertTrue(refused["isError"])
        self.assertIn("Export and deploy", refused["content"][0]["text"])
        self.assertFalse(ModelBuild.all_objects.exists())
        allowed = self.data(self.call("start_model_build", {"spec": self.spec(), "teacher_model": "this_computer", "deploy": "if_better"},
                                      scopes=(*TRAIN, "deploy:write")))
        self.assertEqual(allowed["deploy_policy"], "if_better")

    def test_read_only_connection_cannot_start_or_describe(self):
        for name, arguments in (("describe_model", {"description": DESCRIPTION}), ("start_model_build", {"spec": {}})):
            with self.subTest(tool=name):
                refused = self.call(name, arguments, scopes=("modelanvil:read",))
                self.assertIn("does not allow 'training:write'", str(refused))

    def test_cancel_stops_a_build_and_bad_ids_are_refused(self):
        started = self.data(self.call("start_model_build", {"spec": self.spec(), "teacher_model": "this_computer", "review": "skip"}))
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
