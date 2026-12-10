"""The check_regression_gate tool: CI reads one evaluation as pass, regression or incomplete."""
from django.core.cache import cache

from modelanvil.agent_access.test_agent_access import AgentAccessTestCase
from modelanvil.agent_access.tools import regression_gate
from modelanvil.core.tenancy import reset_context, set_active_project, set_active_tenant
from modelanvil.runners.models import (EvaluationCaseResult, EvaluationRun, EvaluationSuite, EvaluationSuiteVersion, Model,
                                       ModelVersion, TokenizerVersion)
from django.test import SimpleTestCase

INTEGRATED = {"level": "integrated_execution", "source": "test inference"}


def report(**overrides):
    base = {"eligible": True, "decisive": True, "recommended_outcome": "accept", "sample_count": 40,
            "minimum_decisive_cases": 30, "regressed_slices": [], "improved_slices": ["all"],
            "gate": {"passed": True, "reason": "Candidate beats the baseline."}}
    return {**base, **overrides}


class RegressionGateLogicTests(SimpleTestCase):
    def test_decisive_win_passes(self):
        self.assertEqual(regression_gate({"status": "completed"}, report())["outcome"], "pass")

    def test_decisive_loss_is_a_regression(self):
        gate = regression_gate({"status": "completed"}, report(recommended_outcome="reject", gate={"passed": False, "reason": "Lower."}))
        self.assertEqual(gate["outcome"], "regression")
        self.assertFalse(gate["passed"])

    def test_a_regressed_slice_blocks_an_overall_win(self):
        gate = regression_gate({"status": "completed"}, report(recommended_outcome="inconclusive", regressed_slices=["billing"],
                                                               gate={"passed": False, "reason": "A slice regressed."}))
        self.assertEqual(gate["outcome"], "regression")
        self.assertIn("billing", gate["reason"])

    def test_unfinished_failed_and_small_samples_are_incomplete(self):
        for status in ("pending", "running", "failed", "cancelled"):
            self.assertEqual(regression_gate({"status": status}, report())["outcome"], "incomplete", status)
        small = report(decisive=False, recommended_outcome="inconclusive", gate={"passed": False, "reason": "Too few."})
        self.assertEqual(regression_gate({"status": "completed"}, small)["outcome"], "incomplete")
        self.assertEqual(regression_gate({"status": "completed"}, report(eligible=False))["outcome"], "incomplete")

    def test_a_passing_flag_without_accept_never_passes(self):
        odd = report(recommended_outcome="unavailable")
        self.assertEqual(regression_gate({"status": "completed"}, odd)["outcome"], "incomplete")


class RegressionGateToolTests(AgentAccessTestCase):
    def setUp(self):
        super().setUp()
        cache.clear()
        set_active_tenant(self.tenant.pk)
        set_active_project(self.project.pk)
        tokenizer = TokenizerVersion.objects.create(tenant_id=self.tenant.pk, name="tok", vocabulary_size=128)
        model = Model.objects.create(tenant_id=self.tenant.pk, project_id=self.project.pk, name="gate-model")
        self.base = ModelVersion.objects.create(tenant_id=self.tenant.pk, project_id=self.project.pk, model=model, revision_no=1,
                                                tokenizer=tokenizer, architecture_ref="cpu-character-sft")
        self.candidate = ModelVersion.objects.create(tenant_id=self.tenant.pk, project_id=self.project.pk, model=model,
                                                     revision_no=2, tokenizer=tokenizer, architecture_ref="cpu-character-sft")
        suite = EvaluationSuite.objects.create(tenant_id=self.tenant.pk, project_id=self.project.pk, name="gate suite")
        cases = [{"case_id": f"c{i:02}", "input": "q", "expected_output": "a"} for i in range(40)]
        self.suite = EvaluationSuiteVersion.objects.create(tenant_id=self.tenant.pk, project_id=self.project.pk, suite=suite,
                                                           revision_no=1, cases=cases)
        reset_context()

    def evaluation(self, candidate_passes, baseline_passes, status="completed"):
        set_active_tenant(self.tenant.pk)
        baseline = [{"case_id": f"c{i:02}", "passed": baseline_passes, "slice_name": "all"} for i in range(40)]
        run = EvaluationRun.objects.create(tenant_id=self.tenant.pk, project_id=self.project.pk, suite_version=self.suite,
                                           candidate_model_version=self.candidate, baseline_model_version=self.base,
                                           status=status, protocol_ref={"execution_evidence": INTEGRATED,
                                                                        "baseline_results": baseline})
        if status == "completed":
            for i in range(40):
                EvaluationCaseResult.objects.create(tenant_id=self.tenant.pk, run=run, case_id=f"c{i:02}", passed=candidate_passes)
        reset_context()
        return run

    def gate(self, run):
        _, tokens = self.connect(["modelanvil:read"])
        response = self.rpc(tokens["access_token"], "tools/call",
                            {"name": "check_regression_gate", "arguments": {"run_id": str(run.run_id)}})
        result = response.json()["result"]
        self.assertFalse(result["isError"], result["content"][0]["text"])
        return result["structuredContent"]

    def test_better_candidate_passes(self):
        gate = self.gate(self.evaluation(True, False))
        self.assertEqual(gate["outcome"], "pass")
        self.assertEqual(gate["sample_count"], 40)
        self.assertEqual(gate["candidate_accuracy"], 1.0)

    def test_worse_candidate_is_a_regression(self):
        self.assertEqual(self.gate(self.evaluation(False, True))["outcome"], "regression")

    def test_unchanged_candidate_is_incomplete(self):
        self.assertEqual(self.gate(self.evaluation(True, True))["outcome"], "incomplete")

    def test_pending_evaluation_is_incomplete(self):
        gate = self.gate(self.evaluation(True, False, status="pending"))
        self.assertEqual(gate["outcome"], "incomplete")
        self.assertIn("not finished", gate["reason"])
