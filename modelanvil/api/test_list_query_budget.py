"""List endpoints the web app polls must not issue queries per listed row."""
import tempfile
from unittest import mock

from django.conf import settings
from django.db import connection
from django.test import TestCase, override_settings
from django.test.utils import CaptureQueriesContext
from django.utils import timezone
from rest_framework.test import APIClient

from modelanvil.artifacts.models import Dataset, DatasetRevision
from modelanvil.budgets.models import BudgetPolicy, BudgetReservation
from modelanvil.core.tenancy import set_active_project, set_active_tenant
from modelanvil.identity.models import ApiKey, Project, Role, Team, Tenant, generate_api_key
from modelanvil.jobs.models import Job, JobAttempt, Worker, WorkerPool
from modelanvil.releases.models import GateResult, Release, ReleaseVersion
from modelanvil.runners.models import (
    EvaluationCaseResult, EvaluationMetric, EvaluationRun, EvaluationSuite, EvaluationSuiteVersion,
    Model, ModelVersion, TokenizerVersion, TrainingCheckpoint, TrainingRun,
)

POLLED = ("training-runs", "evaluation-runs", "jobs", "releases")


@override_settings(ALLOWED_HOSTS=["testserver"])
class ListQueryBudgetTests(TestCase):
    def setUp(self):
        self.tenant = Tenant.objects.create(slug="budget", name="Budget")
        secret, digest = generate_api_key()
        ApiKey.objects.create(tenant=self.tenant, name="k", role=Role.OWNER, secret_hash=digest)
        self.client = APIClient()
        self.client.credentials(HTTP_AUTHORIZATION=f"Bearer {secret}")
        t = self.tenant.tenant_id
        self.pool = WorkerPool.objects.create(tenant_id=t, name="cpu", queue_name="cpu")
        self.worker = Worker.objects.create(tenant_id=t, name="w", pool=self.pool, slots=2)
        self.policy = BudgetPolicy.objects.create(tenant_id=t, name="s", period="monthly",
                                                  unit="training_steps", limit_amount=1000)
        self.tokenizer = TokenizerVersion.objects.create(tenant_id=t, name="tok", vocabulary_size=128)
        suite = EvaluationSuite.objects.create(tenant_id=t, name="s")
        self.suite_version = EvaluationSuiteVersion.objects.create(tenant_id=t, suite=suite, revision_no=1, cases_count=3)
        self.seeded = 0

    def seed(self, count):
        t = self.tenant.tenant_id
        for _ in range(count):
            i = self.seeded = self.seeded + 1
            job = Job.objects.create(tenant_id=t, pool=self.pool, name=f"job-{i}", payload={"type": "x"})
            JobAttempt.objects.create(tenant_id=t, job=job, worker=self.worker, fencing_token=f"f{i}", progress=0.5)
            BudgetReservation.objects.create(tenant_id=t, policy=self.policy, job_id=job.job_id,
                                             estimated_amount=1, period_start=timezone.localdate())
            model = Model.objects.create(tenant_id=t, name=f"model-{i}")
            version = ModelVersion.objects.create(tenant_id=t, model=model, revision_no=1, tokenizer=self.tokenizer,
                                                  architecture_ref="cpu-character-sft")
            run = TrainingRun.objects.create(
                tenant_id=t, recipe_type="full_sft", base_model_version=version, tokenizer_version=self.tokenizer,
                pool=self.pool, job=job, status="completed", total_steps=10, current_step=10,
                output_model_version=version,
                hardware_config={"execution_mode": "worker", "pins": {"contract_digest": "c"}})
            for step in (5, 10):
                TrainingCheckpoint.objects.create(tenant_id=t, training_run=run, step=step, state_digest="d" * 64,
                                                  metrics={"validation_loss": 1.0 / step})
            evaluation = EvaluationRun.objects.create(tenant_id=t, suite_version=self.suite_version,
                                                      candidate_model_version=version, baseline_model_version=version,
                                                      job=job)
            EvaluationMetric.objects.create(tenant_id=t, run=evaluation, key="acc", value=0.5)
            EvaluationCaseResult.objects.create(tenant_id=t, run=evaluation, case_id="a", passed=True)
            EvaluationCaseResult.objects.create(tenant_id=t, run=evaluation, case_id="b", passed=False)
            dataset = Dataset.objects.create(tenant_id=t, name=f"dataset-{i}")
            DatasetRevision.objects.create(tenant_id=t, dataset=dataset, revision_no=1, manifest_digest="b" * 64)
            release = Release.objects.create(tenant_id=t, name=f"release-{i}")
            release_version = ReleaseVersion.objects.create(tenant_id=t, release=release, model_version=version,
                                                            revision_no=1, candidate_ref=str(version.model_version_id))
            GateResult.objects.create(tenant_id=t, release_version=release_version, criterion_key="k", passed=True,
                                      evidence_digest="e" * 64)

    def count(self, endpoint):
        with CaptureQueriesContext(connection) as queries:
            response = self.client.get(f"/api/v1/{endpoint}/")
        self.assertEqual(response.status_code, 200, response.content[:300])
        return len(queries), response.json()

    def test_polled_lists_use_constant_queries(self):
        self.seed(2)
        self.count("jobs")  # records key use, which later requests within the interval skip
        small = {endpoint: self.count(endpoint)[0] for endpoint in POLLED}
        self.seed(6)
        for endpoint in POLLED:
            with self.subTest(endpoint=endpoint):
                self.assertEqual(self.count(endpoint)[0], small[endpoint])

    def test_prefetched_values_match_per_row_lookups(self):
        self.seed(1)
        _, body = self.count("evaluation-runs")
        run = body["results"][0]
        self.assertEqual((run["case_coverage"]["completed"], run["case_coverage"]["failed"]), (2, 1))
        self.assertIsNone(run["improvement_decision"])
        self.assertEqual(run["candidate_name"], "model-1")
        detail = self.client.get(f"/api/v1/evaluation-runs/{run['run_id']}/").json()
        self.assertEqual(detail["case_coverage"], run["case_coverage"])
        _, body = self.count("training-runs")
        training = body["results"][0]
        self.assertEqual(training["progress_step"], 10)
        self.assertEqual(training["quality_summary"]["selected_step"], 10)
        self.assertEqual(training["quality_summary"]["validation_loss"], 0.1)
        self.assertIn(training["outcome"]["verdict"], ("in_progress", "not_enough_data", "healthy", "still_improving",
                                                        "overfitting", "stopped_early", "barely_learned", "diverged", "failed"))
        _, body = self.count("jobs")
        self.assertTrue(body["results"][0]["cancel_endpoint"].startswith("/api/v1/evaluation-runs/"))


@override_settings(ALLOWED_HOSTS=["testserver"])
class ModelListVerificationTests(TestCase):
    def test_listing_reuses_bundle_verification(self):
        from modelanvil.runners import local_execution
        from modelanvil.runners.training import general_runtime
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        override = override_settings(MODELANVIL={**settings.MODELANVIL, "artifact_root": temp.name})
        override.enable()
        self.addCleanup(override.disable)
        tenant = Tenant.objects.create(name="Verify", slug="verify")
        team = Team.objects.create(tenant_id=tenant.pk, name="Team")
        project = Project.objects.create(tenant_id=tenant.pk, team=team, name="P", slug="p")
        set_active_tenant(tenant.pk)
        set_active_project(project.pk)
        self.addCleanup(set_active_tenant, None)
        self.addCleanup(set_active_project, None)
        local_execution.initialize_character_base(tenant=tenant.pk, project=project.pk, name="byte", seed=3,
                                                  profile="cpu-transformer")
        raw, digest = generate_api_key()
        ApiKey.objects.create(tenant=tenant, project=project, name="k", secret_hash=digest, role=Role.ENGINEER)
        client = APIClient()
        client.credentials(HTTP_AUTHORIZATION="Bearer " + raw)
        local_execution._VERIFIED.clear()
        real = general_runtime.verify_external_loadable
        with mock.patch.object(general_runtime, "verify_external_loadable", side_effect=real) as verify:
            first = client.get("/api/v1/model-versions/").json()["results"][0]
            second = client.get("/api/v1/model-versions/").json()["results"][0]
        self.assertEqual(verify.call_count, 1)
        self.assertTrue(first["capabilities"]["chat"]["eligible"])
        self.assertEqual(first["capabilities"], second["capabilities"])
        # Execution paths still verify every time.
        version = ModelVersion.objects.get(model_version_id=first["model_version_id"])
        with mock.patch.object(general_runtime, "verify_external_loadable", side_effect=real) as verify:
            local_execution.load_reference_bundle(version, tenant=tenant.pk, project=project.pk)
        self.assertEqual(verify.call_count, 1)
