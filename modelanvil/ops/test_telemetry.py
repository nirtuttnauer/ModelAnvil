"""Observability: structured events, the live log buffer, metrics and their APIs."""

from __future__ import annotations

import json
import logging
import uuid
from datetime import timedelta

from django.test import SimpleTestCase, TestCase, override_settings
from django.utils import timezone
from rest_framework.test import APIClient

from modelanvil.core.logging import JsonFormatter
from modelanvil.core.tenancy import reset_context
from modelanvil.identity.models import ApiKey, Membership, Project, Role, Team, Tenant, User, generate_api_key
from modelanvil.jobs.models import Job, JobAttempt, Worker, WorkerPool
from modelanvil.ops import inference_telemetry, telemetry
from modelanvil.runners.models import InferenceRequest, Model, ModelVersion, TokenizerVersion, TrainingRun


class BufferIsolationMixin:
    def setUp(self):
        super().setUp()
        reset_context()  # an event takes the project in use, which an earlier test may have left behind
        telemetry.buffer.clear()
        telemetry.metrics.reset()


class EventAndBufferTests(BufferIsolationMixin, SimpleTestCase):
    def test_emit_keeps_the_sentence_and_clean_scalar_fields(self):
        tenant = uuid.uuid4()
        telemetry.emit("training", "Training step 3/10", tenant=tenant, step=3, loss=1.5,
                       api_key="mkv_secret_value", note="Bearer abc.def", nested={"a": 1}, path=None)
        entries, _ = telemetry.buffer.snapshot()
        self.assertEqual(len(entries), 1)
        entry = entries[0]
        self.assertEqual(entry["message"], "Training step 3/10")
        self.assertEqual(entry["source"], "training")
        self.assertEqual(entry["tenant"], str(tenant))
        self.assertEqual(entry["fields"], {"step": 3, "loss": 1.5, "note": "[redacted]"})

    def test_ordinary_records_never_copy_their_raw_text(self):
        probe = "prompt text with mkv_leak"
        logging.getLogger("modelanvil.jobs.broker").warning("could not run %s", probe)
        try:
            raise ValueError(probe)
        except ValueError:
            logging.getLogger("modelanvil.core").exception("boom %s", probe)
        entries, _ = telemetry.buffer.snapshot()
        self.assertEqual([e["message"] for e in entries], ["Application event", "Application error"])
        self.assertEqual(entries[0]["source"], "jobs")
        self.assertEqual(entries[1]["exception_type"], "ValueError")
        self.assertNotIn(probe, json.dumps(entries))

    def test_visibility_is_per_tenant_and_project_and_system_needs_a_flag(self):
        one, two, project, other = (uuid.uuid4() for _ in range(4))
        telemetry.emit("jobs", "one", tenant=one)
        telemetry.emit("jobs", "one in project", tenant=one, project=project)
        telemetry.emit("jobs", "one elsewhere", tenant=one, project=other)
        telemetry.emit("jobs", "two", tenant=two)
        telemetry.emit("system", "process")
        seen, _ = telemetry.visible_entries(tenant=one, project=None, include_system=False)
        self.assertEqual([e["message"] for e in seen], ["one", "one in project", "one elsewhere"])
        self.assertNotIn("tenant", seen[0])
        scoped, _ = telemetry.visible_entries(tenant=one, project=project, include_system=False)
        self.assertEqual([e["message"] for e in scoped], ["one", "one in project"])
        admin, _ = telemetry.visible_entries(tenant=two, project=None, include_system=True)
        self.assertEqual([e["message"] for e in admin], ["two", "process"])

    def test_filters_and_after_cursor(self):
        tenant = uuid.uuid4()
        telemetry.emit("http", "GET / 200", tenant=tenant)
        telemetry.emit("inference", "Chat completion failed", tenant=tenant, level=logging.ERROR, model_version="m1")
        telemetry.emit("training", "Training step 1/2", tenant=tenant)
        by_level, latest = telemetry.visible_entries(tenant=tenant, project=None, include_system=False, levels=["error"])
        self.assertEqual([e["message"] for e in by_level], ["Chat completion failed"])
        by_source, _ = telemetry.visible_entries(tenant=tenant, project=None, include_system=False, sources=["training", "http"])
        self.assertEqual(len(by_source), 2)
        by_text, _ = telemetry.visible_entries(tenant=tenant, project=None, include_system=False, query="m1")
        self.assertEqual(len(by_text), 1)
        after, _ = telemetry.visible_entries(tenant=tenant, project=None, include_system=False, after=latest - 1)
        self.assertEqual([e["message"] for e in after], ["Training step 1/2"])

    def test_buffer_is_bounded(self):
        small = telemetry.LogBuffer(capacity=3)
        for index in range(5):
            small.append({"index": index})
        entries, latest = small.snapshot()
        self.assertEqual(latest, 5)
        self.assertEqual([e["seq"] for e in entries], [3, 4, 5])

    def test_stdout_line_carries_the_event_and_fields(self):
        record = logging.LogRecord("modelanvil.events.training", logging.INFO, "x.py", 1, "Training step 1/2", (), None)
        record.observability = {"source": "training", "event": "Training step 1/2", "fields": {"step": 1}}
        payload = json.loads(JsonFormatter().format(record))
        self.assertEqual(payload["event"], "Training step 1/2")
        self.assertEqual(payload["source"], "training")
        self.assertEqual(payload["fields"], {"step": 1})
        self.assertEqual(payload["message"], "Application event")


class MetricsTests(BufferIsolationMixin, SimpleTestCase):
    def test_prometheus_text_has_counters_and_cumulative_histograms(self):
        telemetry.metrics.inc("modelanvil_http_requests_total", {"method": "GET", "route": '/a"b', "status": "2xx"})
        telemetry.metrics.inc("modelanvil_http_requests_total", {"method": "GET", "route": '/a"b', "status": "2xx"})
        telemetry.metrics.observe("modelanvil_http_request_duration_seconds", 0.02, {"route": "/a"})
        telemetry.metrics.observe("modelanvil_http_request_duration_seconds", 500, {"route": "/a"})
        text = telemetry.metrics.render()
        self.assertIn('modelanvil_http_requests_total{method="GET",route="/a\\"b",status="2xx"} 2', text)
        self.assertIn("# TYPE modelanvil_http_request_duration_seconds histogram", text)
        self.assertIn('modelanvil_http_request_duration_seconds_bucket{route="/a",le="0.01"} 0', text)
        self.assertIn('modelanvil_http_request_duration_seconds_bucket{route="/a",le="0.025"} 1', text)
        self.assertIn('modelanvil_http_request_duration_seconds_bucket{route="/a",le="120"} 1', text)
        self.assertIn('modelanvil_http_request_duration_seconds_bucket{route="/a",le="+Inf"} 2', text)
        self.assertIn('modelanvil_http_request_duration_seconds_count{route="/a"} 2', text)

    def test_percentile_and_rate(self):
        self.assertIsNone(inference_telemetry.percentile([], 50))
        self.assertEqual(inference_telemetry.percentile([4, 1, 3, 2], 50), 2)
        self.assertEqual(inference_telemetry.percentile([4, 1, 3, 2], 95), 4)
        self.assertEqual(inference_telemetry.tokens_per_second({"completion_tokens": 50}, 2.0), 25)
        self.assertIsNone(inference_telemetry.tokens_per_second({"completion_tokens": 50}, 0))
        self.assertIsNone(inference_telemetry.tokens_per_second({"completion_tokens": True}, 1))


@override_settings(ALLOWED_HOSTS=["testserver"])
class ObservabilityApiTests(BufferIsolationMixin, TestCase):
    def setUp(self):
        super().setUp()
        self.client = APIClient()
        self.one = Tenant.objects.create(slug="obs-one", name="One")
        self.two = Tenant.objects.create(slug="obs-two", name="Two")
        self.owner = self.auth(self.one, Role.OWNER)
        self.viewer = self.auth(self.one, Role.VIEWER)
        self.stranger = self.auth(self.two, Role.OWNER)
        team = Team.objects.create(tenant_id=self.one.pk, name="Team", slug="team")
        self.project = Project.objects.create(tenant_id=self.one.pk, team=team, name="A", slug="a")
        tokenizer = TokenizerVersion.objects.create(tenant_id=self.one.pk, name="tok", vocabulary_size=64)
        self.model = Model.objects.create(tenant_id=self.one.pk, name="tiny")
        self.version = ModelVersion.objects.create(tenant_id=self.one.pk, model=self.model, revision_no=2,
                                                   tokenizer=tokenizer, architecture_ref="cpu-character-sft")
        self.tokenizer = tokenizer
        self.pool = WorkerPool.objects.create(tenant_id=self.one.pk, name="cpu", queue_name="cpu")

    @staticmethod
    def auth(tenant, role):
        secret, digest = generate_api_key()
        ApiKey.objects.create(tenant=tenant, name=f"{role}", role=role, secret_hash=digest)
        return {"HTTP_AUTHORIZATION": f"Bearer {secret}"}

    def test_requests_are_timed_and_logged_for_their_tenant_only(self):
        self.client.get("/api/v1/jobs/", **self.owner)
        response = self.client.get("/api/v1/observability/logs/?source=http", **self.viewer)
        self.assertEqual(response.status_code, 200, response.data)
        http = response.data["results"]
        self.assertEqual(len(http), 1)
        self.assertEqual(http[0]["fields"]["method"], "GET")
        self.assertEqual(http[0]["fields"]["status"], 200)
        self.assertNotIn("observability/logs", json.dumps(response.data))
        self.assertFalse(response.data["includes_system"])
        other = self.client.get("/api/v1/observability/logs/?source=http", **self.stranger)
        self.assertEqual(other.data["results"], [])
        self.assertEqual(http[0]["fields"]["route"], "/api/v1/jobs/")
        self.assertEqual(telemetry.metrics.counter_value(
            "modelanvil_http_requests_total", {"method": "GET", "route": "/api/v1/jobs/", "status": "2xx"}), 1)

    def system_messages(self, headers):
        response = self.client.get("/api/v1/observability/logs/?source=system", **headers)
        self.assertEqual(response.status_code, 200, response.content)
        return response.data["includes_system"], [e["message"] for e in response.data["results"]]

    def test_system_entries_need_platform_staff_when_there_are_several_workspaces(self):
        telemetry.emit("system", "Process started")
        self.assertEqual(self.system_messages(self.viewer), (False, []))
        # A workspace owner must not see process-wide entries caused by other workspaces.
        self.assertEqual(self.system_messages(self.owner), (False, []))
        self.assertEqual(self.system_messages(self.stranger), (False, []))
        staff = User.objects.create_user(email="ops@example.com", password="unused-password-1", is_staff=True)
        Membership.objects.create(tenant=self.two, user=staff, role=Role.ADMIN)
        secret, digest = generate_api_key()
        ApiKey.objects.create(tenant=self.two, name="ops", role=Role.ADMIN, secret_hash=digest, created_by=staff)
        self.assertEqual(self.system_messages({"HTTP_AUTHORIZATION": f"Bearer {secret}"}), (True, ["Process started"]))

    def test_single_workspace_admin_sees_system_entries(self):
        self.two.delete()
        telemetry.emit("system", "Process started")
        self.assertEqual(self.system_messages(self.viewer), (False, []))
        self.assertEqual(self.system_messages(self.owner), (True, ["Process started"]))

    def test_logs_reject_bad_parameters(self):
        self.assertEqual(self.client.get("/api/v1/observability/logs/?after=x", **self.viewer).status_code, 400)
        self.assertEqual(self.client.get("/api/v1/observability/logs/?source=nope", **self.viewer).status_code, 400)
        self.assertEqual(self.client.get("/api/v1/observability/logs/").status_code, 401)

    def test_status_changes_and_training_steps_become_events(self):
        job = Job.objects.create(tenant_id=self.one.pk, pool=self.pool, name="train tiny")
        job.status = Job.Status.RUNNING
        job.save()
        job.status = Job.Status.FAILED
        job.save()
        run = TrainingRun.objects.create(tenant_id=self.one.pk, recipe_type=TrainingRun.RecipeType.FULL_SFT,
                                         tokenizer_version=self.tokenizer, total_steps=4)
        run.current_step, run.latest_loss = 2, 0.75
        run.save()
        run.save()  # no change, no event
        messages = [(e["level"], e["message"]) for e in telemetry.buffer.snapshot()[0] if e["source"] != "http"]
        self.assertEqual(messages, [
            ("INFO", "Job created (queued)"), ("INFO", "Job running"), ("ERROR", "Job failed"),
            ("INFO", "Training run created (pending)"), ("INFO", "Training step 2/4"),
        ])
        step = telemetry.buffer.snapshot()[0][-1]
        self.assertEqual(step["fields"]["loss"], 0.75)
        self.assertEqual(step["tenant"], str(self.one.pk))
        self.assertEqual(telemetry.metrics.counter_value("modelanvil_run_transitions_total", {"kind": "Job", "status": "failed"}), 1)

    def make_request(self, *, status="completed", elapsed=2.0, completion=40, minutes_ago=10, version=True):
        record = InferenceRequest.all_objects.create(
            tenant_id=self.one.pk, project=self.project, model_version=self.version if version else None,
            provider_snapshot={} if version else {"provider": "x"}, principal_id="p", input_digest="d" * 64,
            status=status, elapsed_seconds=elapsed, usage={"prompt_tokens": 10, "completion_tokens": completion})
        InferenceRequest.all_objects.filter(pk=record.pk).update(created_at=timezone.now() - timedelta(minutes=minutes_ago))
        return record

    def test_inference_metrics_summarize_latency_throughput_and_errors(self):
        self.make_request(elapsed=1.0, completion=50)
        self.make_request(elapsed=2.0, completion=40)
        self.make_request(elapsed=4.0, completion=20, minutes_ago=40)
        self.make_request(status="failed", elapsed=None, completion=0, minutes_ago=40)
        self.make_request(version=False, elapsed=1.0, completion=10)
        self.make_request(minutes_ago=60 * 30)  # outside 24h
        response = self.client.get("/api/v1/observability/inference/?window=1h", **self.viewer)
        self.assertEqual(response.status_code, 200, response.data)
        summary = response.data["summary"]
        self.assertEqual(summary["requests"], 5)
        self.assertEqual(summary["failed"], 1)
        self.assertEqual(summary["error_rate"], 0.2)
        self.assertEqual(summary["latency_p50_s"], 1.0)
        self.assertEqual(summary["latency_p95_s"], 4.0)
        self.assertEqual(summary["completion_tokens"], 120)
        self.assertEqual(summary["tokens_per_second_avg"], round((50 + 20 + 5 + 10) / 4, 2))
        self.assertEqual(len(response.data["series"]), 12)
        self.assertEqual(sum(b["requests"] for b in response.data["series"]), 5)
        labels = {row["label"]: row["requests"] for row in response.data["by_model"]}
        self.assertEqual(labels, {"tiny r2": 4, "External provider": 1})
        self.assertEqual(self.client.get("/api/v1/observability/inference/?window=1h", **self.stranger).data["summary"]["requests"], 0)
        self.assertEqual(self.client.get("/api/v1/observability/inference/?window=2y", **self.viewer).status_code, 400)

    def test_inference_completion_event(self):
        record = self.make_request()
        inference_telemetry.record_completion(record, "completed", {"usage": {"prompt_tokens": 3, "completion_tokens": 30},
                                                                    "elapsed_seconds": 1.5}, provider=False, device="cpu")
        entry = telemetry.buffer.snapshot()[0][-1]
        self.assertEqual(entry["message"], "Chat completion completed")
        self.assertEqual(entry["fields"]["tokens_per_second"], 20.0)
        self.assertEqual(entry["fields"]["model"], "tiny r2")
        self.assertEqual(entry["project"], str(self.project.pk))
        self.assertEqual(telemetry.metrics.counter_value("modelanvil_inference_completion_tokens_total", {"runtime": "local"}), 30)

    def test_timeline_lists_runs_and_unbacked_jobs_as_spans(self):
        worker = Worker.objects.create(tenant_id=self.one.pk, name="w", pool=self.pool, slots=1)
        job = Job.objects.create(tenant_id=self.one.pk, pool=self.pool, name="export gguf", status=Job.Status.SUCCEEDED)
        JobAttempt.objects.create(tenant_id=self.one.pk, job=job, worker=worker, fencing_token="t",
                                  status=JobAttempt.Status.SUCCEEDED, progress=1.0, completed_at=timezone.now())
        backing = Job.objects.create(tenant_id=self.one.pk, pool=self.pool, name="backing", status=Job.Status.RUNNING)
        TrainingRun.objects.create(tenant_id=self.one.pk, recipe_type=TrainingRun.RecipeType.LORA_ADAPTER, job=backing,
                                   tokenizer_version=self.tokenizer, status=TrainingRun.Status.RUNNING,
                                   total_steps=10, current_step=5, started_at=timezone.now())
        response = self.client.get("/api/v1/observability/timeline/?window=24h", **self.viewer)
        self.assertEqual(response.status_code, 200, response.data)
        kinds = {(item["kind"], item["label"]): item for item in response.data["results"]}
        self.assertEqual(set(kinds), {("job", "export gguf"), ("training", "Training · lora adapter")})
        self.assertEqual(kinds[("training", "Training · lora adapter")]["progress"], 0.5)
        self.assertIsNone(kinds[("training", "Training · lora adapter")]["ended_at"])
        self.assertIsNotNone(kinds[("job", "export gguf")]["ended_at"])
        self.assertTrue(kinds[("job", "export gguf")]["href"].startswith("#runs/job/"))
        self.assertEqual(self.client.get("/api/v1/observability/timeline/", **self.stranger).data["results"], [])


@override_settings(ALLOWED_HOSTS=["testserver"])
class PrometheusEndpointTests(BufferIsolationMixin, TestCase):
    def test_disabled_without_a_token(self):
        self.assertEqual(self.client.get("/metrics").status_code, 404)

    @override_settings(MODELANVIL_PROMETHEUS_TOKEN="scrape-secret")
    def test_needs_the_bearer_token(self):
        self.assertEqual(self.client.get("/metrics").status_code, 401)
        self.assertEqual(self.client.get("/metrics", HTTP_AUTHORIZATION="Bearer wrong").status_code, 401)
        telemetry.metrics.inc("modelanvil_training_steps_total", amount=3)
        response = self.client.get("/metrics", HTTP_AUTHORIZATION="Bearer scrape-secret")
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response["Content-Type"].startswith("text/plain; version=0.0.4"))
        self.assertIn("modelanvil_training_steps_total 3", response.content.decode())
