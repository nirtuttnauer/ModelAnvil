"""Fencing, egress and admission guards of the durable claim → renew → commit protocol."""
from datetime import timedelta

from django.core.exceptions import ValidationError
from django.conf import settings
from django.test import TestCase
from django.utils import timezone

from modelanvil.identity.models import Tenant
from modelanvil.jobs.models import (
    Job,
    JobAttempt,
    OutboxEvent,
    Worker,
    WorkerPool,
    _worker_matches,
    claim_job,
    commit_result,
    publish_outbox_batch,
    reconcile_expired_leases,
    renew_lease,
)


class LeaseProtocolTests(TestCase):
    def setUp(self):
        self.tenant = Tenant.objects.create(slug="lease-protocol", name="Lease Protocol")
        self.pool = WorkerPool.objects.create(tenant_id=self.tenant.pk, name="cpu")
        self.worker = Worker.objects.create(tenant_id=self.tenant.pk, pool=self.pool, name="w1", slots=1)
        self.job = Job.objects.create(tenant_id=self.tenant.pk, pool=self.pool, name="task", max_attempts=2)

    def claim(self, worker=None, job=None):
        descriptor = claim_job(worker or self.worker, job or self.job)
        self.assertIsNotNone(descriptor)
        return JobAttempt.objects.get(attempt_id=descriptor["attempt_id"]), descriptor["fencing_token"]

    def refresh(self, *objects):
        for obj in objects:
            obj.refresh_from_db()

    def test_claim_descriptor_reserves_a_slot_and_counts_the_attempt(self):
        descriptor = claim_job(self.worker, self.job)
        self.refresh(self.job, self.worker)
        self.assertEqual(descriptor["job_id"], str(self.job.job_id))
        self.assertEqual(descriptor["slots_reserved"], 1)
        self.assertEqual(descriptor["result_egress"], WorkerPool.ResultEgress.ENVELOPE)
        self.assertEqual(len(descriptor["fencing_token"]), 32)
        self.assertEqual(self.job.status, Job.Status.RUNNING)
        self.assertEqual(self.job.claimed_by_id, self.worker.pk)
        self.assertEqual(self.job.fencing_token, descriptor["fencing_token"])
        self.assertEqual(self.job.attempt_count, 1)
        self.assertEqual(self.worker.slots, 0)
        self.assertIsNone(claim_job(self.worker, self.job), "a running job cannot be claimed twice")

    def test_each_claim_gets_a_fresh_fencing_token(self):
        attempt, first = self.claim()
        JobAttempt.objects.filter(pk=attempt.pk).update(lease_expires_at=timezone.now() - timedelta(seconds=1))
        self.assertEqual(reconcile_expired_leases(), 1)
        _, second = self.claim()
        self.assertNotEqual(first, second)

    def test_renew_and_commit_refuse_a_wrong_token_on_a_live_attempt(self):
        attempt, token = self.claim()
        self.assertFalse(renew_lease(attempt, "0" * 32, progress=0.5))
        self.assertFalse(commit_result(attempt, "0" * 32, JobAttempt.Status.SUCCEEDED, result_envelope={"x": 1}))
        self.refresh(attempt, self.job, self.worker)
        self.assertEqual(attempt.status, JobAttempt.Status.RUNNING)
        self.assertEqual(attempt.progress, 0.0)
        self.assertEqual(self.job.status, Job.Status.RUNNING)
        self.assertEqual(self.worker.slots, 0)
        self.assertTrue(attempt.is_stale("0" * 32))
        self.assertFalse(attempt.is_stale(token))

    def test_renewal_extends_the_lease_reports_progress_and_desired_action(self):
        attempt, token = self.claim()
        JobAttempt.objects.filter(pk=attempt.pk).update(lease_expires_at=timezone.now() + timedelta(seconds=5))
        Job.objects.filter(pk=self.job.pk).update(desired_action=Job.DesiredAction.CANCEL)
        attempt.refresh_from_db()
        before = attempt.lease_expires_at
        self.assertTrue(renew_lease(attempt, token, progress=0.25))
        self.assertGreater(attempt.lease_expires_at, before)
        self.assertEqual(attempt.desired_action, Job.DesiredAction.CANCEL)
        self.refresh(self.job)
        self.assertEqual(self.job.lease_expires_at, attempt.lease_expires_at)
        attempt.refresh_from_db()
        self.assertEqual(attempt.progress, 0.25)
        self.assertFalse(attempt.lease_expired())

    def test_renew_and_commit_refuse_when_the_job_was_reassigned(self):
        attempt, token = self.claim()
        Job.objects.filter(pk=self.job.pk).update(fencing_token="f" * 32)
        self.assertFalse(renew_lease(attempt, token))
        self.assertFalse(commit_result(attempt, token, JobAttempt.Status.SUCCEEDED, result_envelope={}))
        Job.objects.filter(pk=self.job.pk).update(fencing_token=token, status=Job.Status.QUEUED)
        self.assertFalse(renew_lease(attempt, token), "a job that is no longer running cannot be renewed")

    def test_finished_attempt_cannot_commit_again(self):
        attempt, token = self.claim()
        self.assertTrue(commit_result(attempt, token, JobAttempt.Status.FAILED, error="boom"))
        self.assertFalse(commit_result(attempt, token, JobAttempt.Status.SUCCEEDED, result_envelope={"ok": 1}))
        self.refresh(attempt, self.job, self.worker)
        self.assertEqual(attempt.status, JobAttempt.Status.FAILED)
        self.assertEqual(attempt.error, "boom")
        self.assertEqual(self.job.status, Job.Status.FAILED)
        self.assertTrue(self.job.is_terminal)
        self.assertEqual(self.job.fencing_token, "")
        self.assertIsNone(self.job.claimed_by_id)
        self.assertEqual(self.worker.slots, 1, "the slot is released exactly once")

    def test_interrupted_commit_maps_to_interrupted_or_cancelled_job(self):
        attempt, token = self.claim()
        self.assertTrue(commit_result(attempt, token, JobAttempt.Status.INTERRUPTED))
        self.refresh(self.job)
        self.assertEqual(self.job.status, Job.Status.INTERRUPTED)
        self.assertFalse(self.job.is_terminal, "an interruption can still be resumed")

        job = Job.objects.create(tenant_id=self.tenant.pk, pool=self.pool, name="cancel me")
        attempt, token = self.claim(job=job)
        Job.objects.filter(pk=job.pk).update(desired_action=Job.DesiredAction.CANCEL)
        self.assertTrue(commit_result(attempt, token, JobAttempt.Status.INTERRUPTED))
        job.refresh_from_db()
        self.assertEqual(job.status, Job.Status.CANCELLED)

    def test_metadata_only_pool_refuses_result_content_but_accepts_bare_status(self):
        WorkerPool.objects.filter(pk=self.pool.pk).update(result_egress=WorkerPool.ResultEgress.METADATA_ONLY)
        attempt, token = self.claim()
        with self.assertRaisesMessage(ValidationError, "forbidden by the pool egress policy"):
            commit_result(attempt, token, JobAttempt.Status.SUCCEEDED, result_envelope={"text": "private"})
        with self.assertRaisesMessage(ValidationError, "forbidden by the pool egress policy"):
            commit_result(attempt, token, JobAttempt.Status.FAILED, error="private stack trace")
        self.refresh(attempt)
        self.assertEqual(attempt.status, JobAttempt.Status.RUNNING)
        self.assertTrue(commit_result(attempt, token, JobAttempt.Status.SUCCEEDED))
        self.refresh(attempt, self.job)
        self.assertIsNone(attempt.result_envelope)
        self.assertEqual(self.job.status, Job.Status.SUCCEEDED)

    def test_drain_request_is_acknowledged_instead_of_claiming(self):
        Worker.objects.filter(pk=self.worker.pk).update(drain_requested=True)
        self.assertIsNone(claim_job(self.worker, self.job))
        self.refresh(self.worker, self.job)
        self.assertIsNotNone(self.worker.drain_acknowledged_at)
        self.assertEqual(self.job.status, Job.Status.QUEUED)

    def test_claim_without_a_job_picks_highest_priority_then_oldest(self):
        Job.objects.filter(pk=self.job.pk).update(priority=0)
        urgent = Job.objects.create(tenant_id=self.tenant.pk, pool=self.pool, name="urgent", priority=5)
        Job.objects.create(tenant_id=self.tenant.pk, pool=self.pool, name="also urgent", priority=5)
        descriptor = claim_job(self.worker)
        self.assertEqual(descriptor["job_id"], str(urgent.job_id))

    def test_malformed_slot_requirement_falls_back_to_one_slot(self):
        Job.objects.filter(pk=self.job.pk).update(requirements={"slots": "many"})
        self.job.refresh_from_db()
        descriptor = claim_job(self.worker, self.job)
        self.assertIsNotNone(descriptor)
        self.assertEqual(descriptor["slots_reserved"], 1)

    def test_reconciliation_fails_a_job_whose_attempts_are_exhausted(self):
        for expected in (Job.Status.QUEUED, Job.Status.FAILED):
            attempt, _ = self.claim()
            JobAttempt.objects.filter(pk=attempt.pk).update(lease_expires_at=timezone.now() - timedelta(seconds=1))
            self.assertEqual(reconcile_expired_leases(), 1)
            self.refresh(self.job, attempt)
            self.assertEqual(attempt.status, JobAttempt.Status.EXPIRED)
            self.assertEqual(attempt.error, "Worker lease expired.")
            self.assertEqual(self.job.status, expected)
        self.assertEqual(self.job.attempt_count, 2)
        self.refresh(self.worker)
        self.assertEqual(self.worker.slots, 1)

    def test_reconciliation_can_be_limited_to_named_jobs(self):
        other = Job.objects.create(tenant_id=self.tenant.pk, pool=self.pool, name="other")
        worker_two = Worker.objects.create(tenant_id=self.tenant.pk, pool=self.pool, name="w2", slots=1)
        mine, _ = self.claim()
        theirs, _ = self.claim(worker=worker_two, job=other)
        JobAttempt.objects.filter(pk__in=[mine.pk, theirs.pk]).update(lease_expires_at=timezone.now() - timedelta(seconds=1))
        self.assertEqual(reconcile_expired_leases(job_ids=[other.job_id]), 1)
        self.refresh(mine, theirs)
        self.assertEqual(mine.status, JobAttempt.Status.RUNNING)
        self.assertEqual(theirs.status, JobAttempt.Status.EXPIRED)

    def test_unset_max_attempts_uses_the_configured_default(self):
        with self.settings(MODELANVIL={**settings.MODELANVIL, "max_attempts_default": 4}):
            self.assertEqual(Job(max_attempts=0).effective_max_attempts(), 4)
        self.assertEqual(Job(max_attempts=2).effective_max_attempts(), 2)


class WorkerMatchingTests(TestCase):
    def test_requirements_must_be_an_object(self):
        self.assertFalse(_worker_matches({}, None))
        self.assertFalse(_worker_matches({}, ["gpu"]))
        self.assertTrue(_worker_matches({}, {}))

    def test_every_requirement_except_slots_must_match_exactly(self):
        caps = {"gpu_backend": "cuda", "training_runtime": "abc"}
        self.assertTrue(_worker_matches(caps, {"gpu_backend": "cuda", "slots": 4}))
        self.assertFalse(_worker_matches(caps, {"gpu_backend": "mps"}))
        self.assertFalse(_worker_matches(caps, {"missing": None, "other": 1}))

    def test_task_plugin_workers_only_take_their_own_plugin_jobs(self):
        caps = {"task_plugin": "ocr", "task_plugin_digest": "d1"}
        self.assertTrue(_worker_matches(caps, {"task_plugin": "ocr", "task_plugin_digest": "d1"}))
        self.assertFalse(_worker_matches(caps, {}), "a plugin worker refuses generic jobs")
        self.assertFalse(_worker_matches(caps, {"task_plugin": "ocr", "task_plugin_digest": "d2"}))


class OutboxBatchTests(TestCase):
    def setUp(self):
        self.tenant = Tenant.objects.create(slug="outbox-batch", name="Outbox Batch")
        for n in range(3):
            OutboxEvent.objects.create(tenant_id=self.tenant.pk, topic="t", payload={"n": n})

    def test_non_positive_limit_publishes_nothing(self):
        calls = []
        self.assertEqual(publish_outbox_batch(calls.append, limit=0), 0)
        self.assertEqual(calls, [])

    def test_limit_bounds_one_batch_and_order_is_creation_order(self):
        seen = []
        self.assertEqual(publish_outbox_batch(lambda m: seen.append(m["payload"]["n"]) or True, limit=2), 2)
        self.assertEqual(seen, [0, 1])
        self.assertEqual(publish_outbox_batch(lambda m: seen.append(m["payload"]["n"]) or True), 1)
        self.assertEqual(seen, [0, 1, 2])
        self.assertEqual(publish_outbox_batch(lambda m: True), 0)

    def test_broker_exception_keeps_the_event_retryable_with_a_bounded_error(self):
        def fail(_):
            raise RuntimeError("x" * 5000)
        self.assertEqual(publish_outbox_batch(fail), 0)
        event = OutboxEvent.all_objects.order_by("created_at").first()
        self.assertIsNone(event.published_at)
        self.assertEqual(event.attempts, 1)
        self.assertEqual(len(event.last_error), 2000)
        self.assertEqual(publish_outbox_batch(lambda m: True), 3)
        event.refresh_from_db()
        self.assertEqual(event.attempts, 2)
        self.assertEqual(event.last_error, "")
