"""Tests for live review throughput computation (#298)."""

from datetime import timedelta
import uuid

from django.test import TestCase
from django.utils import timezone

from modelanvil.annotation.models import (
    AnnotationRecord,
    AnnotationTask,
    CampaignBatch,
    LabelingCampaign,
    LabelSchema,
)
from modelanvil.annotation.throughput import IDLE_GAP_CAP_SECONDS, IDLE_POLICY_TEXT, campaign_throughput


class ReviewThroughputTests(TestCase):
    def _make_campaign(self) -> LabelingCampaign:
        tenant_id = uuid.uuid4()
        schema = LabelSchema.objects.create(
            tenant_id=tenant_id,
            name="Sentiment",
            kind=LabelSchema.Kind.CLASSIFICATION,
            classes=["positive", "negative"],
        )
        return LabelingCampaign.objects.create(
            tenant_id=tenant_id,
            name="Throughput Campaign",
            label_schema=schema,
            seed_mode=LabelingCampaign.SeedMode.MANUAL,
            status=LabelingCampaign.Status.ACTIVE,
        )

    def test_throughput_metrics_idle_exclusion_and_cycle_trend(self):
        campaign = self._make_campaign()
        batch1 = CampaignBatch.objects.create(
            tenant_id=campaign.tenant_id,
            campaign=campaign,
            cycle_no=1,
            sample_count=3,
            approved_count=3,
        )
        t0 = timezone.now() - timedelta(hours=1)
        # 3 approved reviews: 10s gap, then 600s idle gap (excluded), then explicit 20s time_spent
        specs = [
            ("s-1", AnnotationRecord.Decision.ACCEPTED_WITHOUT_EDIT, t0, 10.0),
            ("s-2", AnnotationRecord.Decision.CORRECTED, t0 + timedelta(seconds=10), 0.0),
            ("s-3", AnnotationRecord.Decision.ACCEPTED_WITHOUT_EDIT, t0 + timedelta(seconds=610), 0.0),
        ]
        for ref, decision, ts, spent in specs:
            task = AnnotationTask.objects.create(
                tenant_id=campaign.tenant_id,
                campaign=campaign,
                batch=batch1,
                sample_ref=ref,
                content={"text": ref},
            )
            rec = AnnotationRecord.objects.create(
                tenant_id=campaign.tenant_id,
                task=task,
                revision_no=1,
                reviewer_id="rev-1",
                human_label={"label": "positive"},
                decision=decision,
                time_spent_seconds=spent,
            )
            AnnotationRecord.objects.filter(pk=rec.pk).update(created_at=ts)

        summary = campaign_throughput(campaign)
        self.assertEqual(summary["approved_count"], 3)
        self.assertEqual(summary["accepted_without_edit_count"], 2)
        self.assertAlmostEqual(summary["accepted_without_edit_rate"], 0.6667, places=4)
        # Active durations: 10.0s (explicit) and 10.0s (gap from s-1 to s-2); 600s gap excluded
        self.assertEqual(summary["median_seconds_per_approved_label"], 10.0)
        self.assertEqual(summary["labels_per_hour"], 540.0)
        self.assertEqual(summary["idle_gap_cap_seconds"], IDLE_GAP_CAP_SECONDS)
        self.assertEqual(summary["policy"], IDLE_POLICY_TEXT)
        self.assertEqual(len(summary["cycles"]), 1)
        self.assertEqual(summary["cycles"][0]["cycle_no"], 1)
        self.assertEqual(summary["cycles"][0]["labels_per_hour"], 540.0)

    def test_intervening_skipped_or_rejected_reviews_do_not_inflate_approved_gaps(self):
        campaign = self._make_campaign()
        batch = CampaignBatch.objects.create(
            tenant_id=campaign.tenant_id,
            campaign=campaign,
            cycle_no=1,
            sample_count=3,
            approved_count=2,
        )
        t0 = timezone.now() - timedelta(minutes=10)
        specs = [
            ("s-1", AnnotationRecord.Decision.ACCEPTED_WITHOUT_EDIT, t0),
            ("s-2", AnnotationRecord.Decision.SKIPPED, t0 + timedelta(seconds=15)),
            ("s-3", AnnotationRecord.Decision.CORRECTED, t0 + timedelta(seconds=30)),
        ]
        for ref, decision, ts in specs:
            task = AnnotationTask.objects.create(
                tenant_id=campaign.tenant_id,
                campaign=campaign,
                batch=batch,
                sample_ref=ref,
                content={"text": ref},
            )
            rec = AnnotationRecord.objects.create(
                tenant_id=campaign.tenant_id,
                task=task,
                revision_no=1,
                reviewer_id="rev-1",
                human_label={"label": "positive"},
                decision=decision,
                time_spent_seconds=0.0,
            )
            AnnotationRecord.objects.filter(pk=rec.pk).update(created_at=ts)

        summary = campaign_throughput(campaign)
        self.assertEqual(summary["reviewed_count"], 3)
        self.assertEqual(summary["approved_count"], 2)
        # Gap for s-3 is measured from s-2 (15s), not s-1 (30s)
        self.assertEqual(summary["median_seconds_per_approved_label"], 15.0)
        self.assertEqual(summary["labels_per_hour"], 240.0)

    def test_reviews_count_the_latest_decision_per_task_not_every_revision(self):
        campaign = self._make_campaign()
        batch = CampaignBatch.objects.create(tenant_id=campaign.tenant_id, campaign=campaign,
            cycle_no=1, sample_count=1, approved_count=1)
        task = AnnotationTask.objects.create(tenant_id=campaign.tenant_id, campaign=campaign,
            batch=batch, sample_ref="same-sample", content={"text": "same"})
        started = timezone.now() - timedelta(minutes=1)
        for revision, decision, seconds, spent in (
            (1, AnnotationRecord.Decision.ACCEPTED_WITHOUT_EDIT, 0, 10.0),
            (2, AnnotationRecord.Decision.CORRECTED, 20, 30.0),
        ):
            record = AnnotationRecord.objects.create(tenant_id=campaign.tenant_id, task=task,
                revision_no=revision, reviewer_id="rev-1", human_label={"label": "positive"},
                decision=decision, time_spent_seconds=spent)
            AnnotationRecord.objects.filter(pk=record.pk).update(created_at=started + timedelta(seconds=seconds))

        summary = campaign_throughput(campaign)
        self.assertEqual(summary["reviewed_count"], 1)
        self.assertEqual(summary["approved_count"], 1)
        self.assertEqual(summary["accepted_without_edit_count"], 0)
        self.assertEqual(summary["accepted_without_edit_rate"], 0.0)
        self.assertEqual(summary["median_seconds_per_approved_label"], 30.0)
        self.assertEqual(summary["total_active_seconds"], 40.0)
        self.assertEqual(summary["labels_per_hour"], 90.0)

    def test_skipped_effort_and_long_explicit_dwell_remain_active(self):
        campaign = self._make_campaign()
        batch = CampaignBatch.objects.create(tenant_id=campaign.tenant_id, campaign=campaign,
            cycle_no=1, sample_count=2, approved_count=1)
        started = timezone.now() - timedelta(minutes=10)
        for ref, decision, seconds, spent in (
            ("approved", AnnotationRecord.Decision.CORRECTED, 0, 400.0),
            ("skipped", AnnotationRecord.Decision.SKIPPED, 410, 10.0),
        ):
            task = AnnotationTask.objects.create(tenant_id=campaign.tenant_id, campaign=campaign,
                batch=batch, sample_ref=ref, content={"text": ref})
            record = AnnotationRecord.objects.create(tenant_id=campaign.tenant_id, task=task,
                revision_no=1, reviewer_id="rev-1", human_label={"label": "positive"},
                decision=decision, time_spent_seconds=spent)
            AnnotationRecord.objects.filter(pk=record.pk).update(created_at=started + timedelta(seconds=seconds))

        summary = campaign_throughput(campaign)
        self.assertEqual(summary["reviewed_count"], 2)
        self.assertEqual(summary["approved_count"], 1)
        self.assertEqual(summary["median_seconds_per_approved_label"], 400.0)
        self.assertEqual(summary["total_active_seconds"], 410.0)
        self.assertEqual(summary["labels_per_hour"], 8.8)
