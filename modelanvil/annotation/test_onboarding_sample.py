"""Tests for one-click bundled sample onboarding campaign (#296)."""

import uuid

from django.test import TestCase

from modelanvil.annotation.campaign_engine import CampaignEngine
from modelanvil.annotation.models import AnnotationRecord
from modelanvil.annotation.onboarding_sample import (
    SAMPLE_CLASSIFICATION_ITEMS,
    SAMPLE_PROVENANCE,
    create_sample_campaign,
)


class OnboardingSampleCampaignTests(TestCase):
    def test_sample_campaign_end_to_end_without_gpu_or_network(self):
        tenant_id = uuid.uuid4()
        campaign, created = create_sample_campaign(tenant_id)
        self.assertTrue(created)
        self.assertEqual(campaign.configuration.get("provenance"), SAMPLE_PROVENANCE)
        self.assertEqual(campaign.batches.count(), 1)

        # Calling again returns the existing active sample campaign idempotently
        again, created_again = create_sample_campaign(tenant_id)
        self.assertFalse(created_again)
        self.assertEqual(again.campaign_id, campaign.campaign_id)

        batch = campaign.batches.first()
        self.assertEqual(batch.sample_count, len(SAMPLE_CLASSIFICATION_ITEMS))
        self.assertEqual(batch.status, "reviewing")

        # Label all items and close batch to produce an exportable snapshot
        engine = CampaignEngine()
        for task in batch.tasks.all():
            self.assertEqual(task.content.get("provenance"), SAMPLE_PROVENANCE)
            engine.submit_review(
                task=task,
                reviewer_id="first-user",
                human_label={"label": "billing"},
                decision=AnnotationRecord.Decision.CORRECTED,
            )

        snapshot = engine.close_batch(batch)
        self.assertEqual(snapshot.item_count, len(SAMPLE_CLASSIFICATION_ITEMS))
        self.assertEqual(len(snapshot.items), len(SAMPLE_CLASSIFICATION_ITEMS))
