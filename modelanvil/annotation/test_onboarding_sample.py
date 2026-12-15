"""Tests for one-click bundled sample onboarding campaign (#296)."""

from django.test import TestCase

from modelanvil.annotation.campaign_engine import CampaignEngine
from modelanvil.annotation.models import AnnotationRecord, LabelingCampaign
from modelanvil.annotation.onboarding_sample import (
    SAMPLE_CLASSIFICATION_ITEMS,
    SAMPLE_PROVENANCE,
    create_sample_campaign,
)
from modelanvil.identity.models import Project, Team, Tenant


class OnboardingSampleCampaignTests(TestCase):
    def test_sample_campaign_end_to_end_without_gpu_or_network(self):
        tenant = Tenant.objects.create(slug="onboarding-sample", name="Onboarding sample")
        campaign, created = create_sample_campaign(tenant.tenant_id)
        self.assertTrue(created)
        self.assertEqual(campaign.configuration.get("provenance"), SAMPLE_PROVENANCE)
        self.assertEqual(campaign.batches.count(), 1)

        # Retries reuse the sample instead of creating duplicate related rows.
        again, created_again = create_sample_campaign(tenant.tenant_id)
        self.assertFalse(created_again)
        self.assertEqual(again.campaign_id, campaign.campaign_id)
        self.assertEqual(LabelingCampaign.objects.count(), 1)

        batch = campaign.batches.first()
        self.assertEqual(batch.sample_count, len(SAMPLE_CLASSIFICATION_ITEMS))
        self.assertEqual(batch.status, "reviewing")

        # Label all items and close batch to produce an exportable snapshot.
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

        # A finished sample remains the idempotent target for later clicks.
        campaign.status = LabelingCampaign.Status.COMPLETED
        campaign.save(update_fields=["status", "updated_at"])
        completed, created_again = create_sample_campaign(tenant.tenant_id)
        self.assertFalse(created_again)
        self.assertEqual(completed.campaign_id, campaign.campaign_id)
        self.assertEqual(completed.batches.count(), 1)
        self.assertEqual(completed.snapshots.count(), 1)

    def test_sample_campaign_names_are_project_scoped(self):
        tenant = Tenant.objects.create(slug="onboarding-projects", name="Onboarding projects")
        team = Team.objects.create(tenant_id=tenant.pk, name="Review", slug="review")
        first = Project.objects.create(tenant_id=tenant.pk, team=team, name="First", slug="first")
        second = Project.objects.create(tenant_id=tenant.pk, team=team, name="Second", slug="second")

        first_campaign, first_created = create_sample_campaign(tenant.pk, project=first)
        second_campaign, second_created = create_sample_campaign(tenant.pk, project=second)
        self.assertTrue(first_created)
        self.assertTrue(second_created)
        self.assertNotEqual(first_campaign.campaign_id, second_campaign.campaign_id)
        self.assertNotEqual(first_campaign.name, second_campaign.name)
        self.assertEqual(first_campaign.project_id, first.pk)
        self.assertEqual(second_campaign.project_id, second.pk)

        repeated, created = create_sample_campaign(tenant.pk, project=first)
        self.assertFalse(created)
        self.assertEqual(repeated.campaign_id, first_campaign.campaign_id)
        self.assertEqual(LabelingCampaign.objects.count(), 2)
