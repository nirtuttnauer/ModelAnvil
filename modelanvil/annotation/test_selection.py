"""Tests for uncertainty-based batch selection and audit-set guard (#294)."""

import uuid

from django.core.exceptions import ValidationError
from django.test import TestCase

from modelanvil.annotation.campaign_engine import CampaignEngine
from modelanvil.annotation.models import LabelingCampaign, LabelSchema
from modelanvil.annotation.selection import select_batch_samples


class UncertaintySelectionTests(TestCase):
    def test_uncertainty_selects_lowest_confidence_first_and_is_reproducible(self):
        samples = [
            {"id": "high", "text": "a", "draft_prediction": {"predicted_label": "positive", "confidence": 0.95}},
            {"id": "low", "text": "b", "draft_prediction": {"predicted_label": "positive", "confidence": 0.51}},
            {"id": "mid", "text": "c", "draft_prediction": {"predicted_label": "negative", "confidence": 0.72}},
            {"id": "unscored", "text": "d"},
        ]
        first, meta = select_batch_samples(samples, policy="uncertainty", limit=2, seed=42)
        second, _ = select_batch_samples(samples, policy="uncertainty", limit=2, seed=42)

        self.assertEqual([s["id"] for s in first], ["low", "mid"])
        self.assertEqual([s["id"] for s in second], ["low", "mid"])
        self.assertEqual(meta["policy"], "uncertainty")
        self.assertEqual(meta["candidate_count"], 4)
        self.assertEqual(meta["scored_count"], 3)
        self.assertEqual(meta["selected_count"], 2)

    def test_uncertainty_refused_for_audit_batches(self):
        samples = [{"id": "s-1", "text": "a", "draft_prediction": {"confidence": 0.52}}]
        with self.assertRaises(ValidationError):
            select_batch_samples(samples, policy="uncertainty", is_audit=True)

    def test_campaign_engine_records_selection_metadata_on_batch(self):
        tenant_id = uuid.uuid4()
        schema = LabelSchema.objects.create(
            tenant_id=tenant_id,
            name="Uncertainty Schema",
            kind=LabelSchema.Kind.CLASSIFICATION,
            classes=["positive", "negative"],
        )
        campaign = LabelingCampaign.objects.create(
            tenant_id=tenant_id,
            name="Uncertainty Campaign",
            label_schema=schema,
            seed_mode=LabelingCampaign.SeedMode.MANUAL,
            status=LabelingCampaign.Status.ACTIVE,
        )
        samples = [
            {"id": "s-high", "text": "clear", "draft_prediction": {"predicted_label": "positive", "confidence": 0.98}},
            {"id": "s-low", "text": "ambiguous", "draft_prediction": {"predicted_label": "positive", "confidence": 0.52}},
            {"id": "s-mid", "text": "mixed", "draft_prediction": {"predicted_label": "negative", "confidence": 0.68}},
        ]
        batch = CampaignEngine().start_batch(
            campaign,
            samples,
            selection_policy="uncertainty",
            batch_limit=2,
            selection_seed=7,
        )
        self.assertEqual(batch.sample_count, 2)
        self.assertEqual(batch.draft_configuration["selection"]["policy"], "uncertainty")
        self.assertEqual(batch.draft_configuration["selection"]["seed"], 7)
        self.assertEqual(list(batch.tasks.order_by("id").values_list("sample_ref", flat=True)), ["s-low", "s-mid"])
