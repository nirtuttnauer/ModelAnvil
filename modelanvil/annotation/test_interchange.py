"""Tests for Label Studio JSON and Hugging Face datasets snapshot interchange exports (#295)."""

import json
import uuid

from django.test import TestCase

from modelanvil.annotation.interchange import export_hf_datasets, export_label_studio, provenance_state
from modelanvil.annotation.models import CumulativeSnapshot, LabelingCampaign, LabelSchema
from modelanvil.data.labeling_exports import LABEL_STUDIO, convert, detect


class InterchangeExportTests(TestCase):
    def _make_snapshot(self, kind: str, items: list[dict], classes: list[str] | None = None) -> CumulativeSnapshot:
        tenant_id = uuid.uuid4()
        schema = LabelSchema.objects.create(
            tenant_id=tenant_id,
            name=f"Schema {kind}",
            kind=kind,
            classes=classes or [],
        )
        campaign = LabelingCampaign.objects.create(
            tenant_id=tenant_id,
            name=f"Campaign {kind}",
            label_schema=schema,
            seed_mode=LabelingCampaign.SeedMode.MANUAL,
            status=LabelingCampaign.Status.ACTIVE,
        )
        return CumulativeSnapshot.objects.create(
            tenant_id=tenant_id,
            campaign=campaign,
            cycle_no=1,
            item_count=len(items),
            manifest_digest="a" * 64,
            items=items,
        )

    def test_provenance_states_remain_distinguishable(self):
        self.assertEqual(provenance_state({"decision": "accepted_without_edit"}), "accepted_without_edit")
        self.assertEqual(
            provenance_state({"decision": "corrected", "content": {"draft_prediction": {"predicted_label": "neg"}}}),
            "corrected",
        )
        self.assertEqual(provenance_state({"decision": "corrected", "content": {"text": "manual"}}), "human")
        self.assertEqual(provenance_state({"decision": "rejected"}), "rejected")
        self.assertEqual(provenance_state({"decision": "skipped"}), "skipped")
        self.assertEqual(provenance_state({"decision": "corrected", "is_adjudication": True}), "adjudicated")
        self.assertEqual(provenance_state({}), "predicted")

    def test_label_studio_export_and_roundtrip_import(self):
        snapshot = self._make_snapshot(
            "classification",
            [
                {
                    "sample_ref": "s-1",
                    "content": {
                        "text": "Great model latency.",
                        "draft_prediction": {"predicted_label": "positive", "model_version_id": "mv-1"},
                    },
                    "human_label": {"label": "positive"},
                    "decision": "accepted_without_edit",
                    "reviewer_id": "rev-1",
                    "is_blind_review": False,
                    "is_adjudication": False,
                    "cycle_approved": 1,
                },
                {
                    "sample_ref": "s-2",
                    "content": {"text": "Crashed on empty input."},
                    "human_label": {"label": "negative"},
                    "decision": "corrected",
                    "reviewer_id": "rev-2",
                    "is_blind_review": True,
                    "is_adjudication": True,
                    "cycle_approved": 1,
                },
            ],
            classes=["positive", "negative"],
        )

        exported = export_label_studio(snapshot)
        self.assertEqual(len(exported), 2)
        self.assertEqual(exported[0]["data"]["text"], "Great model latency.")
        self.assertEqual(exported[0]["annotations"][0]["result"][0]["value"]["choices"], ["positive"])
        self.assertEqual(exported[0]["annotations"][0]["meta"]["modelanvil_provenance"], "accepted_without_edit")
        self.assertEqual(exported[0]["predictions"][0]["model_version"], "mv-1")
        self.assertEqual(exported[1]["annotations"][0]["meta"]["modelanvil_provenance"], "adjudicated")
        self.assertEqual(exported[1]["predictions"], [])

        # Existing Label Studio importer reads the exported JSON cleanly
        self.assertEqual(detect(exported), LABEL_STUDIO)
        rows, _report = convert(exported, LABEL_STUDIO)
        self.assertEqual(len(rows), 2)
        self.assertEqual([r["response"] for r in rows], ["positive", "negative"])

    def test_hf_datasets_export_across_snapshot_kinds(self):
        cls_snap = self._make_snapshot(
            "classification",
            [{"sample_ref": "c-1", "content": {"text": "hello"}, "human_label": {"label": "positive"}, "decision": "corrected"}],
            classes=["positive", "negative"],
        )
        cls_bundle = export_hf_datasets(cls_snap)
        self.assertEqual(cls_bundle["format"], "hf_datasets")
        cls_rows = [json.loads(line) for line in cls_bundle["jsonl"].splitlines()]
        self.assertEqual(cls_rows, [{"cycle_approved": 1, "id": "c-1", "label": "positive", "provenance": "human", "text": "hello"}])

        gen_snap = self._make_snapshot(
            "text_generation",
            [{"sample_ref": "g-1", "content": {"prompt": "Summarize"}, "human_label": {"label": "Short summary."}, "decision": "corrected"}],
        )
        gen_rows = [json.loads(line) for line in export_hf_datasets(gen_snap)["jsonl"].splitlines()]
        self.assertEqual(gen_rows[0]["prompt"], "Summarize")
        self.assertEqual(gen_rows[0]["response"], "Short summary.")

        pref_snap = self._make_snapshot(
            "preference_ranking",
            [
                {
                    "sample_ref": "p-1",
                    "content": {"prompt": "Explain LoRA", "candidate_a": "Low-rank adapters.", "candidate_b": "Full weights."},
                    "human_label": {"label": "candidate_a"},
                    "decision": "corrected",
                }
            ],
        )
        pref_rows = [json.loads(line) for line in export_hf_datasets(pref_snap)["jsonl"].splitlines()]
        self.assertEqual(pref_rows[0]["chosen"], "Low-rank adapters.")
        self.assertEqual(pref_rows[0]["rejected"], "Full weights.")
        self.assertEqual(pref_rows[0]["preference"], "candidate_a")
