"""Tests for Label Studio JSON and Hugging Face datasets snapshot interchange exports (#295)."""

import json
import uuid
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import skipUnless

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

    def _assert_result_targets_exist(self, tasks):
        for task in tasks:
            for group in ("annotations", "predictions"):
                for annotation in task.get(group, []):
                    for result in annotation["result"]:
                        self.assertIn(result["to_name"], task["data"], (task["id"], group, result))

    def _hf_cases(self):
        classification = self._make_snapshot(
            "classification",
            [{"sample_ref": "c-1", "content": {"text": "hello"}, "human_label": {"label": "positive"}, "decision": "corrected"}],
            classes=["positive", "negative"],
        )
        text_generation = self._make_snapshot(
            "text_generation",
            [{"sample_ref": "g-1", "content": {"prompt": "Summarize"}, "human_label": {"label": "Short summary."}, "decision": "corrected"}],
        )
        preference = self._make_snapshot(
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
        return [
            (
                classification,
                "classification",
                [{"cycle_approved": 1, "id": "c-1", "label": "positive", "provenance": "human", "text": "hello"}],
            ),
            (
                text_generation,
                "text_generation",
                [{"cycle_approved": 1, "id": "g-1", "prompt": "Summarize", "provenance": "human", "response": "Short summary."}],
            ),
            (
                preference,
                "preference_ranking",
                [
                    {
                        "cycle_approved": 1,
                        "id": "p-1",
                        "prompt": "Explain LoRA",
                        "candidate_a": "Low-rank adapters.",
                        "candidate_b": "Full weights.",
                        "preference": "candidate_a",
                        "chosen": "Low-rank adapters.",
                        "rejected": "Full weights.",
                        "provenance": "human",
                    }
                ],
            ),
        ]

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
        self._assert_result_targets_exist(exported)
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

    def test_preference_label_studio_targets_and_roundtrip_with_or_without_prompt(self):
        snapshot = self._make_snapshot(
            "preference_ranking",
            [
                {
                    "sample_ref": "p-prompt",
                    "content": {
                        "prompt": "Which explanation is better?",
                        "candidate_a": "Candidate A",
                        "candidate_b": "Candidate B",
                        "draft_prediction": {"predicted_label": "candidate_b", "model_version_id": "mv-1"},
                    },
                    "human_label": {"label": "candidate_a"},
                    "decision": "corrected",
                },
                {
                    "sample_ref": "p-text",
                    "content": {"text": "A source supplied without a prompt field", "candidate_a": "Candidate C", "candidate_b": "Candidate D"},
                    "human_label": {"label": "candidate_b"},
                    "decision": "corrected",
                },
                {
                    "sample_ref": "p-no-source",
                    "content": {"candidate_a": "Candidate E", "candidate_b": "Candidate F"},
                    "human_label": {"label": "candidate_a"},
                    "decision": "corrected",
                },
            ],
        )

        exported = export_label_studio(snapshot)
        self._assert_result_targets_exist(exported)
        self.assertEqual(
            [task["data"]["text"] for task in exported],
            ["Which explanation is better?", "A source supplied without a prompt field", ""],
        )
        self.assertEqual(exported[0]["predictions"][0]["result"][0]["to_name"], "text")

        rows, report = convert(exported, LABEL_STUDIO)
        self.assertEqual(report["imported"], 3)
        self.assertEqual(rows[0]["prompt"], "Which explanation is better?")
        self.assertEqual(rows[0]["response"], "candidate_a")
        self.assertEqual(rows[1]["prompt"], "A source supplied without a prompt field")
        self.assertEqual(rows[1]["response"], "candidate_b")
        self.assertEqual(rows[2]["response"], "candidate_a")
        self.assertIn("Candidate E", rows[2]["prompt"])
        self.assertIn("Candidate F", rows[2]["prompt"])

    def test_hf_datasets_export_across_snapshot_kinds(self):
        for snapshot, kind, expected_rows in self._hf_cases():
            with self.subTest(kind=kind):
                bundle = export_hf_datasets(snapshot)
                self.assertEqual(bundle["format"], "hf_datasets")
                self.assertEqual(bundle["task_kind"], kind)
                self.assertEqual(bundle["rows"], expected_rows)
                expected_jsonl = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in expected_rows)
                self.assertEqual(bundle["jsonl"], expected_jsonl)
                self.assertEqual([json.loads(line) for line in bundle["jsonl"].splitlines()], expected_rows)

    @skipUnless(find_spec("datasets") is not None, "optional datasets package is not installed")
    def test_hf_jsonl_loads_with_hugging_face_datasets(self):
        from datasets import load_dataset

        for snapshot, kind, expected_rows in self._hf_cases():
            with self.subTest(kind=kind), TemporaryDirectory() as root:
                path = Path(root) / "labels.jsonl"
                path.write_text(export_hf_datasets(snapshot)["jsonl"], encoding="utf-8")
                dataset = load_dataset("json", data_files=str(path), split="train", cache_dir=root)
                self.assertEqual(set(dataset.column_names), set(expected_rows[0]))
                self.assertEqual(list(dataset), expected_rows)
