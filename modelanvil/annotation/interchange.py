"""Interchange exporters for approved annotation snapshots (Label Studio JSON & HF datasets)."""

from __future__ import annotations

import json
from typing import Any

from modelanvil.annotation.models import CumulativeSnapshot

EXPORT_FORMATS = ("modelanvil", "label_studio", "hf_datasets", "hf_jsonl")


def provenance_state(item: dict[str, Any]) -> str:
    """Map a snapshot item's review metadata to a distinguishable provenance state."""
    if item.get("is_adjudication"):
        return "adjudicated"
    decision = str(item.get("decision") or "").strip().lower()
    if decision in ("accepted_without_edit", "rejected", "skipped"):
        return decision
    if decision == "corrected":
        content = item.get("content") if isinstance(item.get("content"), dict) else {}
        return "corrected" if content.get("draft_prediction") else "human"
    return "predicted"


def _source_text(content: dict[str, Any]) -> str:
    for key in ("text", "prompt", "input"):
        value = content.get(key)
        if isinstance(value, str) and value:
            return value
    return ""


def _label_studio_result(kind: str, label: Any) -> list[dict[str, Any]]:
    if label is None or label == "":
        return []
    if kind in ("classification", "preference_ranking"):
        return [
            {
                "from_name": "label",
                "to_name": "text",
                "type": "choices",
                "value": {"choices": [str(label)]},
            }
        ]
    if kind == "text_generation":
        return [
            {
                "from_name": "response",
                "to_name": "text",
                "type": "textarea",
                "value": {"text": [str(label)]},
            }
        ]
    if kind == "ner_span" and isinstance(label, list):
        results: list[dict[str, Any]] = []
        for span in label:
            if not isinstance(span, dict):
                continue
            results.append(
                {
                    "from_name": "entities",
                    "to_name": "text",
                    "type": "labels",
                    "value": {
                        "start": span.get("start"),
                        "end": span.get("end"),
                        "labels": [str(span.get("label", ""))],
                    },
                }
            )
        return results
    return [
        {
            "from_name": "label",
            "to_name": "text",
            "type": "textarea",
            "value": {"text": [json.dumps(label, sort_keys=True)]},
        }
    ]


def _schema_info(snapshot: CumulativeSnapshot) -> tuple[str, list[str]]:
    schema = getattr(snapshot.campaign, "label_schema", None)
    if isinstance(schema, dict):
        return str(schema.get("kind") or "classification"), list(schema.get("classes") or [])
    if schema is not None:
        return str(getattr(schema, "kind", None) or "classification"), list(getattr(schema, "classes", None) or [])
    return "classification", []


def export_label_studio(snapshot: CumulativeSnapshot) -> list[dict[str, Any]]:
    """Export an approved snapshot as a Label Studio JSON task list."""
    kind, _ = _schema_info(snapshot)
    tasks: list[dict[str, Any]] = []

    for idx, item in enumerate(snapshot.items or [], start=1):
        content = item.get("content") if isinstance(item.get("content"), dict) else {}
        data = {k: v for k, v in content.items() if k != "draft_prediction"}
        data["sample_ref"] = item.get("sample_ref", f"sample-{idx}")
        # Every Label Studio result targets ``text``, including preference choices.
        # Keep an existing source field, otherwise mirror the prompt/input used by
        # the other exporters so imported tasks always have a valid target.
        data.setdefault("text", _source_text(content))

        human_label = (item.get("human_label") or {}).get("label")
        provenance = provenance_state(item)
        annotation_entry: dict[str, Any] = {
            "id": idx,
            "result": _label_studio_result(kind, human_label),
            "meta": {
                "modelanvil_provenance": provenance,
                "decision": item.get("decision"),
                "reviewer_id": item.get("reviewer_id"),
                "is_blind_review": bool(item.get("is_blind_review")),
                "is_adjudication": bool(item.get("is_adjudication")),
                "cycle_approved": item.get("cycle_approved"),
                "snapshot_id": str(snapshot.snapshot_id),
                "manifest_digest": snapshot.manifest_digest,
            },
        }

        predictions: list[dict[str, Any]] = []
        draft = content.get("draft_prediction")
        if isinstance(draft, dict) and "predicted_label" in draft:
            predictions.append(
                {
                    "model_version": str(draft.get("model_version_id") or "modelanvil-draft"),
                    "result": _label_studio_result(kind, draft.get("predicted_label")),
                }
            )

        tasks.append(
            {
                "id": idx,
                "data": data,
                "annotations": [annotation_entry],
                "predictions": predictions,
            }
        )

    return tasks


def export_hf_datasets(snapshot: CumulativeSnapshot) -> dict[str, Any]:
    """Export an approved snapshot as a Hugging Face datasets-compatible JSONL bundle."""
    kind, classes = _schema_info(snapshot)
    rows: list[dict[str, Any]] = []

    for idx, item in enumerate(snapshot.items or [], start=1):
        content = item.get("content") if isinstance(item.get("content"), dict) else {}
        human_label = (item.get("human_label") or {}).get("label")
        base: dict[str, Any] = {
            "id": str(item.get("sample_ref", f"sample-{idx}")),
            "provenance": provenance_state(item),
            "cycle_approved": item.get("cycle_approved", snapshot.cycle_no),
        }

        if kind == "classification":
            rows.append({**base, "text": _source_text(content), "label": str(human_label or "")})
        elif kind == "text_generation":
            rows.append({**base, "prompt": _source_text(content), "response": str(human_label or "")})
        elif kind == "preference_ranking":
            cand_a = str(content.get("candidate_a") or "")
            cand_b = str(content.get("candidate_b") or "")
            pref = str(human_label or "")
            chosen = cand_a if pref == "candidate_a" else cand_b if pref == "candidate_b" else ""
            rejected = cand_b if pref == "candidate_a" else cand_a if pref == "candidate_b" else ""
            rows.append(
                {
                    **base,
                    "prompt": _source_text(content),
                    "candidate_a": cand_a,
                    "candidate_b": cand_b,
                    "preference": pref,
                    "chosen": chosen,
                    "rejected": rejected,
                }
            )
        elif kind == "ner_span":
            rows.append({**base, "text": _source_text(content), "spans": human_label if isinstance(human_label, list) else []})
        else:
            rows.append({**base, "text": _source_text(content), "label": human_label})

    jsonl = "\n".join(json.dumps(row, ensure_ascii=False, sort_keys=True) for row in rows)
    if jsonl:
        jsonl += "\n"

    return {
        "format": "hf_datasets",
        "task_kind": kind,
        "snapshot_id": str(snapshot.snapshot_id),
        "cycle_no": snapshot.cycle_no,
        "manifest_digest": snapshot.manifest_digest,
        "dataset_info": {
            "task_kind": kind,
            "num_examples": len(rows),
            "classes": classes,
            "snapshot_id": str(snapshot.snapshot_id),
            "manifest_digest": snapshot.manifest_digest,
        },
        "rows": rows,
        "jsonl": jsonl,
    }
