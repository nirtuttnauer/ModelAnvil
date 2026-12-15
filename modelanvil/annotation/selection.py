"""Batch sample selection policies, including lowest-confidence-first uncertainty selection (#294)."""

from __future__ import annotations

import hashlib
from typing import Any

from django.core.exceptions import ValidationError

SELECTION_POLICIES = ("manual", "uncertainty")


def sample_confidence(sample: dict[str, Any]) -> float | None:
    """Extract a numeric confidence/score from a sample's draft_prediction, if present."""
    draft = sample.get("draft_prediction")
    if not isinstance(draft, dict):
        return None
    for key in ("confidence", "score", "probability"):
        value = draft.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
    return None


def _tie_key(sample: dict[str, Any], index: int, seed: int) -> str:
    ref = str(sample.get("id") or f"idx-{index}")
    return hashlib.sha256(f"{seed}:{ref}".encode("utf-8")).hexdigest()


def select_batch_samples(
    samples: list[dict[str, Any]],
    *,
    policy: str = "manual",
    limit: int | None = None,
    is_audit: bool = False,
    seed: int = 0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Select samples for a labeling batch under the declared policy.

    Raises ValidationError if uncertainty selection is requested for an audit batch.
    """
    normalized = (policy or "manual").strip().lower()
    if normalized not in SELECTION_POLICIES:
        raise ValidationError(
            f"Unsupported selection_policy '{policy}'. Choose one of: {', '.join(SELECTION_POLICIES)}."
        )
    if is_audit and normalized == "uncertainty":
        raise ValidationError("Uncertainty selection cannot be used for representative audit batches.")

    scored_count = sum(1 for s in samples if sample_confidence(s) is not None)
    if normalized == "uncertainty":
        indexed = list(enumerate(samples))
        indexed.sort(
            key=lambda pair: (
                sample_confidence(pair[1]) is None,
                sample_confidence(pair[1]) if sample_confidence(pair[1]) is not None else float("inf"),
                _tie_key(pair[1], pair[0], seed),
            )
        )
        ordered = [sample for _, sample in indexed]
    else:
        ordered = list(samples)

    selected = ordered[:limit] if limit is not None and limit > 0 else ordered
    metadata = {
        "policy": normalized,
        "seed": seed,
        "is_audit": bool(is_audit),
        "candidate_count": len(samples),
        "scored_count": scored_count,
        "selected_count": len(selected),
    }
    return selected, metadata
