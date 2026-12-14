"""Live review throughput metrics for labeling campaigns (#298)."""

from __future__ import annotations

from collections import defaultdict
from statistics import median
from typing import Any

from modelanvil.annotation.models import AnnotationRecord, LabelingCampaign

IDLE_GAP_CAP_SECONDS = 300.0
IDLE_POLICY_TEXT = "Gaps over 5 min between consecutive reviews by the same reviewer are excluded as idle time."
APPROVED_DECISIONS = {
    AnnotationRecord.Decision.ACCEPTED_WITHOUT_EDIT,
    AnnotationRecord.Decision.CORRECTED,
}


def _active_durations(records: list[AnnotationRecord]) -> list[float]:
    """Return active per-approved-review durations in seconds, excluding idle gaps > IDLE_GAP_CAP_SECONDS."""
    durations: list[float] = []
    last_by_reviewer: dict[str, Any] = {}
    for rec in records:
        if rec.decision in APPROVED_DECISIONS:
            if rec.time_spent_seconds and rec.time_spent_seconds > 0:
                if rec.time_spent_seconds <= IDLE_GAP_CAP_SECONDS:
                    durations.append(float(rec.time_spent_seconds))
            else:
                prev = last_by_reviewer.get(rec.reviewer_id)
                if prev is not None and rec.created_at and prev.created_at:
                    gap = (rec.created_at - prev.created_at).total_seconds()
                    if 0 < gap <= IDLE_GAP_CAP_SECONDS:
                        durations.append(gap)
        last_by_reviewer[rec.reviewer_id] = rec
    return durations


def _summarize(records: list[AnnotationRecord]) -> dict[str, Any]:
    approved = [r for r in records if r.decision in APPROVED_DECISIONS]
    accepted = sum(1 for r in approved if r.decision == AnnotationRecord.Decision.ACCEPTED_WITHOUT_EDIT)
    approved_count = len(approved)
    accepted_rate = round(accepted / approved_count, 4) if approved_count else None

    durations = _active_durations(records)
    median_seconds = round(median(durations), 2) if durations else None
    total_active_seconds = sum(durations)
    labels_per_hour = round(len(durations) / (total_active_seconds / 3600.0), 1) if total_active_seconds > 0 else None

    return {
        "reviewed_count": len(records),
        "approved_count": approved_count,
        "accepted_without_edit_count": accepted,
        "accepted_without_edit_rate": accepted_rate,
        "labels_per_hour": labels_per_hour,
        "median_seconds_per_approved_label": median_seconds,
    }


def campaign_throughput(campaign: LabelingCampaign) -> dict[str, Any]:
    """Compute live review throughput and per-cycle trend from existing AnnotationRecord rows."""
    records = list(
        AnnotationRecord.objects.filter(task__campaign=campaign)
        .select_related("task__batch")
        .order_by("created_at", "record_id")
    )
    by_cycle: dict[int, list[AnnotationRecord]] = defaultdict(list)
    for rec in records:
        by_cycle[rec.task.batch.cycle_no].append(rec)

    cycles = [
        {"cycle_no": cycle_no, **_summarize(by_cycle[cycle_no])}
        for cycle_no in sorted(by_cycle)
    ]
    overall = _summarize(records)
    return {
        **overall,
        "idle_gap_cap_seconds": IDLE_GAP_CAP_SECONDS,
        "policy": IDLE_POLICY_TEXT,
        "cycles": cycles,
    }
