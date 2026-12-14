"""Live review throughput metrics for labeling campaigns (#298)."""

from __future__ import annotations

from collections import defaultdict
from statistics import median
from typing import Any

from modelanvil.annotation.models import AnnotationRecord, LabelingCampaign

IDLE_GAP_CAP_SECONDS = 300.0
IDLE_POLICY_TEXT = (
    "Explicit review time is active. When review time is missing, gaps up to 5 min "
    "between consecutive reviews by the same reviewer are used; longer gaps are excluded as idle time."
)
APPROVED_DECISIONS = {
    AnnotationRecord.Decision.ACCEPTED_WITHOUT_EDIT,
    AnnotationRecord.Decision.CORRECTED,
}


def _active_durations(records: list[AnnotationRecord]) -> dict[int, float]:
    """Return active duration per review record without double-counting re-reviews."""
    durations: dict[int, float] = {}
    last_by_reviewer: dict[str, AnnotationRecord] = {}
    for rec in records:
        previous = last_by_reviewer.get(rec.reviewer_id)
        duration = None
        if rec.time_spent_seconds and rec.time_spent_seconds > 0:
            # Explicit dwell is active work, even when a reviewer spends a long time on one item.
            duration = float(rec.time_spent_seconds)
        elif previous is not None and rec.created_at and previous.created_at:
            gap = (rec.created_at - previous.created_at).total_seconds()
            if 0 < gap <= IDLE_GAP_CAP_SECONDS:
                duration = gap
        if duration is not None:
            durations[rec.pk] = duration
        last_by_reviewer[rec.reviewer_id] = rec
    return durations


def _latest_by_task(records: list[AnnotationRecord]) -> list[AnnotationRecord]:
    latest: dict[int, AnnotationRecord] = {}
    for rec in records:
        current = latest.get(rec.task_id)
        if current is None or rec.revision_no > current.revision_no:
            latest[rec.task_id] = rec
    return list(latest.values())


def _summarize(records: list[AnnotationRecord]) -> dict[str, Any]:
    latest = _latest_by_task(records)
    approved = [r for r in latest if r.decision in APPROVED_DECISIONS]
    accepted = sum(1 for r in approved if r.decision == AnnotationRecord.Decision.ACCEPTED_WITHOUT_EDIT)
    approved_count = len(approved)
    accepted_rate = round(accepted / approved_count, 4) if approved_count else None

    durations = _active_durations(records)
    approved_durations = [durations[r.pk] for r in approved if r.pk in durations]
    median_seconds = round(median(approved_durations), 2) if approved_durations else None
    total_active_seconds = sum(durations.values())
    labels_per_hour = round(approved_count / (total_active_seconds / 3600.0), 1) if total_active_seconds > 0 else None

    return {
        "reviewed_count": len(latest),
        "approved_count": approved_count,
        "accepted_without_edit_count": accepted,
        "accepted_without_edit_rate": accepted_rate,
        "labels_per_hour": labels_per_hour,
        "median_seconds_per_approved_label": median_seconds,
        "total_active_seconds": round(total_active_seconds, 2),
        "timed_review_count": len(durations),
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
