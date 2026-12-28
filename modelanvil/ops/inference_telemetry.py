"""Inference metrics: one event per finished completion, and windowed summaries.

Summaries are computed from :class:`~modelanvil.runners.models.InferenceRequest`
rows, so they survive restarts and respect project access. The in-process
Prometheus counters only cover this process since it started.
"""

from __future__ import annotations

import logging
import math
from datetime import timedelta
from typing import Any, Iterable

from django.utils import timezone

from modelanvil.ops import telemetry

WINDOWS = {"1h": (timedelta(hours=1), timedelta(minutes=5)),
           "24h": (timedelta(hours=24), timedelta(hours=1)),
           "7d": (timedelta(days=7), timedelta(hours=6))}

#: Upper bound on rows read for one summary; the response says when it was reached.
ROW_LIMIT = 5000


def _usage_int(usage: Any, key: str) -> int | None:
    if not isinstance(usage, dict):
        return None
    value = usage.get(key)
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def tokens_per_second(usage: Any, elapsed: Any) -> float | None:
    tokens = _usage_int(usage, "completion_tokens")
    if tokens is None or not isinstance(elapsed, (int, float)) or not math.isfinite(elapsed) or elapsed <= 0:
        return None
    return tokens / elapsed


def runtime_label(provider_snapshot: Any) -> str:
    return "external" if provider_snapshot else "local"


def record_completion(record, status: str, final: dict, *, provider: bool, device: Any = None, busy: bool = False) -> None:
    """``busy``: the device or model slot was taken, which the caller is told and tries again. Expected, so not an error."""
    usage = final.get("usage") if isinstance(final, dict) else None
    elapsed = final.get("elapsed_seconds") if isinstance(final, dict) else None
    rate = tokens_per_second(usage, elapsed)
    runtime = "external" if provider else "local"
    try:
        telemetry.metrics.inc("modelanvil_inference_requests_total", {"status": status, "runtime": runtime})
        if isinstance(elapsed, (int, float)):
            telemetry.metrics.observe("modelanvil_inference_duration_seconds", float(elapsed), {"runtime": runtime})
        for key, metric in (("completion_tokens", "modelanvil_inference_completion_tokens_total"),
                            ("prompt_tokens", "modelanvil_inference_prompt_tokens_total")):
            count = _usage_int(usage, key)
            if count:
                telemetry.metrics.inc(metric, {"runtime": runtime}, count)
        level = logging.DEBUG if busy else logging.ERROR if status == "failed" else logging.WARNING if status == "cancelled" else logging.INFO
        version = getattr(record, "model_version", None) if record.model_version_id else None
        model = f"{version.model.name} r{version.revision_no}" if version is not None else ("External provider" if provider else None)
        telemetry.emit(
            "inference", f"Chat completion {status}", level=level,
            tenant=record.tenant_id, project=record.project_id,
            model=model,
            tokens_per_second=round(rate, 2) if rate is not None else None,
            completion_tokens=_usage_int(usage, "completion_tokens"),
            elapsed_s=round(float(elapsed), 3) if isinstance(elapsed, (int, float)) else None,
            device=str(device) if device else None, status=status, runtime=runtime,
            prompt_tokens=_usage_int(usage, "prompt_tokens"),
            request=str(record.request_id),
        )
    except Exception:  # noqa: BLE001 - telemetry must not break a completion
        logging.getLogger("modelanvil.ops").debug("inference telemetry failed", exc_info=True)


def percentile(values: list[float], q: float) -> float | None:
    """Nearest-rank percentile (q in 0..100) of ``values``; None when empty."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(q / 100 * len(ordered)))
    return ordered[rank - 1]


def _rounded(value: float | None, digits: int = 3) -> float | None:
    return None if value is None else round(value, digits)


def _stats(rows: list[dict]) -> dict:
    finished = [r for r in rows if r["status"] != "running"]
    failed = [r for r in finished if r["status"] == "failed"]
    latencies = [r["elapsed"] for r in finished if r["status"] == "completed" and isinstance(r["elapsed"], (int, float))]
    rates = [r["rate"] for r in finished if r["status"] == "completed" and r["rate"] is not None]
    completion = sum(r["completion_tokens"] or 0 for r in finished)
    prompt = sum(r["prompt_tokens"] or 0 for r in finished)
    return {
        "requests": len(rows),
        "finished": len(finished),
        "running": len(rows) - len(finished),
        "failed": len(failed),
        "cancelled": sum(1 for r in finished if r["status"] == "cancelled"),
        "error_rate": _rounded(len(failed) / len(finished), 4) if finished else None,
        "latency_p50_s": _rounded(percentile(latencies, 50)),
        "latency_p95_s": _rounded(percentile(latencies, 95)),
        "tokens_per_second_avg": _rounded(sum(rates) / len(rates), 2) if rates else None,
        "tokens_per_second_p50": _rounded(percentile(rates, 50), 2),
        "completion_tokens": completion,
        "prompt_tokens": prompt,
    }


def summarize(rows: Iterable[dict], *, window: str, now=None, model_names: dict | None = None) -> dict:
    """Summary, time buckets and per-model breakdown for chat completions.

    Each row needs ``created_at``, ``status``, ``elapsed_seconds``, ``usage``,
    ``model_version_id`` and ``provider_snapshot``.
    """
    span, step = WINDOWS[window]
    now = now or timezone.now()
    start = now - span
    prepared = []
    for row in rows:
        usage = row.get("usage")
        prepared.append({
            "created_at": row["created_at"],
            "status": row["status"],
            "elapsed": row.get("elapsed_seconds"),
            "rate": tokens_per_second(usage, row.get("elapsed_seconds")),
            "completion_tokens": _usage_int(usage, "completion_tokens"),
            "prompt_tokens": _usage_int(usage, "prompt_tokens"),
            "model": str(row["model_version_id"]) if row.get("model_version_id") else None,
            "runtime": runtime_label(row.get("provider_snapshot")),
        })
    count = int(span / step)
    buckets: list[list[dict]] = [[] for _ in range(count)]
    for row in prepared:
        index = int((row["created_at"] - start) / step)
        if 0 <= index < count:
            buckets[index].append(row)
    series = []
    for index, members in enumerate(buckets):
        stats = _stats(members)
        series.append({"start": (start + index * step).isoformat(), "requests": stats["requests"],
                       "failed": stats["failed"], "latency_p50_s": stats["latency_p50_s"],
                       "latency_p95_s": stats["latency_p95_s"],
                       "tokens_per_second_avg": stats["tokens_per_second_avg"],
                       "completion_tokens": stats["completion_tokens"]})
    groups: dict[tuple, list[dict]] = {}
    for row in prepared:
        groups.setdefault((row["model"], row["runtime"]), []).append(row)
    names = model_names or {}
    by_model = sorted(({"model_version": model, "label": names.get(model) or ("External provider" if runtime == "external" else "Unknown model"),
                        "runtime": runtime, **_stats(members)} for (model, runtime), members in groups.items()),
                      key=lambda item: -item["requests"])
    return {"window": window, "bucket_seconds": int(step.total_seconds()), "start": start.isoformat(),
            "end": now.isoformat(), "summary": _stats(prepared), "series": series, "by_model": by_model}
