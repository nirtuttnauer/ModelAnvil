"""In-process telemetry: structured events, a live log buffer and Prometheus metrics.

Application code records an event with :func:`emit`. An event is a short,
fixed sentence chosen by the caller (``"Training step recorded"``) plus a
few typed scalar fields (``step=40, loss=1.92``). Events go through the
standard ``logging`` tree, so they also reach stdout through
:class:`modelanvil.core.logging.JsonFormatter`.

:class:`BufferHandler` keeps the most recent records in memory so the web
app can show a live log view. It follows the same privacy rule as the
stdout formatter: the raw text of an ordinary log record (which can hold
prompts, paths or secrets) never enters the buffer. Only an event's own
sentence and scalar fields do; any other record is shown as "Application
event" or "Application error" with its logger, level and exception type.

:data:`metrics` is a small, dependency-free registry of counters and
histograms rendered in the Prometheus text format. Values are per process,
like any Prometheus client without a multiprocess collector.
"""

from __future__ import annotations

import bisect
import logging
import math
import re
import threading
import time
import uuid
from collections import deque
from datetime import datetime, timezone as dt_timezone
from typing import Any, Iterable

from modelanvil.core.tenancy import get_active_project, get_active_tenant

#: Sources shown as filters in the web app.
SOURCES = ("http", "inference", "training", "evaluation", "jobs", "system")

#: Record attribute that carries an event recorded with :func:`emit`.
EVENT_ATTR = "observability"

_MAX_TEXT = 160
_MAX_FIELDS = 12
_SECRET_FIELD = re.compile(r"^(.*_)?(pass(word|wd)?|token|secret(_key)?|authorization|api_?key|credentials?|private_?key)$", re.I)
# Values that look like credentials are dropped even under a harmless key.
_SECRET_VALUE = re.compile(r"(mkv_[A-Za-z0-9_]+|sk-[A-Za-z0-9_-]{8,}|hf_[A-Za-z0-9]{8,}|Bearer\s+\S+)", re.I)


def _clean_scalar(value: Any) -> Any:
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return round(value, 6) if math.isfinite(value) else None
    if isinstance(value, uuid.UUID):
        return str(value)
    if isinstance(value, str):
        text = _SECRET_VALUE.sub("[redacted]", value)
        return text if len(text) <= _MAX_TEXT else text[: _MAX_TEXT - 1] + "…"
    return None


def clean_fields(fields: dict[str, Any]) -> dict[str, Any]:
    """Keep typed scalar fields only, with secret-looking keys and values removed."""
    cleaned: dict[str, Any] = {}
    for key, value in fields.items():
        if len(cleaned) >= _MAX_FIELDS:
            break
        if not isinstance(key, str) or not key.isidentifier() or _SECRET_FIELD.search(key):
            continue
        scalar = _clean_scalar(value)
        if scalar is not None:
            cleaned[key] = scalar
    return cleaned


def emit(source: str, event: str, *, level: int = logging.INFO, tenant: Any = None,
         project: Any = None, **fields: Any) -> None:
    """Record one structured event from ``source`` (one of :data:`SOURCES`)."""
    if source not in SOURCES:
        source = "system"
    payload = {
        "source": source,
        "event": str(event)[:_MAX_TEXT],
        "tenant": str(tenant) if tenant else None,
        "project": str(project) if project else None,
        "fields": clean_fields(fields),
    }
    logging.getLogger(f"modelanvil.events.{source}").log(level, payload["event"], extra={EVENT_ATTR: payload})


def _source_for(logger_name: str) -> str:
    if logger_name.startswith("modelanvil.events."):
        tail = logger_name.rsplit(".", 1)[-1]
        return tail if tail in SOURCES else "system"
    if logger_name.startswith(("django.request", "django.server")):
        return "http"
    if logger_name.startswith("modelanvil.jobs"):
        return "jobs"
    if logger_name.startswith("modelanvil.runners.training"):
        return "training"
    if logger_name.startswith("modelanvil.runners"):
        return "inference"
    return "system"


def _uuid_or_none(value: Any) -> str | None:
    if value is None:
        return None
    try:
        return str(uuid.UUID(str(value)))
    except (TypeError, ValueError, AttributeError):
        return None


class LogBuffer:
    """A bounded, thread-safe list of recent log entries with increasing sequence numbers."""

    def __init__(self, capacity: int = 2000) -> None:
        self._entries: deque[dict[str, Any]] = deque(maxlen=capacity)
        self._seq = 0
        self._lock = threading.Lock()

    @property
    def capacity(self) -> int:
        return self._entries.maxlen or 0

    def append(self, entry: dict[str, Any]) -> None:
        with self._lock:
            self._seq += 1
            self._entries.append({**entry, "seq": self._seq})

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def snapshot(self) -> tuple[list[dict[str, Any]], int]:
        with self._lock:
            return list(self._entries), self._seq


buffer = LogBuffer()


class BufferHandler(logging.Handler):
    """Copy log records into :data:`buffer` without their raw text."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            event = getattr(record, EVENT_ATTR, None)
            if event is None and record.name == "django.server":
                # runserver's access log; RequestTelemetryMiddleware records requests with detail.
                return
            if isinstance(event, dict):
                source = event.get("source") or _source_for(record.name)
                message = event.get("event") or "Application event"
                fields = event.get("fields") or {}
                tenant = _uuid_or_none(event.get("tenant"))
                project = _uuid_or_none(event.get("project"))
            else:
                source = _source_for(record.name)
                message = "Application error" if record.levelno >= logging.ERROR else "Application event"
                fields = {}
                tenant = project = None
            if tenant is None:
                tenant = _uuid_or_none(get_active_tenant() or getattr(record, "tenant", None))
            if project is None and tenant is not None:
                project = _uuid_or_none(get_active_project())
            request_id = _uuid_or_none(getattr(record, "request_id", None))
            if request_id is None:
                from modelanvil.core.tenancy import get_active_request
                request_id = _uuid_or_none(getattr(get_active_request(), "modelanvil_request_id", None))
            entry = {
                "timestamp": datetime.fromtimestamp(record.created, dt_timezone.utc).isoformat(),
                "level": record.levelname,
                "logger": record.name,
                "source": source,
                "message": message,
                "fields": fields,
                "tenant": tenant,
                "project": project,
                "request_id": request_id,
            }
            if record.exc_info and record.exc_info[0] is not None:
                entry["exception_type"] = record.exc_info[0].__name__
            buffer.append(entry)
            metrics.inc("modelanvil_log_records_total", {"level": record.levelname, "source": source})
        except Exception:  # noqa: BLE001 - logging must never raise
            self.handleError(record)


def visible_entries(*, tenant: Any, project: Any, include_system: bool, after: int = 0,
                    levels: Iterable[str] = (), sources: Iterable[str] = (), query: str = "",
                    limit: int = 500) -> tuple[list[dict[str, Any]], int]:
    """Entries the caller may see, newest last, plus the latest sequence number.

    A caller sees entries for their tenant (and, inside a project, entries for
    that project or for no project). Entries recorded outside any tenant are
    process-wide and only shown when ``include_system`` is true.
    """
    tenant = _uuid_or_none(tenant)
    project = _uuid_or_none(project)
    levels = {level.upper() for level in levels if level}
    sources = {source for source in sources if source}
    needle = query.strip().lower()
    entries, latest = buffer.snapshot()
    shown: list[dict[str, Any]] = []
    for entry in entries:
        if entry["seq"] <= after:
            continue
        if entry["tenant"] is None:
            if not include_system:
                continue
        elif entry["tenant"] != tenant:
            continue
        elif project and entry["project"] not in (None, project):
            continue
        if levels and entry["level"] not in levels:
            continue
        if sources and entry["source"] not in sources:
            continue
        if needle:
            haystack = " ".join([entry["message"], entry["logger"], *(f"{k}={v}" for k, v in entry["fields"].items())]).lower()
            if needle not in haystack:
                continue
        shown.append({key: value for key, value in entry.items() if key != "tenant"})
    return shown[-limit:], latest


# ---------------------------------------------------------------------------
# Prometheus metrics
# ---------------------------------------------------------------------------

DURATION_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0)

_HELP = {
    "modelanvil_http_requests_total": ("counter", "HTTP requests handled, by method, route and status class."),
    "modelanvil_http_request_duration_seconds": ("histogram", "HTTP request duration in seconds."),
    "modelanvil_inference_requests_total": ("counter", "Chat completions finished, by status and runtime."),
    "modelanvil_inference_duration_seconds": ("histogram", "Chat completion wall time in seconds."),
    "modelanvil_inference_completion_tokens_total": ("counter", "Tokens generated by chat completions."),
    "modelanvil_inference_prompt_tokens_total": ("counter", "Prompt tokens read by chat completions."),
    "modelanvil_run_transitions_total": ("counter", "Job and run status changes, by kind and new status."),
    "modelanvil_training_steps_total": ("counter", "Training steps recorded."),
    "modelanvil_log_records_total": ("counter", "Log records, by level and source."),
}

def _escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _labels(labels: dict[str, str]) -> tuple[tuple[str, str], ...]:
    return tuple(sorted((key, str(value)) for key, value in labels.items()))


def _render_labels(labels: tuple[tuple[str, str], ...], extra: tuple[tuple[str, str], ...] = ()) -> str:
    items = labels + extra
    if not items:
        return ""
    return "{" + ",".join(f'{key}="{_escape(value)}"' for key, value in items) + "}"


def _number(value: float) -> str:
    if value == math.inf:
        return "+Inf"
    return repr(float(value)) if not float(value).is_integer() else str(int(value))


class Metrics:
    """Counters and fixed-bucket histograms keyed by metric name and label set."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counters: dict[str, dict[tuple, float]] = {}
        self._histograms: dict[str, dict[tuple, list]] = {}
        self.started = time.time()

    def inc(self, name: str, labels: dict[str, str] | None = None, amount: float = 1.0) -> None:
        key = _labels(labels or {})
        with self._lock:
            series = self._counters.setdefault(name, {})
            series[key] = series.get(key, 0.0) + amount

    def observe(self, name: str, value: float, labels: dict[str, str] | None = None) -> None:
        if not math.isfinite(value) or value < 0:
            return
        key = _labels(labels or {})
        with self._lock:
            series = self._histograms.setdefault(name, {})
            state = series.get(key)
            if state is None:
                state = series[key] = [[0] * len(DURATION_BUCKETS), 0.0, 0]
            index = bisect.bisect_left(DURATION_BUCKETS, value)
            if index < len(DURATION_BUCKETS):
                state[0][index] += 1
            state[1] += value
            state[2] += 1

    def reset(self) -> None:
        with self._lock:
            self._counters.clear()
            self._histograms.clear()

    def counter_value(self, name: str, labels: dict[str, str] | None = None) -> float:
        with self._lock:
            return self._counters.get(name, {}).get(_labels(labels or {}), 0.0)

    def render(self) -> str:
        lines: list[str] = [
            "# HELP modelanvil_process_start_time_seconds Start time of this process since the Unix epoch.",
            "# TYPE modelanvil_process_start_time_seconds gauge",
            f"modelanvil_process_start_time_seconds {_number(round(self.started, 3))}",
        ]
        with self._lock:
            counters = {name: dict(series) for name, series in self._counters.items()}
            histograms = {name: {k: [list(v[0]), v[1], v[2]] for k, v in series.items()} for name, series in self._histograms.items()}
        for name in sorted(counters):
            kind, text = _HELP.get(name, ("counter", name))
            lines += [f"# HELP {name} {text}", f"# TYPE {name} counter"]
            for labels, value in sorted(counters[name].items()):
                lines.append(f"{name}{_render_labels(labels)} {_number(value)}")
        for name in sorted(histograms):
            _, text = _HELP.get(name, ("histogram", name))
            lines += [f"# HELP {name} {text}", f"# TYPE {name} histogram"]
            for labels, (buckets, total, count) in sorted(histograms[name].items()):
                running = 0
                for bound, hits in zip(DURATION_BUCKETS, buckets, strict=False):
                    running += hits
                    lines.append(f"{name}_bucket{_render_labels(labels, (('le', _number(bound)),))} {running}")
                lines.append(f"{name}_bucket{_render_labels(labels, (('le', '+Inf'),))} {count}")
                lines.append(f"{name}_sum{_render_labels(labels)} {_number(round(total, 6))}")
                lines.append(f"{name}_count{_render_labels(labels)} {count}")
        return "\n".join(lines) + "\n"


metrics = Metrics()
