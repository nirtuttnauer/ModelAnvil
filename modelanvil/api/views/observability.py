"""Observability API: live logs, inference metrics, a run timeline and Prometheus.

* ``GET /api/v1/observability/logs/`` returns recent log entries after a
  sequence number, filtered to what the caller may see.
* ``GET /api/v1/observability/inference/`` summarizes chat completions in a
  window (latency, tokens per second, errors) from stored requests.
* ``GET /api/v1/observability/timeline/`` lists jobs and runs as spans.
* ``GET /metrics`` serves Prometheus text when an operator set
  ``MODELANVIL_PROMETHEUS_TOKEN``; it answers 404 otherwise.
"""

from __future__ import annotations

import hmac

from django.conf import settings
from django.http import Http404, HttpResponse
from django.utils import timezone
from rest_framework.exceptions import ValidationError
from rest_framework.permissions import IsAuthenticated
from rest_framework.response import Response
from rest_framework.views import APIView

from modelanvil.builds import names
from modelanvil.core.tenancy import get_active_project, get_active_tenant
from modelanvil.identity.auth import TenantRBAC
from modelanvil.identity.models import Role, get_accessible_queryset, role_at_least
from modelanvil.jobs.access import accessible_jobs
from modelanvil.ops import inference_telemetry, telemetry


def _csv(value: str | None) -> list[str]:
    return [part.strip() for part in (value or "").split(",") if part.strip()]


def _window(request, default: str = "24h") -> str:
    window = request.query_params.get("window", default)
    if window not in inference_telemetry.WINDOWS:
        raise ValidationError({"window": f"Use one of {', '.join(inference_telemetry.WINDOWS)}."})
    return window


def _iso(value):
    return value.isoformat() if value else None


def _sees_process_logs(request) -> bool:
    """Process-wide entries (no tenant) can come from any workspace's traffic.

    A workspace admin sees them only when this installation has a single
    workspace (self-hosted or desktop). With several workspaces, for example
    when self-service sign-up is on, only platform staff see them.
    """
    if not role_at_least(getattr(request, "modelanvil_role", None), Role.ADMIN):
        return False
    from modelanvil.identity.models import Tenant
    user = getattr(request.auth, "created_by", None)
    if user is not None and (user.is_staff or user.is_superuser):
        return True
    return not Tenant.objects.exclude(pk=get_active_tenant()).exists()


class LogsView(APIView):
    """Recent structured log entries for the caller's workspace."""

    permission_classes = (IsAuthenticated, TenantRBAC)
    required_role = Role.VIEWER

    def get(self, request):
        try:
            after = max(0, int(request.query_params.get("after", "0") or 0))
            limit = min(1000, max(1, int(request.query_params.get("limit", "500") or 500)))
        except ValueError as exc:
            raise ValidationError({"after": "Use whole numbers for after and limit."}) from exc
        sources = _csv(request.query_params.get("source"))
        unknown = [s for s in sources if s not in telemetry.SOURCES]
        if unknown:
            raise ValidationError({"source": f"Unknown source: {', '.join(unknown)}."})
        include_system = _sees_process_logs(request)
        entries, latest = telemetry.visible_entries(
            tenant=get_active_tenant(), project=get_active_project(), include_system=include_system,
            after=after, levels=_csv(request.query_params.get("level")), sources=sources,
            query=request.query_params.get("q", "")[:200], limit=limit)
        return Response({"results": entries, "latest_seq": latest, "capacity": telemetry.buffer.capacity,
                         "sources": list(telemetry.SOURCES), "includes_system": include_system})


class InferenceMetricsView(APIView):
    """Latency, throughput and errors for chat completions in a window."""

    permission_classes = (IsAuthenticated, TenantRBAC)
    required_role = Role.VIEWER

    def get(self, request):
        from modelanvil.runners.models import InferenceRequest, ModelVersion

        window = _window(request)
        now = timezone.now()
        span, _ = inference_telemetry.WINDOWS[window]
        rows = list(get_accessible_queryset(InferenceRequest)
                    .filter(created_at__gte=now - span)
                    .order_by("-created_at")
                    .values("created_at", "status", "elapsed_seconds", "usage", "model_version_id", "provider_snapshot")
                    [: inference_telemetry.ROW_LIMIT + 1])
        truncated = len(rows) > inference_telemetry.ROW_LIMIT
        rows = rows[: inference_telemetry.ROW_LIMIT]
        ids = {row["model_version_id"] for row in rows if row["model_version_id"]}
        versions = {str(version.pk): version for version in ModelVersion.objects.filter(pk__in=ids).select_related("model")}
        names.fill(versions.values())
        payload = inference_telemetry.summarize(rows, window=window, now=now, model_names={
            pk: f"{version.model.name} r{version.revision_no}" for pk, version in versions.items()})
        for row in payload["by_model"]:
            row["built_version"] = names.built(versions.get(row["model_version"]))
        payload["truncated"] = truncated
        return Response(payload)


_TERMINAL = {"succeeded", "completed", "failed", "cancelled", "interrupted"}


class TimelineView(APIView):
    """Jobs and runs in a window, as spans from queued to finished."""

    permission_classes = (IsAuthenticated, TenantRBAC)
    required_role = Role.VIEWER
    limit = 150

    def get(self, request):
        from django.db.models import Q
        from modelanvil.runners.models import AlignmentRun, EvaluationRun, TrainingRun

        window = _window(request)
        now = timezone.now()
        start = now - inference_telemetry.WINDOWS[window][0]
        active = Q(status__in=("pending", "running", "queued"))
        recent = Q(created_at__gte=start) | Q(completed_at__gte=start) | active
        items = []
        backed_jobs = set()
        for model, kind, label in ((TrainingRun, "training", "Training"), (EvaluationRun, "evaluation", "Evaluation"),
                                   (AlignmentRun, "alignment", "Alignment")):
            fields = [f.name for f in model._meta.get_fields()]
            queryset = get_accessible_queryset(model).filter(recent if "completed_at" in fields else Q(created_at__gte=start) | active)
            for run in queryset.order_by("-created_at")[: self.limit]:
                if run.job_id:
                    backed_jobs.add(run.job_id)
                detail = getattr(run, "recipe_type", None) or getattr(run, "algorithm", "")
                progress = None
                if kind == "training" and run.total_steps:
                    progress = round(min(1.0, run.current_step / run.total_steps), 4)
                items.append({
                    "kind": kind, "id": str(run.run_id), "label": f"{label} · {str(detail).replace('_', ' ')}".strip(" ·"),
                    "status": run.status, "queued_at": _iso(run.created_at),
                    "started_at": _iso(getattr(run, "started_at", None)),
                    "ended_at": _iso(getattr(run, "completed_at", None)) or (_iso(run.updated_at) if run.status in _TERMINAL else None),
                    "progress": progress,
                    "href": f"#runs/{kind}/{run.run_id}" if kind in ("training", "evaluation") else None,
                })
        jobs = (accessible_jobs().filter(Q(created_at__gte=start) | Q(updated_at__gte=start) | Q(status__in=("queued", "running")))
                .exclude(pk__in=backed_jobs).prefetch_related("attempts").order_by("-created_at")[: self.limit])
        for job in jobs:
            attempts = list(job.attempts.all())
            started = min((a.started_at for a in attempts), default=None)
            ended = max((a.completed_at for a in attempts if a.completed_at), default=None)
            if job.status in _TERMINAL and ended is None:
                ended = job.updated_at
            items.append({
                "kind": "job", "id": str(job.job_id), "label": job.name, "status": job.status,
                "queued_at": _iso(job.created_at), "started_at": _iso(started),
                "ended_at": _iso(ended) if job.status in _TERMINAL else None,
                "progress": max((a.progress for a in attempts), default=None),
                "attempts": len(attempts), "href": f"#runs/job/{job.job_id}",
            })
        items.sort(key=lambda item: item["started_at"] or item["queued_at"], reverse=True)
        return Response({"window": window, "start": start.isoformat(), "end": now.isoformat(),
                         "results": items[: self.limit]})


def prometheus(request):
    """Prometheus text exposition, guarded by an operator-set bearer token."""
    token = getattr(settings, "MODELANVIL_PROMETHEUS_TOKEN", "")
    if not token:
        raise Http404("Metrics export is not enabled.")
    supplied = request.headers.get("Authorization", "")
    if not hmac.compare_digest(supplied.encode(), f"Bearer {token}".encode()):
        response = HttpResponse("Unauthorized\n", status=401, content_type="text/plain")
        response["WWW-Authenticate"] = 'Bearer realm="modelanvil-metrics"'
        return response
    return HttpResponse(telemetry.metrics.render(), content_type="text/plain; version=0.0.4; charset=utf-8")
