"""Time every request and record it as an ``http`` event and Prometheus sample."""

from __future__ import annotations

import logging
import time
from typing import Callable

from django.http import HttpRequest, HttpResponse

from modelanvil.core.tenancy import get_active_project, get_active_tenant
from modelanvil.ops import telemetry

# Polled endpoints that would drown the Logs view in their own requests.
_QUIET_PREFIXES = ("/api/v1/observability/", "/metrics", "/static/", "/assets/", "/favicon")


def _route(request: HttpRequest) -> str:
    match = getattr(request, "resolver_match", None)
    route = getattr(match, "route", None)
    # The route pattern ("api/v1/jobs/<uuid:job_id>/") never holds identifiers or query text.
    if not route:
        return "unmatched"
    # Router patterns are regular expressions; drop their anchors for display.
    return "/" + route.replace("^", "").replace("$", "").replace("\\.(?P<format>[a-z0-9]+)/?", "")


class RequestTelemetryMiddleware:
    def __init__(self, get_response: Callable[[HttpRequest], HttpResponse]) -> None:
        self.get_response = get_response

    def __call__(self, request: HttpRequest) -> HttpResponse:
        started = time.perf_counter()
        response = self.get_response(request)
        elapsed = time.perf_counter() - started
        try:
            self._record(request, response, elapsed)
        except Exception:  # noqa: BLE001 - telemetry must not break a response
            logging.getLogger("modelanvil.ops").debug("request telemetry failed", exc_info=True)
        return response

    @staticmethod
    def _record(request: HttpRequest, response: HttpResponse, elapsed: float) -> None:
        route = _route(request)
        status = int(getattr(response, "status_code", 0) or 0)
        status_class = f"{status // 100}xx" if status else "unknown"
        telemetry.metrics.inc("modelanvil_http_requests_total",
                              {"method": request.method or "", "route": route, "status": status_class})
        telemetry.metrics.observe("modelanvil_http_request_duration_seconds", elapsed,
                                  {"method": request.method or "", "route": route})
        if request.path.startswith(_QUIET_PREFIXES):
            return
        level = logging.ERROR if status >= 500 else logging.WARNING if status >= 400 else logging.INFO
        telemetry.emit("http", f"{request.method} {route} {status}", level=level,
                       tenant=get_active_tenant(), project=get_active_project(),
                       method=request.method, route=route, status=status,
                       duration_ms=round(elapsed * 1000, 1))
