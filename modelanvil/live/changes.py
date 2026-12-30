"""Record successful API writes so the live server can tell teammates."""

from __future__ import annotations

import logging
import random
from datetime import timedelta
from typing import Callable, Optional

from django.conf import settings
from django.http import HttpRequest, HttpResponse
from django.utils import timezone

WRITE_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})
# Writes that change nothing a teammate is looking at: sign-in, the live
# channel itself, chat replies, previews, searches, telemetry and drafts.
QUIET_RESOURCES = frozenset({
    "live", "accounts", "activation", "observability", "drafts", "inference", "chat", "chat-completions",
    "completions", "search", "telemetry", "first-run", "feedback", "workers", "worker", "updates",
    "delight", "system", "oauth", "mcp", "agent-access",
})
RETENTION = timedelta(hours=1)
log = logging.getLogger("modelanvil.live")


def resource_for(path: str) -> Optional[str]:
    if not path.startswith("/api/v1/"):
        return None
    segment = path[len("/api/v1/"):].split("/", 1)[0].strip().lower()
    if not segment or len(segment) > 64 or not all(c.isalnum() or c in "-_" for c in segment):
        return None
    if segment in QUIET_RESOURCES or "preview" in segment:
        return None
    return segment


def record(request: HttpRequest, response: HttpResponse) -> None:
    from modelanvil.core.tenancy import get_active_project
    from modelanvil.identity.models import ApiKey
    from modelanvil.live.identity import display_name
    from modelanvil.live.models import LiveChange

    if request.method not in WRITE_METHODS or not 200 <= int(getattr(response, "status_code", 0) or 0) < 300:
        return
    if "preview" in request.path or request.path.rstrip("/").endswith(("/validate", "/dry-run", "/draft")):
        return
    if getattr(request, "live_quiet", False):  # the view says nothing a teammate sees has changed
        return
    resource = resource_for(request.path)
    key = getattr(request, "user", None)
    # Only people: worker and agent-internal credentials are not ApiKey rows here.
    if resource is None or not isinstance(key, ApiKey):
        return
    LiveChange.objects.create(
        tenant_id=key.tenant_id, project_id=get_active_project(), actor_key_id=key.id,
        actor_user_id=str(key.created_by_id or f"key:{key.id}"), actor_name=display_name(key),
        method=request.method, resource=resource)
    if random.random() < 0.02:
        LiveChange.objects.filter(created_at__lt=timezone.now() - RETENTION).delete()


class LiveChangeMiddleware:
    def __init__(self, get_response: Callable[[HttpRequest], HttpResponse]) -> None:
        self.get_response = get_response

    def __call__(self, request: HttpRequest) -> HttpResponse:
        response = self.get_response(request)
        if getattr(settings, "MODELANVIL_LIVE_ENABLED", True) and request.method in WRITE_METHODS:
            try:
                record(request, response)
            except Exception:  # noqa: BLE001 - a missed live update must never fail a write
                log.debug("live change not recorded", exc_info=True)
        return response
