"""Opt-in recording of chat completions as candidate training examples.

Point an app at ModelAnvil's OpenAI-compatible endpoint with a strong model, turn capture on for that model,
and every completed reply is kept here until someone keeps it as a training example or dismisses it. Capture
never blocks or fails inference: errors are logged and the reply is returned as usual.
"""
from __future__ import annotations

import logging

MAX_CAPTURED = 2000
MAX_MESSAGES_CHARS = 60_000
OPT_OUT_HEADER = 'HTTP_X_MODELANVIL_CAPTURE'

logger = logging.getLogger(__name__)


def wanted(request, project, model_ref: str) -> bool:
    from modelanvil.runners.models import TrafficCapture
    if str(request.META.get(OPT_OUT_HEADER, '')).strip().lower() in {'off', '0', 'false', 'no'}:
        return False
    setting = TrafficCapture.all_objects.filter(project=project, enabled=True).only('model_ids').first()
    return bool(setting and model_ref in setting.model_ids)


def record(request, project, *, model_ref: str, model_name: str, messages, reply: str, usage=None, elapsed_seconds=None) -> None:
    """Keep one exchange if the project captures this model; trim the oldest unreviewed rows past the cap."""
    try:
        if not reply.strip() or not wanted(request, project, model_ref):
            return
        text = [{'role': m.get('role'), 'content': m.get('content')} for m in messages if isinstance(m, dict)]
        if any(not isinstance(m['content'], str) for m in text) or sum(len(m['content']) for m in text) > MAX_MESSAGES_CHARS:
            return
        from modelanvil.runners.models import CapturedExchange
        CapturedExchange.all_objects.create(tenant_id=project.tenant_id, project=project, model_ref=model_ref[:64],
            model_name=(model_name or '')[:180], messages=text, reply=reply, usage=usage, elapsed_seconds=elapsed_seconds)
        rows = CapturedExchange.all_objects.filter(project=project).exclude(status='kept')
        stale = list(rows.order_by('-created_at', '-pk').values_list('pk', flat=True)[MAX_CAPTURED:])
        if stale:
            CapturedExchange.all_objects.filter(pk__in=stale).delete()
    except Exception:  # capture is best-effort and must never break a reply
        logger.exception('Traffic capture failed')
