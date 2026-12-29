"""Experimental: canary rollouts for named deployments.

Off unless ``MODELANVIL_EXPERIMENTAL_CANARY=1``. Instead of switching a deployment to a new version at once, a
canary sends a small share of its traffic (5% by default) to the new version and watches what each side serves:

* a request that fails, or a reply that comes back empty, cut off at the length limit or stuck repeating itself,
  counts as a bad answer for the side that served it;
* a thumbs-down or app report on a verified completion counts too, once per request.

The canary is read after every answer it sees and by ``manage.py watch_canaries``:

* **Roll back** as soon as the new version is clearly worse: at least 5 of its answers seen and half or more of them
  bad (25 points worse than the live version), or, once it has ``min_requests`` answers, at least 5 points worse
  with a two-proportion z score of 1.96 or more.
* **Promote** once it has served ``min_requests`` answers and ``minutes`` have passed with no such drop.
* **Stop** after 7 days without enough traffic to decide; the live version stays.

Traffic is split per request. When the request carries an OpenAI ``user`` field, the same user always lands on the
same side for the life of the canary. Routing applies to every chat completion on the deployment name; answers are
counted on the plain chat route (tool-calling requests are routed but not counted).
"""
from __future__ import annotations

import hashlib
import logging
import math
import random
from datetime import timedelta

from django.db import transaction
from django.db.models import F
from django.utils import timezone

from modelanvil import experiments
from modelanvil.builds import names

logger = logging.getLogger(__name__)

FLAG = experiments.variable('CANARY')
STATUSES = ('running', 'promoted', 'rolled_back', 'stopped', 'cancelled')
DEFAULTS = {'percent': 5, 'min_requests': 20, 'minutes': 30}
LIMITS = {'percent': (1, 50), 'min_requests': (5, 10_000), 'minutes': (5, 1440)}
MAX_AGE = timedelta(days=7)
FAST_MIN = 5            # answers before the fast rule can fire
FAST_RATE = 0.5         # half or more of the new version's answers bad...
FAST_GAP = 0.25         # ...and at least 25 points worse than the live version
SLOW_GAP = 0.05         # with enough answers: 5 points worse...
SLOW_Z = 1.96           # ...and a z score of 1.96 or more
MAX_BAD_IDS = 1000

_random = random.SystemRandom()


class CanaryError(ValueError):
    """A canary that cannot start or change, with a reason the person can act on."""


def feature_enabled() -> bool:
    return experiments.enabled('CANARY')


def require_feature():
    if not feature_enabled():
        raise CanaryError(f'Canary rollouts are experimental and off. Set {FLAG}=1 on the server to use them.')


def validate(**values) -> dict:
    clean = dict(DEFAULTS)
    for key, value in values.items():
        if value is None:
            continue
        low, high = LIMITS[key]
        if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
            raise CanaryError({'percent': f'Send between {low}% and {high}% of traffic to the new version.',
                               'min_requests': f'Wait for {low:,}–{high:,} answers before deciding.',
                               'minutes': f'Watch for {low}–{high:,} minutes.'}[key])
        clean[key] = value
    return clean


def running(deployment):
    from modelanvil.runners.models import DeploymentCanary
    return DeploymentCanary.all_objects.filter(deployment=deployment, status='running').select_related('candidate_version__model').first()


# --- starting and routing ---------------------------------------------------------------------

def start(deployment, version, *, actor, percent=None, min_requests=None, minutes=None):
    """Send a share of ``deployment``'s traffic to ``version``. The live version stays the default."""
    from django.db import IntegrityError

    from modelanvil.runners.models import DeploymentCanary, ModelDeployment
    require_feature()
    values = validate(percent=percent, min_requests=min_requests, minutes=minutes)
    try:
        with transaction.atomic():
            # Read the live version under a lock: the caller's copy can be older than the row.
            deployment = ModelDeployment.all_objects.select_for_update().get(pk=deployment.pk)
            if version.pk == deployment.model_version_id:
                raise CanaryError('This version is already live on the deployment.')
            if DeploymentCanary.all_objects.select_for_update().filter(deployment=deployment, status='running').exists():
                raise CanaryError('A canary is already running on this deployment. Promote or roll it back first.')
            return DeploymentCanary.all_objects.create(
                tenant_id=deployment.tenant_id, project_id=deployment.project_id, deployment=deployment,
                stable_version_id=deployment.model_version_id, candidate_version=version,
                candidate_label=f'{version.model.name} v{version.revision_no}'[:160], started_by=str(actor or ''), **values)
    except IntegrityError:
        raise CanaryError('A canary is already running on this deployment. Promote or roll it back first.') from None


def bucket(canary, user) -> bool:
    """True when this request goes to the new version."""
    if isinstance(user, str) and user:
        value = int.from_bytes(hashlib.sha256(f'{canary.canary_id}:{user}'.encode()).digest()[:4], 'big') % 10_000
    else:
        value = _random.randrange(10_000)
    return value < canary.percent * 100


def route(deployment, body):
    """(version to serve, arm, canary) for one request; the live version and no canary when none is running."""
    if deployment is None or not feature_enabled():
        return (deployment.model_version if deployment else None), None, None
    canary = running(deployment)
    if canary is None or canary.candidate_version is None or canary.stable_version_id != deployment.model_version_id:
        return deployment.model_version, None, None
    if bucket(canary, body.get('user') if isinstance(body, dict) else None):
        return canary.candidate_version, 'canary', canary
    return deployment.model_version, 'stable', canary


# --- counting ---------------------------------------------------------------------------------

def _count(canary_id, arm, *, request_id, bad, new_request=True):
    """Add one answer (or one late report) to an arm. Returns the canary, or None if it already finished."""
    from modelanvil.runners.models import DeploymentCanary
    if arm not in ('stable', 'canary'):
        return None
    with transaction.atomic():
        canary = DeploymentCanary.all_objects.select_for_update().filter(canary_id=canary_id, status='running').first()
        if canary is None:
            return None
        key = str(request_id) if request_id else ''
        if bad and key and key in canary.bad_request_ids:
            return canary  # already counted as bad
        updates = {}
        if new_request:
            updates[f'{arm}_requests'] = F(f'{arm}_requests') + 1
        if bad:
            updates[f'{arm}_bad'] = F(f'{arm}_bad') + 1
            if key:
                canary.bad_request_ids = [*canary.bad_request_ids, key][-MAX_BAD_IDS:]
                updates['bad_request_ids'] = canary.bad_request_ids
        if not updates:
            return canary
        DeploymentCanary.all_objects.filter(pk=canary.pk).update(**updates, updated_at=timezone.now())
        canary.refresh_from_db()
    return canary


def observe(request, *, record, status, reply, finish_reason):
    """Count one finished chat completion. Never raises: replies come first."""
    try:
        marker = getattr(request, 'modelanvil_canary', None) or getattr(getattr(request, '_request', None), 'modelanvil_canary', None)
        if not marker or status not in ('completed', 'failed'):
            return
        from modelanvil.runners.failure_inbox import auto_reason
        canary_id, arm = marker
        bad = status == 'failed' or auto_reason(reply or '', finish_reason) is not None
        canary = _count(canary_id, arm, request_id=record.request_id, bad=bad)
        if canary is not None:
            # Late failure reports count only for answers this canary counted (see report_failure).
            from modelanvil.runners.models import InferenceRequest
            configuration = {**(record.configuration or {}), 'canary': {'id': str(canary_id), 'arm': arm}}
            InferenceRequest.all_objects.filter(pk=record.pk).update(configuration=configuration)
        if canary is not None:
            evaluate(canary)
    except Exception:  # the canary watch is best-effort and must never break a reply
        logger.exception('Canary bookkeeping failed')


def report_failure(row):
    """Count a verified failure report against the side that served it, once per request."""
    try:
        if not row.verified or row.request_id is None or row.deployment_id is None or row.model_version_id is None:
            return
        from modelanvil.runners.models import DeploymentCanary, InferenceRequest
        canary = DeploymentCanary.all_objects.filter(deployment_id=row.deployment_id, status='running').first()
        if canary is None:
            return
        configuration = InferenceRequest.all_objects.filter(request_id=row.request_id).values_list(
            'configuration', flat=True).first()
        counted = (configuration or {}).get('canary') if isinstance(configuration, dict) else None
        # Only answers the canary routed and counted: tool calls and direct calls by model id never were.
        if not isinstance(counted, dict) or counted.get('id') != str(canary.canary_id):
            return
        arm = counted.get('arm')
        canary = _count(canary.canary_id, arm, request_id=row.request_id, bad=True, new_request=False)
        if canary is not None:
            evaluate(canary)
    except Exception:
        logger.exception('Canary report bookkeeping failed')


# --- deciding ---------------------------------------------------------------------------------

def _rate(bad, total):
    return bad / total if total else 0.0


def _z(canary) -> float:
    n1, n2 = canary.canary_requests, canary.stable_requests
    if not n1 or not n2:
        return 0.0
    p1, p2 = _rate(canary.canary_bad, n1), _rate(canary.stable_bad, n2)
    pooled = (canary.canary_bad + canary.stable_bad) / (n1 + n2)
    spread = math.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2))
    return (p1 - p2) / spread if spread else (math.inf if p1 > p2 else 0.0)


def _pct(value):
    return f'{value * 100:.1f}'.rstrip('0').rstrip('.') + '%'


def verdict(canary, now=None):
    """('rollback' | 'promote' | 'stop' | None, reason) from the counts so far."""
    now = now or timezone.now()
    n, bad = canary.canary_requests, canary.canary_bad
    rate, live = _rate(bad, n), _rate(canary.stable_bad, canary.stable_requests)
    compare = f'{_pct(rate)} bad answers from the new version against {_pct(live)} from the live one'
    if n >= FAST_MIN and rate >= FAST_RATE and rate - live >= FAST_GAP:
        return 'rollback', f'Rolled back: {bad} of {n} answers from the new version were bad ({compare}).'
    if n >= canary.min_requests and rate - live >= SLOW_GAP and _z(canary) >= SLOW_Z:
        return 'rollback', f'Rolled back: the new version answered worse ({compare}, over {n:,} answers).'
    elapsed = now - canary.created_at
    if n >= canary.min_requests and elapsed >= timedelta(minutes=canary.minutes):
        return 'promote', f'Promoted after {n:,} answers in {max(1, int(elapsed.total_seconds() // 60)):,} minutes: {compare}.'
    if elapsed >= MAX_AGE:
        return 'stop', f'Stopped after 7 days: only {n:,} of {canary.min_requests:,} answers needed reached the new version. The live version stays.'
    return None, ''


def _finish(canary, status, reason, actor):
    canary.status, canary.reason, canary.finished_at, canary.finished_by = status, reason, timezone.now(), str(actor or '')
    canary.save(update_fields=['status', 'reason', 'finished_at', 'finished_by', 'updated_at'])
    return canary


def _promote(canary, reason, actor):
    from modelanvil.runners import deployments
    from modelanvil.runners.models import DeploymentCanary, ModelDeployment
    with transaction.atomic():
        # Same lock order as deployments.deploy (deployment, then its canaries), so the two never deadlock.
        deployment = ModelDeployment.all_objects.select_for_update().get(pk=canary.deployment_id)
        locked = DeploymentCanary.all_objects.select_for_update().filter(pk=canary.pk, status='running').first()
        if locked is None:
            return DeploymentCanary.all_objects.get(pk=canary.pk)
        if locked.candidate_version is None:
            return _finish(locked, 'cancelled', 'The new version was removed, so the live version stays.', actor)
        if deployment.model_version_id != locked.stable_version_id:
            return _finish(locked, 'cancelled', 'The deployment was changed while the canary ran, so it was not promoted.', actor)
        try:
            with transaction.atomic():
                deployments.deploy(tenant=deployment.tenant_id, project=deployment.project, name=deployment.name,
                                   version=locked.candidate_version, actor=actor, system_prompt=deployment.system_prompt,
                                   temperature=deployment.temperature, max_tokens=deployment.max_tokens, action='canary',
                                   from_canary=True)
        except Exception as exc:  # a promotion that cannot happen must not be retried on every answer
            logger.warning('Canary %s could not be promoted: %s', locked.canary_id, exc)
            return _finish(locked, 'cancelled', f'The new version could not be promoted ({exc}). The live version stays.', actor)
        return _finish(locked, 'promoted', reason, actor)


def _end(canary, status, reason, actor):
    from modelanvil.runners.models import DeploymentCanary
    with transaction.atomic():
        locked = DeploymentCanary.all_objects.select_for_update().filter(pk=canary.pk, status='running').first()
        if locked is None:
            return DeploymentCanary.all_objects.get(pk=canary.pk)
        return _finish(locked, status, reason, actor)


def evaluate(canary, now=None, actor='canary'):
    """Apply the verdict to a running canary. Returns the canary as it stands afterwards."""
    if canary.status != 'running':
        return canary
    decision, reason = verdict(canary, now)
    if decision == 'promote':
        return _promote(canary, reason, actor)
    if decision == 'rollback':
        return _end(canary, 'rolled_back', reason, actor)
    if decision == 'stop':
        return _end(canary, 'stopped', reason, actor)
    return canary


def promote_now(canary, *, actor):
    if canary.status != 'running':
        raise CanaryError('This canary has already finished.')
    n, rate = canary.canary_requests, _rate(canary.canary_bad, canary.canary_requests)
    return _promote(canary, f'Promoted by hand after {n:,} answers ({_pct(rate)} bad).', actor)


def rollback_now(canary, *, actor):
    if canary.status != 'running':
        raise CanaryError('This canary has already finished.')
    return _end(canary, 'rolled_back', 'Rolled back by hand. The live version stays.', actor)


def cancel_for(deployment, reason, actor=''):
    """End a running canary because the deployment itself changed."""
    from modelanvil.runners.models import DeploymentCanary
    for row in DeploymentCanary.all_objects.select_for_update().filter(deployment=deployment, status='running'):
        _finish(row, 'cancelled', reason, actor)


def watch(now=None):
    """Read every running canary (the time-based promotions happen here). Returns (deployment, status, reason)."""
    from modelanvil.runners.models import DeploymentCanary
    if not feature_enabled():
        return []
    report = []
    for canary in DeploymentCanary.all_objects.filter(status='running').select_related('deployment'):
        try:
            after = evaluate(canary, now)
        except Exception as exc:  # one broken canary must not stop the others
            logger.exception('Canary check failed')
            report.append((canary.deployment.name, 'error', exc.__class__.__name__))
            continue
        if after.status != 'running':
            report.append((canary.deployment.name, after.status, after.reason))
    return report


def as_json(canary, now=None):
    now = now or timezone.now()
    candidate = canary.candidate_version
    decision, _ = verdict(canary, now) if canary.status == 'running' else (None, '')
    return {'canary_id': str(canary.canary_id), 'status': canary.status, 'reason': canary.reason,
            'percent': canary.percent, 'min_requests': canary.min_requests, 'minutes': canary.minutes,
            'candidate_version_id': str(candidate.model_version_id) if candidate else None,
            'candidate_label': canary.candidate_label, 'built_version': names.built(candidate),
            'stable': {'requests': canary.stable_requests, 'bad': canary.stable_bad},
            'canary': {'requests': canary.canary_requests, 'bad': canary.canary_bad},
            'pending': decision, 'started_by': canary.started_by, 'finished_by': canary.finished_by,
            'created_at': canary.created_at.isoformat(),
            'decide_after': (canary.created_at + timedelta(minutes=canary.minutes)).isoformat(),
            'finished_at': canary.finished_at.isoformat() if canary.finished_at else None}
