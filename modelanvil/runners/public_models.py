"""Public model listings whose scores ModelAnvil re-runs itself (experimental).

A project that shared a model in the organization's exchange can also publish it: anyone who can reach this
server then sees a public copy of its passport (no failure details, examples or cost). Every evaluation score
in the passport is a claim until ModelAnvil re-runs the same frozen suite on the same model, on the same pool
and budget the original used, and gets the same numbers back. Only a reproduced score, re-checked within the
last ``FRESH_DAYS`` days, counts as checked. Older checks are re-run by ``manage.py recheck_public_scores``.

Off unless ``MODELANVIL_EXPERIMENTAL_PUBLIC_MODELS=1`` together with ``MODELANVIL_EXPERIMENTAL_EXCHANGE=1``.
"""
from __future__ import annotations

import math
from datetime import timedelta
from typing import Any

from django.conf import settings
from django.db import transaction
from django.utils import timezone

from modelanvil.runners import exchange
from modelanvil.runners import passport as passports

#: A reproduced score counts as checked for this long, then it needs another re-run.
FRESH_DAYS = 30
#: Greedy decoding on a frozen suite should give the same score. This much drift is still "the same".
ABSOLUTE_TOLERANCE = 0.01
RELATIVE_TOLERANCE = 0.01


def enabled() -> bool:
    return exchange.enabled() and bool(getattr(settings, 'MODELANVIL_EXPERIMENTAL_PUBLIC_MODELS', False))


def require_enabled() -> None:
    if not enabled():
        raise exchange.ExchangeRefused('Public models are experimental. Set MODELANVIL_EXPERIMENTAL_PUBLIC_MODELS=1 '
                                       'together with MODELANVIL_EXPERIMENTAL_EXCHANGE=1 to turn them on.')


def _claimed(evaluation: dict[str, Any]) -> list[dict[str, Any]]:
    return [{'key': m.get('key'), 'slice': m.get('slice') or 'all', 'value': m.get('value')}
            for m in evaluation.get('metrics') or [] if isinstance(m, dict) and _number(m.get('value'))]


def _number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def same_score(claimed: float, observed: float) -> bool:
    return abs(claimed - observed) <= max(ABSOLUTE_TOLERANCE if abs(claimed) <= 1 else 0.0, RELATIVE_TOLERANCE * abs(claimed))


def publish(listing, *, actor: str = ''):
    """Make a shared model public and queue a re-run of every score its passport claims."""
    from modelanvil.core.models import record_audit
    require_enabled()
    if listing.withdrawn_at is not None:
        raise exchange.ExchangeRefused('Share the model with your organization again before publishing it.')
    card = passports.public_copy(listing.passport)
    with transaction.atomic():
        listing.public_passport = card
        listing.published_at = listing.published_at or timezone.now()
        listing.save(update_fields=['public_passport', 'published_at', 'updated_at'])
    recheck(listing)
    record_audit('exchange.publish', 'model_version', listing.model_version.model_version_id, actor_id=actor or None,
                 actor_kind='user', input_snapshot={'listing': str(listing.listing_id), 'digest': card['digest']})
    return listing


def unpublish(listing, *, actor: str = '') -> None:
    from modelanvil.core.models import record_audit
    if listing.published_at is None:
        return
    listing.published_at = None
    listing.public_passport = {}
    listing.save(update_fields=['published_at', 'public_passport', 'updated_at'])
    record_audit('exchange.unpublish', 'model_version', listing.model_version.model_version_id, actor_id=actor or None,
                 actor_kind='user', input_snapshot={'listing': str(listing.listing_id)})


def _in_flight(check) -> bool:
    """Whether the check's re-run is still pending or running, so a second one must not be queued."""
    from modelanvil.runners.models import EvaluationRun, ScoreCheck
    if check.status != ScoreCheck.Status.QUEUED or check.rerun_id is None:
        return False
    return EvaluationRun.all_objects.filter(pk=check.rerun_id, status__in=(
        EvaluationRun.Status.PENDING, EvaluationRun.Status.RUNNING)).exists()


def recheck(listing) -> list:
    """Queue a fresh re-run for every evaluation the public passport claims. Returns the checks.

    A check whose re-run is still pending or running is left alone: publishing or re-checking the same
    listing again must not start a second re-run (and reserve its budget) while the first one is in flight.
    """
    from modelanvil.runners.models import ScoreCheck
    checks = []
    for evaluation in (listing.public_passport or {}).get('evaluations') or []:
        if not isinstance(evaluation, dict) or not evaluation.get('run_id'):
            continue
        existing = ScoreCheck.all_objects.filter(tenant_id=listing.tenant_id, listing=listing,
                                                 claimed_run_id=evaluation['run_id']).first()
        if existing is not None and _in_flight(existing):
            checks.append(existing)
            continue
        check, _ = ScoreCheck.all_objects.update_or_create(
            tenant_id=listing.tenant_id, listing=listing, claimed_run_id=evaluation['run_id'],
            defaults={'suite': str(evaluation.get('suite') or '')[:255], 'claimed': _claimed(evaluation), 'observed': [],
                      'rerun': None, 'status': ScoreCheck.Status.QUEUED, 'reason': '', 'checked_at': None})
        _queue(check, listing)
        checks.append(check)
    return checks


def _queue(check, listing) -> None:
    """Start the re-run on the pool and budget the original evaluation used, or say why it can't run."""
    from modelanvil.budgets.models import BudgetPolicy
    from modelanvil.jobs.models import WorkerPool
    from modelanvil.runners.eval_worker import queue_evaluation
    from modelanvil.runners.models import EvaluationRun, ScoreCheck

    def unavailable(reason: str) -> None:
        check.status, check.reason, check.checked_at = ScoreCheck.Status.UNAVAILABLE, reason[:500], timezone.now()
        check.save(update_fields=['status', 'reason', 'checked_at', 'updated_at'])

    original = (EvaluationRun.all_objects.filter(tenant_id=listing.tenant_id, run_id=check.claimed_run_id,
                                                 candidate_model_version=listing.model_version)
                .select_related('suite_version').first())
    if original is None:
        return unavailable('The evaluation behind this score no longer exists.')
    if not check.claimed:
        return unavailable('This evaluation has no numeric score to check.')
    protocol = original.protocol_ref or {}
    request = protocol.get('execution_request')
    if not isinstance(request, dict) and (protocol.get('execution_evidence') or {}).get('level') == 'integrated_execution':
        return _rerun_here(check, original, unavailable)
    if not isinstance(request, dict):
        return unavailable('This score was computed outside a queued evaluation, so ModelAnvil cannot re-run it.')
    pool = WorkerPool.all_objects.filter(tenant_id=listing.tenant_id, pk=request.get('pool')).first()
    policy = BudgetPolicy.all_objects.filter(tenant_id=listing.tenant_id, policy_id=request.get('budget_policy_id')).first()
    if pool is None or policy is None:
        return unavailable('The pool or budget the original evaluation used is gone.')
    kept = {k: v for k, v in (original.protocol_ref or {}).items() if k in ('profile', 'training_run_id')}
    rerun = EvaluationRun.all_objects.create(
        tenant_id=listing.tenant_id, project_id=original.project_id, suite_version=original.suite_version,
        candidate_model_version=original.candidate_model_version, baseline_model_version=original.baseline_model_version,
        protocol_ref={**kept, 'score_check_of': str(original.run_id)}, status=EvaluationRun.Status.PENDING)
    try:
        queue_evaluation(rerun, pool=pool, policy=policy, max_tokens=request.get('max_tokens'))
    except Exception as exc:  # noqa: BLE001 - no worker, no budget, changed inputs: all mean "can't re-run now"
        rerun.delete()
        return unavailable(f'Could not start the re-run: {exc}')
    rerun.protocol_ref = {**rerun.protocol_ref, 'score_check_of': str(original.run_id)}
    rerun.save(update_fields=['protocol_ref', 'updated_at'])
    check.rerun = rerun
    check.save(update_fields=['rerun', 'updated_at'])


def _rerun_here(check, original, unavailable) -> None:
    """Small CPU models were scored in-process; score them again the same way, right now."""
    from modelanvil.runners.eval_executor import execute_local_character
    from modelanvil.runners.models import EvaluationRun
    rerun = EvaluationRun.all_objects.create(
        tenant_id=original.tenant_id, project_id=original.project_id, suite_version=original.suite_version,
        candidate_model_version=original.candidate_model_version, baseline_model_version=original.baseline_model_version,
        protocol_ref={'score_check_of': str(original.run_id)}, status=EvaluationRun.Status.PENDING)
    try:
        with transaction.atomic():
            execute_local_character(rerun, tenant=original.tenant_id, project=original.project_id,
                                    max_tokens=int((original.protocol_ref or {}).get('max_tokens') or 8))
    except Exception as exc:  # noqa: BLE001 - weights gone, suite changed: the score can't be re-run
        rerun.refresh_from_db()
        if rerun.status == EvaluationRun.Status.PENDING:
            rerun.delete()
            return unavailable(f'Could not re-run the evaluation: {exc}')
    check.rerun = rerun
    check.save(update_fields=['rerun', 'updated_at'])
    refresh([check])


def refresh(checks) -> None:
    """Settle queued checks whose re-run has finished."""
    from modelanvil.runners.models import EvaluationRun, ScoreCheck
    for check in checks:
        if check.status != ScoreCheck.Status.QUEUED or check.rerun_id is None:
            continue
        rerun = EvaluationRun.all_objects.filter(pk=check.rerun_id).prefetch_related('metrics').first()
        if rerun is None or rerun.status in (EvaluationRun.Status.FAILED, EvaluationRun.Status.CANCELLED):
            check.status, check.reason = ScoreCheck.Status.FAILED, 'The re-run did not finish.'
        elif rerun.status != EvaluationRun.Status.COMPLETED:
            continue
        else:
            observed = [{'key': m.key, 'slice': m.slice_name, 'value': m.value} for m in rerun.metrics.all() if _number(m.value)]
            found = {(m['key'], m['slice']): m['value'] for m in observed}
            misses = [c for c in check.claimed if (c['key'], c['slice']) not in found or not same_score(c['value'], found[(c['key'], c['slice'])])]
            check.observed = observed
            check.status = ScoreCheck.Status.DIFFERS if misses else ScoreCheck.Status.REPRODUCED
            check.reason = '' if not misses else 'The re-run gave a different score.'
        check.checked_at = timezone.now()
        check.save(update_fields=['status', 'reason', 'observed', 'checked_at', 'updated_at'])


def stale(now=None):
    """Published listings with a check that is no longer fresh, for the scheduled re-run."""
    from modelanvil.runners.models import ExchangeListing, ScoreCheck
    cutoff = (now or timezone.now()) - timedelta(days=FRESH_DAYS)
    return (ExchangeListing.all_objects.filter(published_at__isnull=False, withdrawn_at__isnull=True,
                                               score_checks__status=ScoreCheck.Status.REPRODUCED,
                                               score_checks__checked_at__lt=cutoff)
            .select_related('model_version').distinct())


def check_json(check, now=None) -> dict[str, Any]:
    from modelanvil.runners.models import ScoreCheck
    now = now or timezone.now()
    status = check.status
    fresh_until = check.checked_at + timedelta(days=FRESH_DAYS) if check.checked_at and status == ScoreCheck.Status.REPRODUCED else None
    if fresh_until and fresh_until < now:
        status = 'expired'
    headline = next((c for c in check.claimed if c['slice'] == 'all'), None) or (check.claimed[0] if check.claimed else None)
    observed = None
    if headline:
        observed = next((m['value'] for m in check.observed if m['key'] == headline['key'] and m['slice'] == headline['slice']), None)
    return {
        'suite': check.suite or None,
        'evaluation': str(check.claimed_run_id),
        'metric': headline['key'] if headline else None,
        'claimed': headline['value'] if headline else None,
        'observed': observed,
        'status': status,
        'reason': check.reason or None,
        'checked_at': check.checked_at.isoformat() if check.checked_at else None,
        'fresh_until': fresh_until.isoformat() if fresh_until else None,
    }


def checks_for(listing) -> list[dict[str, Any]]:
    from modelanvil.runners.models import ScoreCheck
    checks = list(ScoreCheck.all_objects.filter(listing=listing).order_by('created_at'))
    refresh(checks)
    return [check_json(check) for check in checks]


def verdict(checks: list[dict[str, Any]]) -> str:
    """One word for a listing: checked, partly_checked, checking, differs or unchecked."""
    statuses = [c['status'] for c in checks]
    if 'differs' in statuses:
        return 'differs'
    if 'queued' in statuses:
        return 'checking'
    reproduced = statuses.count('reproduced')
    if reproduced and reproduced == len(statuses):
        return 'checked'
    return 'partly_checked' if reproduced else 'unchecked'


def public_json(listing, *, full: bool = False) -> dict[str, Any]:
    """What anyone may see about a published model. Never names the project or the organization."""
    card = listing.public_passport or {}
    check = passports.verify(card)
    checks = checks_for(listing)
    model = card.get('model') or {}
    payload = {
        'id': str(listing.listing_id),
        'model': {'name': model.get('name'), 'version': model.get('version'), 'description': model.get('description'),
                  'license': model.get('license')},
        'summary': listing.summary,
        'published_at': listing.published_at.isoformat() if listing.published_at else None,
        'digest': card.get('digest'),
        'signature': {'valid': check['valid'], 'issued_here': check['issued_here'], 'key_id': check['key_id']},
        'highlights': exchange.highlights(card),
        'score_checks': checks,
        'verdict': verdict(checks),
    }
    if full:
        payload['passport'] = card
    return payload


STATUS_TEXT = {
    'reproduced': 'Reproduced by this ModelAnvil',
    'expired': 'Reproduced, but the check is older than {days} days',
    'differs': 'Did not reproduce',
    'queued': 'Re-run in progress',
    'failed': 'Re-run did not finish',
    'unavailable': 'Cannot be re-run here',
}


def _score(value) -> str:
    if not _number(value):
        return '—'
    return f'{value * 100:.1f}%' if 0 <= value <= 1 else f'{value:.3f}'


def markdown(payload: dict[str, Any]) -> str:
    """The public model card: the passport's card plus what ModelAnvil's own re-runs found."""
    lines = [passports.markdown(payload['passport']).rstrip('\n'), '', '## Score checks', '',
             'Every score above is a claim until ModelAnvil re-runs the same frozen suite on the same model and gets the same result. '
             f'A reproduced score counts for {FRESH_DAYS} days, then it is re-run.',
             'The signing key of this server is listed as `issuer` at `GET /api/v1/public/models/`, so anyone can check the signature.', '']
    checks = payload.get('score_checks') or []
    if checks:
        lines += ['| Suite | Metric | Claimed | Re-run | Result | Checked |', '|---|---|---|---|---|---|']
        for check in checks:
            text = STATUS_TEXT.get(check['status'], check['status']).format(days=FRESH_DAYS)
            if check.get('reason') and check['status'] in ('unavailable', 'failed'):
                text = f"{text}: {check['reason']}"
            lines.append(f"| {passports._md(check.get('suite'))} | {passports._md(check.get('metric'))} | {_score(check.get('claimed'))} | "
                         f"{_score(check.get('observed'))} | {passports._md(text)} | {(check.get('checked_at') or '—')[:10]} |")
    else:
        lines.append('No scores to check yet.')
    return '\n'.join(lines) + '\n'
