"""Experimental: model memory, a record of what each version on a deployment learned and why it went live.

Off unless ``MODELANVIL_EXPERIMENTAL_MODEL_MEMORY=1``. Every time a deployment starts serving another version (a
deploy, a canary promotion, a self-improvement promotion or a rollback), one entry is written with:

* **learned**: for a self-improvement cycle, how many inbox fixes it trained on, broken down by reason, with up to
  12 of them (the question, the bad answer and the corrected one, each cut to 200 characters); for any other
  ModelAnvil training run, the dataset, steps, base model and the training report's verdict;
* **scores**: the regression gate the cycle passed (accuracy against the base model, improved and regressed slices);
* **canary**: how the version did on live traffic before it was promoted, next to the version it replaced.

Entries are written at the moment of the change, so they stay true after failure reports expire or runs are cleaned
up. Question and answer text older than the project's measurement retention period is hidden at once and dropped by
the clean-up service (``modelanvil.ops.cleanup``); the counts stay. At most 100 entries are kept per deployment.
"""
from __future__ import annotations

import logging
from collections import Counter
from datetime import timedelta

from django.db import transaction
from django.utils import timezone

from modelanvil import experiments
from modelanvil.builds import names

logger = logging.getLogger(__name__)

FLAG = experiments.variable('MODEL_MEMORY')
MAX_ENTRIES = 100
MAX_FIXES = 12
SNIPPET = 200


def feature_enabled() -> bool:
    return experiments.enabled('MODEL_MEMORY')


def _cut(text) -> str:
    text = ' '.join(str(text or '').split())
    return text if len(text) <= SNIPPET else text[:SNIPPET - 1].rstrip() + '…'


def _last(messages, role) -> str:
    for message in reversed(messages or []):
        if isinstance(message, dict) and message.get('role') == role and isinstance(message.get('content'), str):
            return message['content']
    return ''


def _fixes(cycle) -> dict:
    from modelanvil.runners.failure_inbox import current
    from modelanvil.runners.models import ChatExample, FailureReport
    from modelanvil.runners.self_improvement import _uuids
    ids = _uuids(cycle.failure_ids)
    rows = list(current(FailureReport.all_objects.filter(failure_id__in=ids)).order_by('created_at', 'pk'))
    examples = {str(e.example_id): e for e in ChatExample.all_objects.filter(
        example_id__in=_uuids([(r.outcome or {}).get('example_id') for r in rows]))}
    shown = []
    for row in rows[:MAX_FIXES]:
        example = examples.get(str((row.outcome or {}).get('example_id')))
        shown.append({'reason': row.reason, 'question': _cut(_last(row.messages, 'user')), 'bad': _cut(row.reply),
                      'fixed': _cut(_last(example.messages, 'assistant')) if example else ''})
    return {'fix_count': len(ids), 'reasons': dict(Counter(r.reason for r in rows).most_common()), 'fixes': shown}


def _gate_scores(gate) -> dict:
    if not isinstance(gate, dict) or not gate:
        return {}
    keys = ('outcome', 'candidate_accuracy', 'baseline_accuracy', 'sample_count', 'improved_slices', 'regressed_slices')
    return {'against': 'base_model', **{key: gate.get(key) for key in keys if gate.get(key) is not None}}


def _training(version) -> dict:
    from modelanvil.runners.self_improvement import lineage_run
    from modelanvil.runners.training import run_report
    run = lineage_run(version)
    if run is None:
        return {'source': 'none'}
    revision = run.dataset_revision
    try:
        verdict = run_report.outcome(run).get('verdict')
    except Exception:  # a report that cannot be read leaves the verdict out
        verdict = None
    return {'source': 'training_run', 'training_run_id': str(run.run_id), 'total_steps': run.total_steps,
            'recipe': run.recipe_type, 'verdict': verdict,
            'base_model': run.base_model_version.model.name if run.base_model_version_id else '',
            'dataset': f'{revision.dataset.name} r{revision.revision_no}' if revision else '',
            'rows': revision.row_count if revision else None}


def _canary(deployment, version) -> dict:
    from modelanvil.runners.models import DeploymentCanary
    row = (DeploymentCanary.all_objects.filter(deployment=deployment, candidate_version=version, status__in=('running', 'promoted'))
           .order_by('-created_at', '-pk').first())
    if row is None:
        return {}
    minutes = max(1, int((timezone.now() - row.created_at).total_seconds() // 60))
    return {'percent': row.percent, 'minutes': minutes, 'requests': row.canary_requests, 'bad': row.canary_bad,
            'live_requests': row.stable_requests, 'live_bad': row.stable_bad}


def remember(deployment, *, version, previous_uuid, how, actor):
    """Write the entry for ``version`` going live. Never raises: a deploy must not fail over its memory."""
    if not feature_enabled():
        return None
    try:
        with transaction.atomic():
            return _remember(deployment, version=version, previous_uuid=previous_uuid, how=how, actor=actor)
    except Exception:
        logger.exception('Model memory could not be written')
        return None


def _remember(deployment, *, version, previous_uuid, how, actor):
    from django.db.models import Max

    from modelanvil.runners.models import ImprovementCycle, ModelMemoryEntry
    entries = ModelMemoryEntry.all_objects.filter(deployment=deployment)
    earlier = entries.filter(version_uuid=version.model_version_id).order_by('created_at', 'pk').first()
    sequence = earlier.sequence if earlier else (entries.aggregate(top=Max('sequence'))['top'] or 0) + 1
    learned, scores, canary = {}, {}, {}
    if how == 'rollback':
        learned = {'source': 'rollback'}
    else:
        cycle = (ImprovementCycle.all_objects.filter(deployment=deployment, candidate_version_id=version.model_version_id)
                 .order_by('-created_at', '-pk').first())
        if cycle is not None:
            learned = {'source': 'self_improvement', 'cycle_id': str(cycle.cycle_id), 'example_count': cycle.example_count,
                       'training_run_id': str(cycle.training_run_id) if cycle.training_run_id else None, **_fixes(cycle)}
            scores = _gate_scores(cycle.gate)
        else:
            learned = _training(version)
        if how == 'canary':
            canary = _canary(deployment, version)
    entry = ModelMemoryEntry.all_objects.create(
        tenant_id=deployment.tenant_id, project_id=deployment.project_id, deployment=deployment, sequence=sequence,
        model_version=version, version_uuid=version.model_version_id, previous_version_uuid=previous_uuid,
        model_name=version.model.name[:180], revision_no=version.revision_no, how=how, actor=str(actor or ''),
        learned=learned, scores=scores, canary=canary)
    stale = list(entries.order_by('-created_at', '-pk').values_list('pk', flat=True)[MAX_ENTRIES:])
    if stale:
        ModelMemoryEntry.all_objects.filter(pk__in=stale).delete()
    return entry


def expired(tenant, now):
    """Entries whose question and answer text is past its project's retention period and still stored."""
    from modelanvil.core.privacy import past_retention
    from modelanvil.runners.models import ModelMemoryEntry
    return ModelMemoryEntry.all_objects.filter(past_retention(tenant, now), tenant_id=tenant, learned__has_key='fixes').exclude(
        learned__has_key='text_expired')


def scrub(pk, now) -> int:
    """Drop one entry's question and answer text for good and keep its counts."""
    from modelanvil.runners.models import ModelMemoryEntry
    with transaction.atomic():
        entry = ModelMemoryEntry.all_objects.select_for_update().filter(pk=pk).first()
        if entry is None or not expired(entry.tenant_id, now).filter(pk=pk).exists():
            return 0
        entry.learned = _without_text(entry.learned)
        entry.save(update_fields=['learned', 'updated_at'])
        return 1


def scrub_expired(deployment) -> int:
    """Drop expired text from one deployment's entries now, instead of at the next scheduled clean-up."""
    now = timezone.now()
    return sum(scrub(pk, now) for pk in list(expired(deployment.tenant_id, now).filter(deployment=deployment).values_list('pk', flat=True)))


def _without_text(learned) -> dict:
    return {**learned, 'fixes': [], 'text_expired': True}


def as_json(entry, *, text_until=None) -> dict:
    """``text_until`` hides text from before that moment, also when it is still stored."""
    learned = entry.learned
    if text_until is not None and entry.created_at < text_until and learned.get('fixes'):
        learned = _without_text(learned)
    return {'entry_id': str(entry.entry_id), 'sequence': entry.sequence, 'how': entry.how,
            'model_version_id': str(entry.version_uuid), 'previous_version_id': str(entry.previous_version_uuid) if entry.previous_version_uuid else None,
            'model_name': entry.model_name, 'revision_no': entry.revision_no, 'actor': entry.actor,
            'learned': learned, 'scores': entry.scores, 'canary': entry.canary, 'at': entry.created_at.isoformat()}


def summary(deployment) -> dict:
    """The headline: which version is live, how many mistakes self-improvement fixed, and how accuracy moved."""
    from modelanvil.runners.models import ModelMemoryEntry
    from modelanvil.core.privacy import project_policy
    days = project_policy(deployment.tenant_id, deployment.project_id)['measurement_retention_days']
    text_until = timezone.now() - timedelta(days=max(1, int(days)))
    entries = list(ModelMemoryEntry.all_objects.filter(deployment=deployment).order_by('-created_at', '-pk'))
    fixed = sum(int(e.learned.get('fix_count') or 0) for e in entries if e.learned.get('source') == 'self_improvement' and e.how != 'rollback')
    made = names.built_versions(e.version_uuid for e in entries[:50])
    scored = [e.scores for e in reversed(entries) if isinstance(e.scores.get('candidate_accuracy'), (int, float))]
    return {'available': True, 'flag': FLAG, 'live_sequence': entries[0].sequence if entries else None,
            'versions': len({e.version_uuid for e in entries}), 'fixes': fixed,
            'first_accuracy': scored[0].get('baseline_accuracy') if scored else None,
            'latest_accuracy': scored[-1].get('candidate_accuracy') if scored else None,
            'entries': [{**as_json(e, text_until=text_until), 'built_version': made.get(str(e.version_uuid))} for e in entries[:50]]}
