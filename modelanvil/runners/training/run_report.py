"""Plain-language report for one training run: what was trained, how it went, what to do next.

The run detail page used to lead with leases, attempts and evidence levels. Someone
training a small model wants three answers first:

1. What exactly did this run train (base model, data, method, settings)?
2. Did it learn, and is the result trustworthy (overfitting, plateau, divergence)?
3. Which checkpoint is best, and what should I try next?

Everything here is pure Python over recorded values, so the verdict is reproducible
and testable. It never invents measurements: when a value was not recorded the
field is ``None`` and the verdict says why it cannot decide.
"""
from __future__ import annotations

import math
from typing import Any

from modelanvil.builds import names

# Thresholds are relative so they work for any loss scale.
OVERFIT_RISE = 0.02      # validation loss 2% above its best at the end
BARELY_LEARNED = 0.05    # training loss dropped less than 5% overall
STILL_IMPROVING = 0.03   # training loss still dropped 3%+ over the last third
DIVERGED_RISE = 0.05     # training loss ended 5% above where it started
MIN_POINTS = 3

VERDICTS = (
    'in_progress', 'not_enough_data', 'failed', 'diverged', 'stopped_early', 'overfitting',
    'barely_learned', 'still_improving', 'healthy',
)


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _series(rows, key):
    points = []
    for row in rows or []:
        if not isinstance(row, dict) or not isinstance(row.get('step'), int):
            continue
        value = row.get(key)
        if value is None:
            continue
        points.append((row['step'], value))
    points.sort(key=lambda item: item[0])
    return points


def _mean(values):
    return sum(values) / len(values) if values else None


def _relative(before, after):
    if not _finite(before) or not _finite(after) or before == 0:
        return None
    return (before - after) / abs(before)


def diagnose(training, validation, *, status='completed', early_stop=None, baseline_validation=None):
    """Classify a loss history.

    ``training`` and ``validation`` are lists of (step, loss) in step order.
    Returns a dict with ``verdict`` (one of VERDICTS) and the measurements behind it.
    """
    result = {
        'verdict': 'not_enough_data', 'best_step': None, 'best_validation_loss': None,
        'final_validation_loss': None, 'baseline_validation_loss': baseline_validation if _finite(baseline_validation) else None,
        'validation_improvement': None, 'training_loss_start': None, 'training_loss_end': None,
        'training_improvement': None, 'tail_improvement': None, 'overfit_rise': None,
    }
    if status == 'failed':
        result['verdict'] = 'failed'
        return result
    if any(not _finite(loss) for _, loss in [*training, *validation]):
        result['verdict'] = 'diverged'
        return result

    if validation:
        best_step, best = min(validation, key=lambda item: (item[1], item[0]))
        final_step, final = validation[-1]
        result.update(best_step=best_step, best_validation_loss=best, final_validation_loss=final)
        start = result['baseline_validation_loss'] if result['baseline_validation_loss'] is not None else validation[0][1]
        result['validation_improvement'] = _relative(start, best)
        if final_step != best_step and best:
            result['overfit_rise'] = (final - best) / abs(best)

    if training:
        losses = [loss for _, loss in training]
        window = max(1, len(losses) // 5)
        start, end = _mean(losses[:window]), _mean(losses[-window:])
        result.update(training_loss_start=losses[0], training_loss_end=losses[-1], training_improvement=_relative(start, end))
        third = max(1, len(losses) // 3)
        if len(losses) >= MIN_POINTS:
            tail_start = _mean(losses[-2 * third:-third] if len(losses) >= 2 * third + 1 else losses[:third])
            result['tail_improvement'] = _relative(tail_start, _mean(losses[-third:]))
        if result['best_step'] is None:
            result['best_step'] = training[-1][0]

    if status not in ('completed', 'cancelled'):
        result['verdict'] = 'in_progress'
        return result
    if isinstance(early_stop, dict) and early_stop.get('best_step') is not None:
        result['verdict'] = 'stopped_early'
        result['best_step'] = early_stop['best_step']
        if _finite(early_stop.get('best_validation_loss')):
            result['best_validation_loss'] = early_stop['best_validation_loss']
        return result
    if len(training) < MIN_POINTS and len(validation) < 2:
        return result

    improvement = result['training_improvement']
    if improvement is not None and improvement < -DIVERGED_RISE:
        result['verdict'] = 'diverged'
    elif result['overfit_rise'] is not None and result['overfit_rise'] > OVERFIT_RISE:
        result['verdict'] = 'overfitting'
    elif improvement is not None and improvement < BARELY_LEARNED:
        result['verdict'] = 'barely_learned'
    elif result['tail_improvement'] is not None and result['tail_improvement'] >= STILL_IMPROVING and (
            result['overfit_rise'] is None or result['overfit_rise'] <= 0):
        result['verdict'] = 'still_improving'
    else:
        # Learned and levelled off: more of the same steps are unlikely to help.
        result['verdict'] = 'healthy'
    return result


def _count(value):
    return len(value) if isinstance(value, (list, tuple)) else value if isinstance(value, int) else None


def recipe(run) -> dict[str, Any]:
    """What the run trained, in names a person recognises, from recorded pins and settings."""
    config = run.hardware_config or {}
    pins = config.get('pins') or {}
    hyper = run.hyperparameters or {}
    splits = pins.get('splits') if isinstance(pins.get('splits'), dict) else {}
    base = run.base_model_version
    dataset = run.dataset_revision
    optimizer = pins.get('optimizer') if isinstance(pins.get('optimizer'), dict) else {}
    adapter = pins.get('adapter') if isinstance(pins.get('adapter'), dict) else {}
    source = pins.get('source') if isinstance(pins.get('source'), dict) else {}
    early = pins.get('early_stopping') or hyper.get('early_stopping')
    distillation = pins.get('distillation') or hyper.get('distillation')
    learning_rate = optimizer.get('learning_rate', hyper.get('learning_rate'))
    return {
        'method': run.recipe_type,
        'base_model': {
            'id': str(base.model_version_id), 'name': base.model.name, **names.shown(base), 'version': base.revision_no,
        } if base else None,
        'source_repo': source.get('repo_id'),
        'dataset': {
            'id': str(dataset.revision_id), 'name': dataset.dataset.name, 'revision': dataset.revision_no,
            'rows': dataset.row_count,
        } if dataset else None,
        'examples': {
            'train': _count(splits.get('train')), 'validation': _count(splits.get('validation')), 'test': _count(splits.get('test')),
        },
        'steps': run.total_steps,
        'epochs': hyper.get('epochs'),
        'learning_rate': learning_rate if _finite(learning_rate) else None,
        'adapter_rank': adapter.get('r'),
        'trainable_parameters': pins.get('trainable_parameters'),
        'early_stopping': bool(early),
        'distillation': bool(distillation),
        'seed': run.initialization_seed,
    }


def _duration(run):
    if not run.started_at:
        return None
    end = run.completed_at or run.updated_at
    return (end - run.started_at).total_seconds() if end and end >= run.started_at else None


def _diagnosis(run, checkpoints=None):
    rows = run.metrics_log or []
    training = _series(rows, 'loss')
    validation = _series(rows, 'validation_loss')
    if not validation and checkpoints:
        validation = sorted(
            (c.step, c.metrics.get('validation_loss')) for c in checkpoints
            if isinstance(getattr(c, 'metrics', None), dict) and c.metrics.get('validation_loss') is not None)
    baseline = next((row.get('validation_loss_before_training') for row in rows
                     if isinstance(row, dict) and _finite(row.get('validation_loss_before_training'))), None)
    early = (run.hardware_config or {}).get('early_stop')
    return diagnose(training, validation, status=run.status, early_stop=early, baseline_validation=baseline)


def outcome(run) -> dict[str, Any]:
    """The few values a run list needs; reads only the run row, so listing stays at a flat query count."""
    diagnosis = _diagnosis(run)
    return {key: diagnosis[key] for key in ('verdict', 'best_step', 'best_validation_loss', 'validation_improvement')} | {
        'duration_seconds': _duration(run)}


def report(run, checkpoints=None) -> dict[str, Any]:
    rows = run.metrics_log or []
    diagnosis = _diagnosis(run, checkpoints)
    speeds = [row['tokens_per_second'] for row in rows if isinstance(row, dict) and _finite(row.get('tokens_per_second'))]
    output = run.output_model_version
    return {
        **diagnosis,
        'recipe': recipe(run),
        'duration_seconds': _duration(run),
        'tokens_per_second': _mean(speeds),
        'output_model': {'id': str(output.model_version_id), 'name': output.model.name, **names.shown(output), 'version': output.revision_no} if output else None,
        'evaluation': latest_evaluation(output),
    }


def _version_name(version) -> str | None:
    return f"{version.model.name} · r{version.revision_no}" if version else None


def latest_evaluation(output) -> dict[str, Any] | None:
    """The newest comparison of the trained model, so the report can say whether training helped, not only how loss moved."""
    if output is None:
        return None
    from modelanvil.core.decision_report import result_of
    from modelanvil.runners.eval_executor import case_coverage, frozen_comparison
    from modelanvil.runners.models import EvaluationRun
    evaluation = (EvaluationRun.objects.filter(candidate_model_version=output)
                  .select_related('suite_version__suite', 'baseline_model_version__model', 'candidate_model_version__model')
                  .prefetch_related('metrics').order_by('-created_at').first())
    if evaluation is None:
        return None
    protocol = evaluation.protocol_ref or {}
    return {
        'run_id': str(evaluation.run_id),
        'status': evaluation.status,
        'candidate_name': _version_name(evaluation.candidate_model_version),
        'baseline_name': _version_name(evaluation.baseline_model_version),
        **names.shown(evaluation.candidate_model_version, 'candidate_'), **names.shown(evaluation.baseline_model_version, 'baseline_'),
        'suite_name': evaluation.suite_version.suite.name if evaluation.suite_version_id else None,
        'metrics': [{'key': m.key, 'slice_name': m.slice_name, 'value': m.value, 'sample_count': m.sample_count,
                     'uncertainty_interval': m.uncertainty_interval} for m in evaluation.metrics.all()],
        'baseline_metrics': protocol.get('baseline_metrics') or [],
        'comparison': frozen_comparison(evaluation),
        'case_coverage': case_coverage(evaluation),
        # The shared outcome, so the page shows the same words as the evaluation itself and works out none of its own.
        'result': result_of(evaluation),
    }
