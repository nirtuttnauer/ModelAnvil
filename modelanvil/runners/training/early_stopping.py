"""Stop a fine-tuning run once held-out validation loss stops improving.

The run evaluates its protected validation split at evenly spaced checkpoints.
After ``patience`` evaluations in a row without beating the best loss by at least
``min_delta``, it stops and the candidate is the checkpoint with the lowest
validation loss (the runtime's existing selection rule). Unused steps are not
charged: the budget settles on committed steps.
"""
from __future__ import annotations

import math

POLICY = 'validation_loss_patience_v1'
DEFAULTS = {'evaluations': 8, 'patience': 2, 'min_delta': 0.0}
LIMITS = {'evaluations': (3, 12), 'patience': (1, 5), 'min_delta': (0.0, 1.0)}


def validate_spec(spec):
    if spec in (None, {}):
        return None
    if not isinstance(spec, dict):
        raise ValueError('Early stopping settings must be an object.')
    unknown = set(spec) - set(DEFAULTS)
    if unknown:
        raise ValueError('Unsupported early stopping settings: ' + ', '.join(sorted(unknown)) + '.')
    value = {}
    for key, (low, high) in LIMITS.items():
        item = spec.get(key, DEFAULTS[key])
        integer = key != 'min_delta'
        if isinstance(item, bool) or (integer and type(item) is not int) or (not integer and not isinstance(item, (int, float))) \
                or not math.isfinite(item) or not low <= item <= high:
            raise ValueError(f'Early stopping {key.replace("_", " ")} must be between {low:g} and {high:g}.')
        value[key] = item if integer else float(item)
    if value['patience'] >= value['evaluations']:
        raise ValueError('Patience must be smaller than the number of evaluations.')
    return {**value, 'policy': POLICY}


def checkpoint_interval(steps, evaluations):
    """Steps between evaluations so a run has about ``evaluations`` checkpoints, the last at the final step."""
    return max(1, math.ceil(steps / evaluations))


def decide(losses, *, patience, min_delta=0.0):
    """Given validation losses in checkpoint order, report the best index and whether to stop now."""
    best_index, best, stale = None, math.inf, 0
    for index, loss in enumerate(losses):
        if not isinstance(loss, (int, float)) or not math.isfinite(loss):
            raise ValueError('Early stopping needs a finite validation loss at every checkpoint.')
        if loss < best - min_delta:
            best_index, best, stale = index, loss, 0
        else:
            stale += 1
    return {'best_index': best_index, 'best_loss': best, 'stale': stale, 'stop': stale >= patience}


def stop_record(checkpoints, spec, total_steps):
    """Early stop record for the latest checkpoint, or None to keep training.

    ``checkpoints`` are (step, validation_loss) pairs in step order, ending with the one just committed.
    """
    if not spec or not checkpoints or checkpoints[-1][0] >= total_steps:
        return None
    verdict = decide([loss for _, loss in checkpoints], patience=spec['patience'], min_delta=spec['min_delta'])
    if not verdict['stop']:
        return None
    step = checkpoints[-1][0]
    return {'policy': spec['policy'], 'stopped_at_step': step, 'planned_steps': total_steps,
            'best_step': checkpoints[verdict['best_index']][0], 'best_validation_loss': verdict['best_loss'],
            'evaluations_without_improvement': verdict['stale'], 'steps_saved': total_steps - step}


def stopped_early(run):
    record = (getattr(run, 'hardware_config', None) or {}).get('early_stop') or {}
    return record.get('stopped_at_step') == run.current_step and run.current_step < run.total_steps
