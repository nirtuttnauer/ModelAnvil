"""Plan a small hyperparameter sweep as a grid of ordinary training launches.

Each trial is a normal training run: it goes through the same validation, preflight,
budget reservation and worker queue as a single launch. The sweep only expands the
grid and tags every run so the web app can group and compare them.
"""
from __future__ import annotations

import itertools
import math
import uuid
from copy import deepcopy
from typing import Any

MAX_TRIALS = 8
MAX_VALUES = 8
SWEEP_KEYS = ('learning_rate', 'total_steps', 'initialization_seed')


class SweepError(ValueError):
    pass


def _number(key: str, value: Any) -> float | int:
    if isinstance(value, bool):
        raise SweepError(f'{key} values must be numbers.')
    if key == 'learning_rate':
        if not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 < value <= 1:
            raise SweepError('Learning rates must be numbers above 0 and at most 1.')
        return float(value)
    if not isinstance(value, int):
        raise SweepError(f'{key.replace("_", " ").capitalize()} values must be whole numbers.')
    if key == 'total_steps' and not 1 <= value <= 3000:
        raise SweepError('Step counts must be between 1 and 3000.')
    if key == 'initialization_seed' and not 0 <= value <= 2**31 - 1:
        raise SweepError('Seeds must be between 0 and 2147483647.')
    return value


def expand_grid(vary: Any) -> list[dict[str, Any]]:
    """Return every combination of the varied settings, in a stable order."""
    if not isinstance(vary, dict) or not vary:
        raise SweepError('Choose at least one setting to vary.')
    unknown = set(vary) - set(SWEEP_KEYS)
    if unknown:
        raise SweepError('A sweep can vary only learning rate, steps and seed. Remove: ' + ', '.join(sorted(unknown)) + '.')
    keys = [key for key in SWEEP_KEYS if key in vary]
    columns = []
    for key in keys:
        values = vary[key]
        if not isinstance(values, list) or not values:
            raise SweepError(f'Give at least one value for {key}.')
        if len(values) > MAX_VALUES:
            raise SweepError(f'Use at most {MAX_VALUES} values per setting.')
        parsed = [_number(key, value) for value in values]
        if len(set(parsed)) != len(parsed):
            raise SweepError(f'Remove the repeated {key} value.')
        columns.append(parsed)
    grid = [dict(zip(keys, combo, strict=False)) for combo in itertools.product(*columns)]
    if len(grid) < 2:
        raise SweepError('A sweep needs at least two trials. Add another value.')
    if len(grid) > MAX_TRIALS:
        raise SweepError(f'This grid has {len(grid)} trials. Keep it to {MAX_TRIALS} or fewer.')
    return grid


def trial_payload(base: dict[str, Any], values: dict[str, Any]) -> dict[str, Any]:
    """Apply one grid point to the base launch request."""
    payload = deepcopy(base)
    for key, value in values.items():
        if key == 'learning_rate':
            payload['hyperparameters'] = {**(payload.get('hyperparameters') or {}), 'learning_rate': value}
        else:
            payload[key] = value
    return payload


def trial_label(values: dict[str, Any]) -> str:
    parts = []
    if 'learning_rate' in values:
        parts.append(f"lr {values['learning_rate']:g}")
    if 'total_steps' in values:
        parts.append(f"{values['total_steps']} steps")
    if 'initialization_seed' in values:
        parts.append(f"seed {values['initialization_seed']}")
    return ' · '.join(parts)


def new_sweep_id() -> str:
    return str(uuid.uuid4())


def sweep_tag(sweep_id: str, index: int, values: dict[str, Any], size: int) -> dict[str, Any]:
    return {'id': sweep_id, 'index': index, 'size': size, 'values': values,
            'varied': list(values), 'label': trial_label(values)}
