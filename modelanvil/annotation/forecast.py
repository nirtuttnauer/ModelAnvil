"""How many more reviewed labels a campaign probably needs to reach its accuracy goal.

Every closed cycle of a labeling campaign trains on the cumulative reviewed labels and
scores the candidate on the same pinned protected suite. Those (labels, accuracy) pairs
are a learning curve. Error on small supervised tasks usually falls as a power of the
amount of data, so we fit ``error = a * labels ** -b`` (a straight line in log-log space)
and solve it for the goal.

This is an estimate from the campaign's own measurements, never a promise:

- it needs at least three cycles with different label counts and a finite accuracy;
- it refuses to extrapolate when accuracy is not improving, or when the answer is more
  than ``MAX_GROWTH`` times the labels so far;
- its range comes from refitting without each cycle in turn, so one odd cycle shows up as
  a wide range instead of a confident number;
- each cycle also trains for more steps and may start from the previous candidate, so
  the curve mixes more data with more training. The message says so.
"""
import math

MIN_CYCLES = 3
MAX_GROWTH = 20
METHOD = 'power-law-error-v1'


def curve_points(snapshots):
    """(labels, accuracy, cycle) from closed cycles that recorded a finite accuracy, oldest first."""
    points = []
    for snapshot in sorted(snapshots, key=lambda s: s.cycle_no):
        accuracy = (snapshot.qualification or {}).get('accuracy')
        if (isinstance(accuracy, (int, float)) and not isinstance(accuracy, bool) and math.isfinite(accuracy)
                and 0 <= accuracy <= 1 and snapshot.item_count > 0):
            points.append((snapshot.item_count, float(accuracy), snapshot.cycle_no))
    return points


def _fit(points):
    """Least squares of log(error) on log(labels). Returns (a, b, r2) or None."""
    xs = [math.log(n) for n, _acc in points]
    # Perfect accuracy has no error to take a log of; treat it as half a mistake in the suite.
    ys = [math.log(max(1 - acc, 1e-3)) for _n, acc in points]
    mean_x, mean_y = sum(xs) / len(xs), sum(ys) / len(ys)
    spread = sum((x - mean_x) ** 2 for x in xs)
    if spread <= 0:
        return None
    slope = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys, strict=False)) / spread
    intercept = mean_y - slope * mean_x
    total = sum((y - mean_y) ** 2 for y in ys)
    residual = sum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys, strict=False))
    r2 = 1 - residual / total if total > 0 else 1.0
    return math.exp(intercept), -slope, r2


def _labels_for(fit, target):
    a, b, _r2 = fit
    if b <= 0:
        return None
    return (a / (1 - target)) ** (1 / b)


def _round_up(value):
    """Round up to two significant figures, so the answer does not look more exact than it is."""
    if value < 100:
        return math.ceil(value)
    scale = 10 ** (int(math.log10(value)) - 1)
    return int(math.ceil(value / scale) * scale)


def forecast(snapshots, target):
    """Return a dict with a ``state`` and a plain-language ``message``."""
    points = curve_points(snapshots)
    base = {'method': METHOD, 'target_accuracy': target, 'cycles_used': [cycle for _n, _a, cycle in points],
            'current_labels': points[-1][0] if points else 0, 'current_accuracy': points[-1][1] if points else None}
    goal = f'{round(100 * target)}%'
    if points and points[-1][1] >= target:
        return {**base, 'state': 'reached', 'message': f'The latest cycle already reached the {goal} goal.'}
    if len({n for n, _a, _c in points}) < MIN_CYCLES:
        needed = MIN_CYCLES - len({n for n, _a, _c in points})
        return {**base, 'state': 'needs_cycles', 'cycles_short': needed,
                'message': f'Close {needed} more scored {"cycle" if needed == 1 else "cycles"} with new labels to forecast how many labels the {goal} goal needs.'}
    data = [(n, acc) for n, acc, _c in points]
    fit = _fit(data)
    if fit is None or fit[1] <= 0 or points[-1][1] <= points[0][1]:
        return {**base, 'state': 'not_improving',
                'message': 'Accuracy is not rising as labels are added, so more of the same labels may not help. '
                           'Check the guidelines, look at where reviewers disagree, or try another base model.'}
    current = points[-1][0]
    needed = _labels_for(fit, target)
    estimates = [_labels_for(f, target) if f else None for f in (_fit(data[:i] + data[i + 1:]) for i in range(len(data)))]
    base.update({'fit': {'a': fit[0], 'b': fit[1], 'r2': round(fit[2], 3)}})
    if None in estimates:
        return {**base, 'state': 'unsteady',
                'message': 'The cycles so far disagree too much to forecast: leaving one out flips the trend. '
                           'Close another cycle with new labels and look again.'}
    if needed is None or needed > current * MAX_GROWTH or any(value > current * MAX_GROWTH for value in estimates):
        return {**base, 'state': 'out_of_reach', 'max_growth': MAX_GROWTH,
                'message': f'At the current pace the {goal} goal needs more than {MAX_GROWTH} times the {current} labels so far. '
                           'More labels alone are unlikely to get there; a larger base model or clearer guidelines may.'}
    total = max(_round_up(needed), current + 1)
    low = max(current + 1, _round_up(min(estimates + [needed])))
    high = max(total, _round_up(max(estimates + [needed])))
    more, more_low, more_high = total - current, low - current, high - current
    span = '' if more_low == more_high else f' (likely {more_low} to {more_high})'
    return {**base, 'state': 'forecast', 'labels_needed': total, 'more_labels': more, 'range': [low, high],
            'message': f'About {more} more reviewed labels{span} should reach the {goal} goal, '
                       f'from {len(points)} cycles so far. Each cycle also trains longer, so treat this as a guide, not a promise.'}


def campaign_forecast(campaign):
    """The forecast for a campaign that runs real cycles, or None when it scores nothing."""
    config = (campaign.configuration or {}).get('cycle')
    if not isinstance(config, dict):
        return None
    target = config.get('min_accuracy', 0.7)
    if not isinstance(target, (int, float)) or not 0 < target < 1:
        return None
    return forecast(list(campaign.snapshots.all()), float(target))
