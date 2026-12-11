"""Scoring for sealed predictions: accuracy with a confidence interval, macro F1, a paired test,
cost per 1,000 answers and latency. Predictions are hashed before any label is read."""
from __future__ import annotations

import hashlib
import json
import math
import random
from statistics import median


def commit(predictions):
    """sha256 over the sorted (id, label) pairs: written down before scoring, checkable afterwards."""
    canonical = json.dumps(sorted((p.id, p.label) for p in predictions), separators=(',', ':'))
    return hashlib.sha256(canonical.encode()).hexdigest()


def macro_f1(pairs, labels):
    scores = []
    for label in labels:
        tp = sum(1 for guess, gold in pairs if guess == label and gold == label)
        fp = sum(1 for guess, gold in pairs if guess == label and gold != label)
        fn = sum(1 for guess, gold in pairs if guess != label and gold == label)
        if tp + fn == 0:
            continue
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn)
        scores.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    return sum(scores) / len(scores) if scores else 0.0


def bootstrap_interval(correct, samples=2000, seed=0):
    rng = random.Random(seed)
    n = len(correct)
    means = sorted(sum(correct[rng.randrange(n)] for _ in range(n)) / n for _ in range(samples))
    return means[int(0.025 * samples)], means[int(0.975 * samples) - 1]


def mcnemar(a_correct, b_correct):
    """Exact two-sided McNemar test on paired right/wrong answers."""
    only_a = sum(1 for a, b in zip(a_correct, b_correct) if a and not b)
    only_b = sum(1 for a, b in zip(a_correct, b_correct) if b and not a)
    n = only_a + only_b
    if n == 0:
        return {'only_a': 0, 'only_b': 0, 'p_value': 1.0}
    k = min(only_a, only_b)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return {'only_a': only_a, 'only_b': only_b, 'p_value': min(1.0, 2 * tail)}


def cost_per_1000(predictions, prices):
    """``prices``: USD per million tokens for input, output, cache_read and cache_write. Without prices, the
    cost a contestant reported itself (``reported_cost_usd``, e.g. from ``claude -p``) is used. None if neither."""
    if not prices:
        reported = [(p.usage or {}).get('reported_cost_usd') for p in predictions]
        if reported and all(isinstance(value, (int, float)) for value in reported):
            return round(sum(reported) / len(predictions) * 1000, 4)
        return None
    total = 0.0
    for p in predictions:
        u = p.usage or {}
        total += sum(u.get(f'{key}_tokens', 0) * prices.get(key, 0.0) for key in
                     ('input', 'output', 'cache_read', 'cache_write')) / 1e6
    return round(total / len(predictions) * 1000, 4)


def percentile(values, q):
    values = sorted(values)
    if not values:
        return None
    return values[min(len(values) - 1, int(q * len(values)))]


def score(predictions, answer_key, labels, *, prices=None, exclude=()):
    by_id = {p.id: p for p in predictions}
    if set(by_id) != set(answer_key):
        raise ValueError('Predictions must answer every test item exactly once.')
    ids = [i for i in sorted(answer_key) if i not in set(exclude)]
    correct = [by_id[i].label == answer_key[i] for i in ids]
    low, high = bootstrap_interval(correct)
    latencies = [by_id[i].latency_s for i in ids]
    tokens = {key: sum((by_id[i].usage or {}).get(f'{key}_tokens', 0) for i in ids)
              for key in ('input', 'output', 'cache_read', 'cache_write')}
    return {
        'items': len(ids),
        'accuracy': round(sum(correct) / len(ids), 4),
        'accuracy_95ci': [round(low, 4), round(high, 4)],
        'macro_f1': round(macro_f1([(by_id[i].label, answer_key[i]) for i in ids], labels), 4),
        'unparsed': sum(1 for i in ids if by_id[i].label is None),
        'errors': sum(1 for i in ids if by_id[i].error),
        'latency_ms_p50': round(1000 * median(latencies), 2),
        'latency_ms_p95': round(1000 * percentile(latencies, 0.95), 2),
        'tokens': tokens,
        'cost_usd_per_1000': cost_per_1000([by_id[i] for i in ids], prices),
        '_correct': correct,
    }
