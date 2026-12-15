"""Reproducible labeling-UX benchmark fixtures and analysis (#291).

The benchmark compares ModelAnvil with dedicated annotation tools on one fixed
dataset. This module owns the deterministic dataset, the notional gold labels
and the metric calculations. Human times are supplied by the protocol
operators; nothing here invents them.
"""
from __future__ import annotations

import hashlib
import json
import statistics
from pathlib import Path

VERSION = 1
CLASSIFICATION_COUNT = 500
PREFERENCE_COUNT = 200
CLASSES = ('positive', 'negative', 'neutral')

# Authored, bundled sentences. No network access or user data is required.
_TEXTS = (
    'Fast local inference keeps the review queue responsive.',
    'The batch ran out of memory on a large input.',
    'Support answered my refund question in one day.',
    'The export finished but the file was empty.',
    'Onboarding took a few minutes and no GPU was needed.',
    'The worker stopped in the middle of the evaluation.',
    'The report clearly separates accepted and corrected labels.',
    'A stale lease blocked the next training cycle.',
    'The keyboard flow let me review without the mouse.',
    'The artifact checksum did not match the manifest.',
)


def _text(index: int) -> str:
    return f'{_TEXTS[index % len(_TEXTS)]} [fixture {index:04d}]'


def _gold(index: int) -> str:
    return CLASSES[index % len(CLASSES)]


def classification_rows() -> list[dict]:
    return [
        {
            'id': f'classification-{index:04d}',
            'text': _text(index),
            'source_group_id': f'group-{index % 50:02d}',
            'gold_label': _gold(index),
        }
        for index in range(CLASSIFICATION_COUNT)
    ]


def preference_rows() -> list[dict]:
    rows = []
    for index in range(PREFERENCE_COUNT):
        first, second = _text(index), _text(index + 3)
        rows.append({
            'id': f'preference-{index:04d}',
            'prompt': f'Which response is more helpful? [fixture {index:04d}]',
            'candidate_a': first,
            'candidate_b': second,
            'gold_choice': 'candidate_a' if index % 2 == 0 else 'candidate_b',
        })
    return rows


def dataset() -> dict:
    rows = {'classification': classification_rows(), 'preference': preference_rows()}
    payload = json.dumps(rows, sort_keys=True, separators=(',', ':')).encode('utf-8')
    return {
        'version': VERSION,
        'provenance': 'authored:modelanvil-labeling-benchmark-v1',
        'network_required': False,
        'rows': rows,
        'sha256': hashlib.sha256(payload).hexdigest(),
    }


def write_dataset(directory: str | Path) -> dict[str, Path]:
    """Write JSONL files plus a manifest; returns the paths by split name."""
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    data = dataset()
    paths = {}
    for split, rows in data['rows'].items():
        path = root / f'{split}.jsonl'
        path.write_text(''.join(json.dumps(row, sort_keys=True) + '\n' for row in rows), encoding='utf-8')
        paths[split] = path
    manifest = {key: value for key, value in data.items() if key != 'rows'}
    manifest['files'] = {split: path.name for split, path in paths.items()}
    (root / 'manifest.json').write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    paths['manifest'] = root / 'manifest.json'
    return paths


def labels_per_hour(labels: int, seconds: float) -> float | None:
    if seconds <= 0 or labels < 1:
        return None
    return round(labels / (seconds / 3600), 1)


def agreement(rows: list[dict], label_key: str, gold_key: str) -> float | None:
    if not rows:
        return None
    return round(sum(row.get(label_key) == row.get(gold_key) for row in rows) / len(rows), 4)


def levenshtein(left: str, right: str) -> int:
    previous = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        current = [i]
        for j, b in enumerate(right, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (a != b)))
        previous = current
    return previous[-1]


def correction_effort(rows: list[dict], predicted_key: str, final_key: str) -> dict:
    """Accepted-without-edit share and mean edit distance over corrected rows."""
    accepted = [row for row in rows if row.get(predicted_key) == row.get(final_key)]
    corrected = [row for row in rows if row.get(predicted_key) != row.get(final_key)]
    distances = [levenshtein(str(row.get(predicted_key) or ''), str(row.get(final_key) or '')) for row in corrected]
    return {
        'accepted_without_edit_rate': round(len(accepted) / len(rows), 4) if rows else None,
        'corrected_count': len(corrected),
        'mean_edit_distance_on_corrections': round(statistics.mean(distances), 3) if distances else None,
    }


def summarize(run: dict) -> dict:
    """One tool's recorded session: durations in seconds, counts, and export steps."""
    required = ('tool', 'version', 'started_at_seconds', 'first_label_seconds', 'review_seconds',
                'labels', 'export_steps', 'rows')
    missing = [key for key in required if key not in run]
    if missing:
        raise ValueError(f'Benchmark run is missing {", ".join(missing)}.')
    if run['labels'] < 1 or run['review_seconds'] <= 0 or run['first_label_seconds'] < 0:
        raise ValueError('Benchmark run needs positive durations and at least one label.')
    rows = run['rows']
    return {
        'tool': run['tool'],
        'version': run['version'],
        'time_to_first_label_seconds': round(run['started_at_seconds'] + run['first_label_seconds'], 1),
        'labels_per_hour': labels_per_hour(run['labels'], run['review_seconds']),
        'agreement_with_gold': agreement(rows, 'label', 'gold_label'),
        'preference_agreement_with_gold': agreement(rows, 'choice', 'gold_choice'),
        'correction': correction_effort(rows, 'prediction', 'label'),
        'export_steps': run['export_steps'],
    }


def report(runs: list[dict]) -> dict:
    """Summaries plus the top friction fixes named by the operators."""
    summaries = [summarize(run) for run in runs]
    by_metric = {}
    for key in ('time_to_first_label_seconds', 'labels_per_hour', 'agreement_with_gold', 'export_steps'):
        values = [entry[key] for entry in summaries if entry[key] is not None]
        if values:
            by_metric[key] = {'min': min(values), 'max': max(values), 'median': round(statistics.median(values), 3)}
    return {
        'protocol': 'modelanvil-labeling-ux-benchmark-v1',
        'dataset_sha256': dataset()['sha256'],
        'tools': summaries,
        'across_tools': by_metric,
        'friction_fixes': [fix for run in runs for fix in run.get('friction_fixes', [])],
        'note': 'Human-subject timings must come from recorded sessions; this report computes them and never estimates them.',
    }
