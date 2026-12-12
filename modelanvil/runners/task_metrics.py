"""Task-aware scoring for small-model evaluations, and a before/after report.

Exact match is the wrong yardstick for most SLM tasks: a support answer can be right
without matching word for word, a JSON extractor can be right with keys in another
order, and a classifier's accuracy hides that it only ever predicts the majority label.
These scorers pick the measure that fits the task:

- ``label``: classification. The answer is mapped to one of the known labels; the report
  adds balanced accuracy, macro F1, per-label precision/recall and a confusion matrix.
- ``json_match``: structured extraction. Share of expected fields reproduced exactly.
- ``token_f1``: free text. Word-overlap F1 (SQuAD style), passing at a threshold.
- ``regex``: the answer must match a pattern given in the suite configuration.

Everything here is pure Python so it runs the same on a worker, in the API and in tests.
"""
from __future__ import annotations

import json
import math
import re
import string
from collections import Counter

TASK_SCORERS = ('label', 'json_match', 'token_f1', 'regex')
_PUNCTUATION = str.maketrans('', '', string.punctuation)
_ARTICLES = re.compile(r'\b(a|an|the)\b')


def normalize(text):
    text = (text or '').lower().translate(_PUNCTUATION)
    return ' '.join(_ARTICLES.sub(' ', text).split())


def token_f1(predicted, expected):
    pred, gold = normalize(predicted).split(), normalize(expected).split()
    if not pred or not gold:
        return float(pred == gold)
    common = sum((Counter(pred) & Counter(gold)).values())
    if not common:
        return 0.0
    precision, recall = common / len(pred), common / len(gold)
    return 2 * precision * recall / (precision + recall)


def _parse_json(text):
    text = (text or '').strip()
    fenced = re.search(r'```(?:json)?\s*(.+?)```', text, re.S)
    if fenced:
        text = fenced.group(1).strip()
    try:
        return json.loads(text)
    except (ValueError, TypeError):
        start, end = text.find('{'), text.rfind('}')
        if 0 <= start < end:
            try:
                return json.loads(text[start:end + 1])
            except ValueError:
                return None
    return None


def _flatten(value, prefix=''):
    if isinstance(value, dict):
        items = {}
        for key, inner in value.items():
            items.update(_flatten(inner, f'{prefix}{key}.'))
        return items or {prefix.rstrip('.'): {}}
    return {prefix.rstrip('.'): value}


def json_match(predicted, expected):
    """Share of the expected fields that the prediction reproduces; 0 when it is not JSON."""
    gold = _parse_json(expected)
    pred = _parse_json(predicted)
    if pred is None:
        return 0.0
    if not isinstance(gold, dict) or not isinstance(pred, dict):
        return float(pred == gold)
    gold_fields, pred_fields = _flatten(gold), _flatten(pred)
    if not gold_fields:
        return 1.0
    def same(a, b):
        return normalize(a) == normalize(b) if isinstance(a, str) and isinstance(b, str) else a == b
    return sum(1 for key, value in gold_fields.items() if key in pred_fields and same(pred_fields[key], value)) / len(gold_fields)


def predicted_label(predicted, labels, strict=False):
    """Map free text to one label: exact, then first line, then the only label mentioned.

    ``strict`` stops before "the only label mentioned", so a long reply that merely uses the word does not count."""
    lookup = {normalize(label): label for label in labels}
    text = normalize(predicted)
    if text in lookup:
        return lookup[text]
    first = normalize((predicted or '').strip().splitlines()[0] if (predicted or '').strip() else '')
    if first in lookup:
        return lookup[first]
    mentioned = [label for key, label in lookup.items() if key and re.search(rf'\b{re.escape(key)}\b', text)]
    for key, label in sorted(lookup.items(), key=lambda item: -len(item[0])):
        # "Billing. Because ..." counts; "Billing or other" names two labels and does not.
        if key and first.startswith(key + ' ') and all(normalize(other) in key for other in mentioned):
            return label
    return mentioned[0] if len(mentioned) == 1 and not strict else None


def score(predicted, expected, scorer_type, config):
    """(score, passed) for the task scorers."""
    config = config or {}
    if scorer_type == 'label':
        label = predicted_label(predicted, config.get('labels') or [expected], strict=bool(config.get('strict')))
        passed = label is not None and normalize(label) == normalize(expected)
        return float(passed), passed
    if scorer_type == 'json_match':
        value = json_match(predicted, expected)
        return value, value >= config.get('threshold', 1.0)
    if scorer_type == 'token_f1':
        value = token_f1(predicted, expected)
        return value, value >= config.get('threshold', 0.5)
    if scorer_type == 'regex':
        passed = re.search(config['pattern'], (predicted or '').strip(), re.I if config.get('ignore_case', True) else 0) is not None
        return float(passed), passed
    raise ValueError(f'Unknown task scorer {scorer_type}.')


def validate_config(scorer_type, config):
    if scorer_type == 'label':
        labels = config.get('labels')
        if (not isinstance(labels, list) or not 2 <= len(labels) <= 32
                or any(not isinstance(label, str) or not 1 <= len(label.strip()) <= 64 for label in labels)
                or len({normalize(label) for label in labels}) != len(labels)):
            raise ValueError('Label scoring needs 2–32 distinct labels of up to 64 characters.')
    if scorer_type in ('json_match', 'token_f1'):
        threshold = config.get('threshold', 1.0 if scorer_type == 'json_match' else 0.5)
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not 0 < threshold <= 1:
            raise ValueError('Pass thresholds must be between 0 and 1.')
    if scorer_type == 'regex':
        pattern = config.get('pattern')
        if not isinstance(pattern, str) or not 1 <= len(pattern) <= 200:
            raise ValueError('Regex scoring needs a pattern of 1–200 characters.')
        try:
            re.compile(pattern)
        except re.error as exc:
            raise ValueError(f'The regex pattern is invalid: {exc}.') from None


def suggest_scorer(cases):
    """Pick the scorer that fits the expected answers, with a sentence saying why."""
    answers = [str(case.get('expected_output', '')).strip() for case in cases]
    answers = [answer for answer in answers if answer]
    if not answers:
        return {'scorer_type': 'exact_match', 'scorer_config': {}, 'reason': 'No expected answers to inspect yet.'}
    if all(isinstance(_parse_json(answer), dict) for answer in answers):
        return {'scorer_type': 'json_match', 'scorer_config': {'threshold': 1.0},
                'reason': 'Every expected answer is a JSON object, so each field is checked; key order and spacing do not matter.'}
    try:
        values = [float(answer) for answer in answers]
        if all(math.isfinite(value) for value in values):
            return {'scorer_type': 'numeric_tolerance', 'scorer_config': {'tolerance': 0.0001},
                    'reason': 'Every expected answer is a number, so answers are compared numerically.'}
    except ValueError:
        pass
    distinct = {normalize(answer): answer for answer in answers}
    short = all(len(answer) <= 40 and len(answer.split()) <= 4 for answer in answers)
    if short and 2 <= len(distinct) <= 16 and len(answers) >= 2 * len(distinct):
        labels = sorted(distinct.values(), key=str.lower)
        return {'scorer_type': 'label', 'scorer_config': {'labels': labels},
                'reason': f'The expected answers are {len(labels)} repeated labels, so this is scored as classification with balanced accuracy and per-label F1.'}
    if all(len(answer.split()) <= 5 for answer in answers):
        return {'scorer_type': 'exact_match', 'scorer_config': {},
                'reason': 'Expected answers are short, so they must match exactly after trimming spaces.'}
    return {'scorer_type': 'token_f1', 'scorer_config': {'threshold': 0.5},
            'reason': 'Expected answers are full sentences, so word overlap (F1) is scored; half the words in common counts as a pass.'}


def _classification(rows, labels, side):
    keys = [*labels, 'Other']
    confusion = {gold: dict.fromkeys(keys, 0) for gold in labels}
    for row in rows:
        gold = next((label for label in labels if normalize(label) == normalize(row['expected'])), None)
        if gold is None:
            continue
        guess = predicted_label(row[side], labels) or 'Other'
        confusion[gold][guess] += 1
    per_label = []
    for label in labels:
        tp = confusion[label][label]
        support = sum(confusion[label].values())
        predicted = sum(confusion[gold][label] for gold in labels)
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_label.append({'label': label, 'precision': precision, 'recall': recall, 'f1': f1, 'support': support})
    present = [item for item in per_label if item['support']]
    balanced = round(sum(item['recall'] for item in present) / len(present), 4) if present else 0.0
    macro = round(sum(item['f1'] for item in present) / len(present), 4) if present else 0.0
    for item in per_label:
        item.update({key: round(item[key], 4) for key in ('precision', 'recall', 'f1')})
    return {'balanced_accuracy': balanced, 'macro_f1': macro, 'per_label': per_label, 'confusion': confusion}


def task_report(rows, scorer_type, config):
    """Before/after summary. Each row: case_id, expected, candidate, baseline (or None), candidate_score, baseline_score."""
    config = config or {}
    n = len(rows)
    paired = [row for row in rows if row.get('baseline') is not None]
    def mean(values):
        return round(sum(values) / len(values), 4) if values else None
    report = {'scorer_type': scorer_type, 'cases': n,
              'candidate': {'mean_score': mean([row['candidate_score'] for row in rows]),
                            'pass_rate': mean([float(row['candidate_passed']) for row in rows])},
              'baseline': {'mean_score': mean([row['baseline_score'] for row in paired]),
                           'pass_rate': mean([float(row['baseline_passed']) for row in paired])} if paired else None}
    improved = [row['case_id'] for row in paired if row['candidate_score'] > row['baseline_score'] + 1e-9]
    regressed = [row['case_id'] for row in paired if row['candidate_score'] + 1e-9 < row['baseline_score']]
    report['changes'] = {'improved': len(improved), 'regressed': len(regressed), 'unchanged': len(paired) - len(improved) - len(regressed),
                         'improved_cases': improved[:64], 'regressed_cases': regressed[:64]}
    if scorer_type == 'label':
        labels = config.get('labels') or sorted({row['expected'] for row in rows})
        report['candidate'].update(_classification(rows, labels, 'candidate'))
        if paired:
            report['baseline'].update(_classification(paired, labels, 'baseline'))
        report['headline'] = 'balanced_accuracy'
    else:
        report['headline'] = 'mean_score' if scorer_type in ('token_f1', 'json_match') else 'pass_rate'
    before = report['baseline'][report['headline']] if report['baseline'] else None
    after = report['candidate'][report['headline']]
    report['delta'] = round(after - before, 4) if before is not None and after is not None else None
    return report
