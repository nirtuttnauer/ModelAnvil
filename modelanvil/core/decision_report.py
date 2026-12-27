"""Compare candidate and baseline cases without treating a small sample as a win."""
from __future__ import annotations

import math

DECISIVE_CASES = 30
SIGNIFICANCE = 0.05

# The one rule for comparing two models on the same cases. Builds, evaluation reports, the CI gate, passports and the
# app all show these four outcomes and none of them works out its own.
BETTER, WORSE, NO_CLEAR_DIFFERENCE, TOO_FEW_CASES = OUTCOMES = ('better', 'worse', 'no_clear_difference', 'too_few_cases')
RELATION = {BETTER: 'improved', WORSE: 'regressed', NO_CLEAR_DIFFERENCE: 'inconclusive', TOO_FEW_CASES: 'inconclusive'}


def mcnemar(a_correct, b_correct):
    """Exact two-sided McNemar test on paired right/wrong answers."""
    only_a = sum(1 for a, b in zip(a_correct, b_correct, strict=False) if a and not b)
    only_b = sum(1 for a, b in zip(a_correct, b_correct, strict=False) if b and not a)
    return {'only_a': only_a, 'only_b': only_b, 'p_value': _exact_p(only_a, only_b)}


def _exact_p(only_a, only_b):
    n = only_a + only_b
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def judge_counts(wins, losses, cases):
    """The outcome for ``cases`` paired answers, of which only the candidate got ``wins`` right and only the baseline ``losses``."""
    p_value = _exact_p(wins, losses)
    if cases < DECISIVE_CASES:
        outcome = TOO_FEW_CASES
    elif p_value >= SIGNIFICANCE:
        outcome = NO_CLEAR_DIFFERENCE
    else:
        outcome = BETTER if wins > losses else WORSE
    return {'outcome': outcome, 'cases': cases, 'wins': wins, 'losses': losses, 'p_value': round(p_value, 6)}


def judge(candidate_passed, baseline_passed):
    """Compare two models on the same cases, given each one's right/wrong answers in the same order."""
    candidate, baseline = list(candidate_passed), list(baseline_passed)
    if len(candidate) != len(baseline):
        raise ValueError('Both models must answer the same cases.')
    paired = mcnemar(candidate, baseline)
    return judge_counts(paired['only_a'], paired['only_b'], len(candidate))


def explain(judged):
    """One sentence of evidence for an outcome, for reports, notes and agents."""
    cases, wins, losses = judged['cases'], judged['wins'], judged['losses']
    counts = f'{wins} case{"" if wins == 1 else "s"} won and {losses} lost out of {cases}'
    if judged['outcome'] == TOO_FEW_CASES:
        return f'{cases} case{"" if cases == 1 else "s"} cannot be called a win or a loss; at least {DECISIVE_CASES} are needed.'
    if judged['outcome'] == NO_CLEAR_DIFFERENCE:
        return f'The difference is small enough to be chance ({counts}), so it cannot be called a win or a loss.'
    return f'The candidate is {judged["outcome"]} than the baseline: {counts}, too lopsided to be chance (p below {SIGNIFICANCE}).'


def wilson_interval(passed, total):
    if type(total) is not int or total < 1 or type(passed) is not int or not 0 <= passed <= total:
        raise ValueError('Uncertainty needs a counted sample.')
    accuracy = passed / total
    z = 1.959963984540054
    denominator = 1 + z * z / total
    center = (accuracy + z * z / (2 * total)) / denominator
    radius = z * math.sqrt(accuracy * (1 - accuracy) / total + z * z / (4 * total * total)) / denominator
    lower, upper = max(0.0, center - radius), min(1.0, center + radius)
    return {'lower': round(lower, 4), 'upper': round(upper, 4), 'confidence': 0.95, 'method': 'wilson'}


def _rows(values, label):
    if not isinstance(values, list) or not values or any(not isinstance(row, dict) for row in values):
        raise ValueError(f'{label} must be a non-empty list of case rows.')
    rows = {}
    for row in values:
        case_id = row.get('case_id')
        passed = row.get('passed')
        if not isinstance(case_id, str) or not case_id or type(passed) is not bool or case_id in rows:
            raise ValueError(f'{label} rows need a unique case id and a boolean pass.')
        slice_name = row.get('slice_name') or row.get('slice') or 'all'
        if not isinstance(slice_name, str) or not slice_name:
            raise ValueError(f'{label} slice names must be text.')
        rows[case_id] = {'passed': passed, 'slice_name': slice_name}
    return rows


def _slice_report(name, candidate_rows, baseline_rows):
    count = len(candidate_rows)
    candidate_passed = sum(row['passed'] for row in candidate_rows)
    baseline_passed = sum(baseline_rows[row['case_id']]['passed'] for row in candidate_rows)
    candidate_interval = wilson_interval(candidate_passed, count)
    baseline_interval = wilson_interval(baseline_passed, count)
    judged = judge([row['passed'] for row in candidate_rows], [baseline_rows[row['case_id']]['passed'] for row in candidate_rows])
    return {
        'slice': name,
        'sample_count': count,
        'candidate_accuracy': round(candidate_passed / count, 4),
        'baseline_accuracy': round(baseline_passed / count, 4),
        'candidate_uncertainty': candidate_interval,
        'baseline_uncertainty': baseline_interval,
        'outcome': judged['outcome'],
        'wins': judged['wins'],
        'losses': judged['losses'],
        'p_value': judged['p_value'],
        'relation': RELATION[judged['outcome']],
    }


def build_report(*, candidate_rows, baseline_rows, evidence_level, status, pins=None, candidate_id=None,
                 baseline_id=None, suite_id=None, runtime_seconds=None):
    """Describe a comparison. Small samples stay inconclusive instead of becoming a win."""
    pins = pins or {}
    report = {
        'eligible': False,
        'production_qualified': False,
        'hardware_qualified': False,
        'loss_is_not_quality': True,
        'minimum_decisive_cases': DECISIVE_CASES,
        'candidate_model_version': candidate_id,
        'baseline_model_version': baseline_id,
        'suite_version': suite_id,
        'prompt_format': pins.get('prompt_format'),
        'candidate_pins': pins.get('candidate'),
        'baseline_pins': pins.get('baseline'),
        'runtime_seconds': runtime_seconds if isinstance(runtime_seconds, (int, float)) and math.isfinite(runtime_seconds) else None,
        'decisive': False,
        'outcome': None,
        'wins': None,
        'losses': None,
        'p_value': None,
        'recommended_outcome': 'unavailable',
        'sample_count': 0,
        'candidate_accuracy': None,
        'baseline_accuracy': None,
        'candidate_uncertainty': None,
        'baseline_uncertainty': None,
        'slices': [],
        'improved_slices': [],
        'regressed_slices': [],
        'gate': {'passed': False, 'reason': 'This comparison cannot support a decision.'},
    }
    if status != 'completed' or evidence_level != 'integrated_execution':
        report['gate']['reason'] = 'A decision report requires a completed comparison with integrated execution evidence.'
        return report
    try:
        candidate = _rows(candidate_rows, 'Candidate')
        baseline = _rows(baseline_rows, 'Baseline')
    except ValueError as exc:
        report['gate']['reason'] = str(exc)
        return report
    if set(candidate) != set(baseline):
        report['gate']['reason'] = 'Candidate and baseline must cover the same cases.'
        return report
    paired = [{'case_id': case_id, **row} for case_id, row in sorted(candidate.items())]
    overall = _slice_report('all', paired, baseline)
    slices = [overall]
    names = sorted({row['slice_name'] for row in paired if row['slice_name'] != 'all'})
    for name in names:
        chosen = [row for row in paired if row['slice_name'] == name]
        slices.append(_slice_report(name, chosen, baseline))
    improved = [row['slice'] for row in slices if row['relation'] == 'improved']
    regressed = [row['slice'] for row in slices if row['relation'] == 'regressed']
    decisive = overall['relation'] in ('improved', 'regressed')
    recommended = 'accept' if overall['outcome'] == BETTER and not regressed else 'reject' if overall['outcome'] == WORSE else 'inconclusive'
    reason = explain({**overall, 'cases': overall['sample_count']})
    if regressed and overall['outcome'] != WORSE:
        reason += f' These groups of cases got worse: {", ".join(regressed)}.'
    report.update({
        'eligible': True,
        'decisive': decisive,
        'outcome': overall['outcome'],
        'wins': overall['wins'],
        'losses': overall['losses'],
        'p_value': overall['p_value'],
        'recommended_outcome': recommended,
        'sample_count': overall['sample_count'],
        'candidate_accuracy': overall['candidate_accuracy'],
        'baseline_accuracy': overall['baseline_accuracy'],
        'candidate_uncertainty': overall['candidate_uncertainty'],
        'baseline_uncertainty': overall['baseline_uncertainty'],
        'slices': slices,
        'improved_slices': improved,
        'regressed_slices': regressed,
        'gate': {'passed': recommended == 'accept', 'reason': reason},
    })
    return report


def report_for_run(run):
    from modelanvil.core.activation import job_timing
    from modelanvil.runners.evidence import evaluation_evidence

    evidence = evaluation_evidence(run)
    protocol = run.protocol_ref or {}
    pins = protocol.get('pins') if isinstance(protocol.get('pins'), dict) else {}
    candidate_rows = [
        {'case_id': row.case_id, 'passed': row.passed, 'slice_name': row.slice_name}
        for row in run.case_results.order_by('case_id')
    ]
    runtime = None
    if run.job_id:
        timing = job_timing(run.job)
        runtime = timing.get('execution_seconds')
    return build_report(
        candidate_rows=candidate_rows,
        baseline_rows=protocol.get('baseline_results') or [],
        evidence_level=evidence.get('level'),
        status=run.status,
        pins=pins,
        candidate_id=str(run.candidate_model_version_id) if run.candidate_model_version_id else None,
        baseline_id=str(run.baseline_model_version_id) if run.baseline_model_version_id else None,
        suite_id=str(run.suite_version_id) if run.suite_version_id else None,
        runtime_seconds=runtime,
    )


def result_of(run):
    """The shared outcome of one evaluation in short: what pages and agents show. ``outcome`` is None when nothing can be compared."""
    report = report_for_run(run)
    return {'outcome': report['outcome'], 'cases': report['sample_count'], 'wins': report['wins'], 'losses': report['losses'],
            'p_value': report['p_value'], 'reason': report['gate']['reason'],
            'slices': [{'slice': row['slice'], 'outcome': row['outcome']} for row in report['slices']]}
