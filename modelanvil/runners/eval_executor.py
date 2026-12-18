"""Baseline evaluation executor with case-level scoring, uncertainty, and slices (WP-07 / TECH-020)."""
from __future__ import annotations

import math
from typing import Any, Callable, Optional
from django.db import transaction
from django.utils import timezone

from modelanvil.runners.models import (
    EvaluationCaseResult,
    EvaluationMetric,
    EvaluationRun,
    EvaluationSuiteVersion,
    ModelVersion,
)

SCORER_VERSION = 'modelanvil.local-scorers.v1'


def default_eval_scorer(
    predicted: str,
    expected: str,
    scorer_type: str = "exact_match",
    config: Optional[dict[str, Any]] = None,
) -> tuple[float, bool]:
    """Score prediction against expected output. Returns (score, passed)."""
    p = (predicted or "").strip()
    e = (expected or "").strip()
    config = config or {}

    if scorer_type == "exact_match":
        passed = (p == e)
        return (1.0 if passed else 0.0), passed

    if scorer_type == "substring":
        passed = (e in p)
        return (1.0 if passed else 0.0), passed

    if scorer_type == "numeric_tolerance":
        tol = float(config.get("tolerance", 1e-4))
        try:
            val_p = float(p)
            val_e = float(e)
            if not math.isfinite(val_p) or not math.isfinite(val_e):
                return 0.0, False
            diff = abs(val_p - val_e)
            passed = diff <= tol
            score = max(0.0, 1.0 - (diff / (abs(val_e) + 1e-8)))
            return score, passed
        except (ValueError, TypeError):
            return 0.0, False

    from modelanvil.runners import task_metrics
    if scorer_type in task_metrics.TASK_SCORERS:
        return task_metrics.score(predicted, expected, scorer_type, config)
    if scorer_type == "plugin_metric":
        from modelanvil.plugins.metrics import score
        return score(predicted, expected, config["metric"])

    # Default fallback
    passed = (p == e)
    return (1.0 if passed else 0.0), passed


def validate_plugin_metric(config):
    """A suite stores a frozen copy of the plugin metric, so scores never depend on the installed plugin."""
    from modelanvil.plugins.metrics import validate_spec
    metric = config.get('metric')
    if (set(config) != {'plugin', 'plugin_version', 'plugin_digest', 'metric'} or not isinstance(metric, dict)
            or set(metric) != {'id', 'name', 'kind', 'options'} or not all(isinstance(config[k], str) and 1 <= len(config[k]) <= 64 for k in ('plugin', 'plugin_version', 'plugin_digest'))
            or not isinstance(metric['id'], str) or not isinstance(metric['name'], str) or len(metric['name']) > 80):
        raise ValueError('Select a plugin metric from an enabled plugin.')
    validate_spec(metric['kind'], metric['options'])


def validate_local_suite(cases, scorer_type, scorer_config, *, require_source_groups=False):
    if not isinstance(cases, list) or not 1 <= len(cases) <= 64:
        raise ValueError('A local evaluation suite requires 1–64 cases.')
    from modelanvil.runners import task_metrics
    if scorer_type not in {'exact_match', 'substring', 'numeric_tolerance', 'plugin_metric', *task_metrics.TASK_SCORERS}:
        raise ValueError('Select exact_match, substring, numeric_tolerance, label, json_match, token_f1, regex or a plugin metric.')
    if not isinstance(scorer_config, dict):
        raise ValueError('Scorer configuration must be a JSON object.')
    if scorer_type in task_metrics.TASK_SCORERS:
        task_metrics.validate_config(scorer_type, scorer_config)
    if scorer_type == 'plugin_metric':
        validate_plugin_metric(scorer_config)
    tolerance = scorer_config.get('tolerance', 0.0001)
    if isinstance(tolerance, bool) or not isinstance(tolerance, (int, float)) or not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError('Numeric tolerance must be a finite nonnegative number.')
    seen = set()
    for case in cases:
        if not isinstance(case, dict):
            raise ValueError('Evaluation cases must be JSON objects.')
        case_id = case.get('case_id')
        if not isinstance(case_id, str) or not 1 <= len(case_id) <= 128 or case_id in seen:
            raise ValueError('Cases require unique case_id strings of 1–128 characters.')
        seen.add(case_id)
        for field, limit in [('input_prompt', 1024), ('expected_output', 4096)]:
            if not isinstance(case.get(field), str) or len(case[field]) > limit:
                raise ValueError(f'{field} must be text up to {limit} characters.')
        if not isinstance(case.get('slice', 'all'), str) or not 1 <= len(case.get('slice', 'all')) <= 64:
            raise ValueError('Slice names must have 1–64 characters.')
        for field in ('source_group_id', 'sample_id'):
            if field in case and (not isinstance(case[field], str) or not 1 <= len(case[field]) <= 128):
                raise ValueError(f'{field} must be an identifier of 1–128 characters when supplied.')

        if require_source_groups:
            group = case.get('source_group_id')
            if not isinstance(group, str) or not 1 <= len(group.strip()) <= 128:
                raise ValueError('Each case needs a source_group_id of 1–128 characters.')
        if scorer_type == 'numeric_tolerance':
            raw = case.get('expected_output')
            try:
                value = float(raw)
            except (TypeError, ValueError):
                raise ValueError('Numeric tolerance scoring is incompatible with non-numeric expected outputs.') from None
            if isinstance(raw, bool) or not math.isfinite(value):
                raise ValueError('Numeric tolerance scoring needs finite expected numbers.')


def case_coverage(run):
    """Recorded, missing and failed counts. Missing cases are never counted as passes."""
    from django.db.models import Count, Q
    total = (run.protocol_ref or {}).get('total_cases')
    if not isinstance(total, int) and run.suite_version_id:
        total = run.suite_version.cases_count
    if hasattr(run, 'case_completed') and hasattr(run, 'case_failed'):
        stats = {'completed': run.case_completed, 'failed': run.case_failed}  # list annotation
    else:
        stats = run.case_results.aggregate(completed=Count('pk'), failed=Count('pk', filter=Q(passed=False)))
    completed = stats['completed'] or 0
    missing = None if not isinstance(total, int) else max(0, total - completed)
    return {'completed': completed, 'missing': missing, 'failed': stats['failed'] or 0, 'total': total}


def frozen_comparison(run):
    """Candidate and baseline deltas are comparable only for one frozen configuration."""
    pins = (run.protocol_ref or {}).get('pins') or {}
    metrics = (run.protocol_ref or {}).get('baseline_metrics') or []
    if not run.baseline_model_version_id:
        return {'compatible': False, 'reason': 'No baseline was frozen with this evaluation.'}
    if run.status != 'completed' or not metrics:
        return {'compatible': False, 'reason': 'Baseline scores stay unavailable until this same frozen run completes. Missing cases are not passes.'}
    decoding = pins.get('decoding') or (run.protocol_ref or {}).get('decoding')
    if decoding != 'greedy':
        return {'compatible': False, 'reason': 'Candidate and baseline were not frozen with the same decoding.'}
    candidate_pin = pins.get('candidate') if isinstance(pins.get('candidate'), dict) else None
    baseline_pin = pins.get('baseline') if isinstance(pins.get('baseline'), dict) else None
    if candidate_pin or baseline_pin:
        if not candidate_pin or not baseline_pin or candidate_pin.get('tokenizer') != baseline_pin.get('tokenizer'):
            return {'compatible': False, 'reason': 'Candidate and baseline do not share the frozen tokenizer.'}
        from modelanvil.runners.guided_evaluation import PROFILE, CONTRACT_DIGEST
        native = ((run.protocol_ref or {}).get('profile') == PROFILE and pins.get('prompt_format') == 'model'
                  and pins.get('contract_digest') == CONTRACT_DIGEST and bool(pins.get('template_sha256')))
        if pins.get('scorer_version') != SCORER_VERSION or not (pins.get('prompt_format') in ('plain', 'native_template') or native):
            return {'compatible': False, 'reason': 'Candidate and baseline do not share the frozen scorer version and template.'}
        return {'compatible': True, 'reason': 'Same frozen suite, scorer version, tokenizer, template and decoding.'}
    if pins.get('baseline_bundle_sha256') or pins.get('baseline_artifact_id'):
        return {'compatible': True, 'reason': 'Candidate and baseline were scored together on one frozen suite.'}
    return {'compatible': False, 'reason': 'Baseline bytes were not frozen with this run.'}




def _aggregate_metrics(results):
    groups = {}
    for result in results:
        for slice_name in dict.fromkeys(['all', result['slice_name']]):
            groups.setdefault(slice_name, []).append(result)
    metrics = []
    for slice_name, cases in groups.items():
        n = len(cases)
        accuracy = sum(c['passed'] for c in cases) / n
        # Wilson intervals retain uncertainty for all-pass/all-fail and small samples.
        z = 1.959963984540054
        denominator = 1 + z * z / n
        center = (accuracy + z * z / (2 * n)) / denominator
        radius = z * math.sqrt(accuracy * (1 - accuracy) / n + z * z / (4 * n * n)) / denominator
        lower, upper = max(0, center - radius), min(1, center + radius)
        bounds = {'lower': round(lower, 4), 'upper': round(upper, 4), 'ci_low': round(lower, 4), 'ci_high': round(upper, 4), 'confidence': 0.95, 'method': 'wilson'}
        metrics.append({'key': 'accuracy', 'slice_name': slice_name, 'value': round(accuracy, 4), 'sample_count': n, 'uncertainty_interval': bounds})
    return metrics


@transaction.atomic
def execute_evaluation_run(run, runner_fn, *, baseline_runner_fn=None, decoding_params=None):
    """Execute actual caller-owned inference; persist scores only after every case succeeds."""
    decoding_params = decoding_params or {'max_tokens': 8}
    results, baseline_results = [], []
    run.status = EvaluationRun.Status.RUNNING
    run.save(update_fields=['status', 'updated_at'])
    for index, case in enumerate(run.suite_version.cases or []):
        case_id = str(case.get('case_id') or case.get('id') or index)
        prompt = str(case.get('input_prompt') or case.get('input') or '')
        expected = str(case.get('expected_output') or '')
        slice_name = str(case.get('slice') or 'all')
        predicted = runner_fn(prompt, decoding_params)
        if not isinstance(predicted, str):
            raise ValueError('Model inference must return decoded text.')
        score, passed = default_eval_scorer(predicted, expected, run.suite_version.scorer_type, run.suite_version.scorer_config)
        if not math.isfinite(score):
            raise ValueError('Scorer returned a non-finite value.')
        result = {'case_id': case_id, 'input_prompt': prompt, 'candidate_output': predicted, 'expected_output': expected, 'score': score, 'passed': passed, 'failure_reason': '' if passed else f'Expected {expected!r}, got {predicted!r}', 'slice_name': slice_name}
        results.append(result)
        if baseline_runner_fn is not None:
            baseline_output = baseline_runner_fn(prompt, decoding_params)
            if not isinstance(baseline_output, str):
                raise ValueError('Baseline inference must return decoded text.')
            baseline_score, baseline_passed = default_eval_scorer(baseline_output, expected, run.suite_version.scorer_type, run.suite_version.scorer_config)
            if not math.isfinite(baseline_score):
                raise ValueError('Baseline scorer returned a non-finite value.')
            baseline_results.append({**result, 'candidate_output': baseline_output, 'score': baseline_score, 'passed': baseline_passed})
    for result in results:
        EvaluationCaseResult.objects.create(tenant_id=run.tenant_id, run=run, **result)
    for metric in _aggregate_metrics(results):
        EvaluationMetric.objects.create(tenant_id=run.tenant_id, run=run, **metric)
    if baseline_results:
        run.protocol_ref = {**run.protocol_ref, 'baseline_results': baseline_results, 'baseline_metrics': _aggregate_metrics(baseline_results)}
    run.status = EvaluationRun.Status.COMPLETED
    run.completed_at = timezone.now()
    run.save(update_fields=['status', 'completed_at', 'protocol_ref', 'updated_at'])
    return run


@transaction.atomic
def run_baseline_evaluation(suite_version: EvaluationSuiteVersion, candidate_model_version: ModelVersion, *, baseline_model_version: Optional[ModelVersion] = None, runner_fn: Optional[Callable[[str, dict[str, Any]], str]] = None, decoding_params: Optional[dict[str, Any]] = None) -> EvaluationRun:
    """Existing callback/fixture entrypoint; the absent callback remains explicitly simulation."""
    decoding_params = decoding_params or {'temperature': 0.0, 'max_tokens': 256, 'seed': 42}
    run = EvaluationRun.objects.create(tenant_id=candidate_model_version.tenant_id, project_id=candidate_model_version.project_id, suite_version=suite_version, candidate_model_version=candidate_model_version, baseline_model_version=baseline_model_version,
        protocol_ref={**decoding_params, 'execution_evidence': {'level': 'integrated_execution' if runner_fn is not None else 'simulation', 'source': 'Caller-supplied runner callback; hardware unverified' if runner_fn is not None else 'Fixture echoes expected answers; no candidate inference'}}, status=EvaluationRun.Status.PENDING)
    if runner_fn is None:
        # Explicit fixture compatibility, never used by the HTTP local execution action.
        outputs = iter(str(c.get('expected_output') or '') for c in suite_version.cases or [])
        runner_fn = lambda _prompt, _params: next(outputs)
    return execute_evaluation_run(run, runner_fn, decoding_params=decoding_params)


def execute_local_evaluation(run, *, tenant, project, max_tokens):
    """Run a pending evaluation in this process on whichever local runtime the candidate uses."""
    from modelanvil.runners.training import general_runtime, runtime as character_runtime
    if run.candidate_model_version.architecture_ref in (character_runtime.RUNTIME_ID, general_runtime.RUNTIME_ID):
        return execute_local_character(run, tenant=tenant, project=project, max_tokens=max_tokens)
    return execute_local_snapshot(run, tenant=tenant, project=project, max_tokens=max_tokens)


def execute_local_snapshot(run, *, tenant, project, max_tokens):
    """Score an imported or trained Safetensors/MLX snapshot through the shared local inference session."""
    from modelanvil.identity.models import check_resource_access
    from modelanvil.runners.capabilities import model_capabilities
    from modelanvil.runners.inference import generate, local_session
    validate_local_suite(run.suite_version.cases, run.suite_version.scorer_type, run.suite_version.scorer_config)
    if not check_resource_access(run.suite_version, project, tenant):
        raise ValueError('Evaluation suite is unavailable in this project.')
    version = run.candidate_model_version
    if run.baseline_model_version_id:
        raise ValueError('Baseline comparison needs the CPU reference runtime; run the candidate alone or use a worker.')
    capability = model_capabilities(version)['chat']
    if not capability['eligible']:
        raise ValueError(capability.get('reason') or 'This model cannot be loaded for local evaluation.')
    devices = capability.get('devices') or []
    device = 'cpu' if 'cpu' in devices else (devices[0] if devices else 'cpu')
    pins = {'version': str(version.model_version_id), 'suite_version_id': str(run.suite_version.suite_version_id),
            'scorer_version': SCORER_VERSION, 'decoding': 'greedy', 'prompt_format': 'plain', 'device': device,
            'environment': {'runtime': 'modelanvil.local-snapshot', 'device': device, 'prompt_format': 'plain',
                            'decoding': 'greedy', 'scorer_version': SCORER_VERSION}}
    run.protocol_ref = {'max_tokens': max_tokens, 'decoding': 'greedy', 'pins': pins,
        'execution_evidence': {'level': 'integrated_execution',
            'source': 'Actual bounded local snapshot inference through the shared runtime; production qualification unavailable.'}}
    with local_session(version, tenant=tenant, project=project, device=device) as session:
        def predict(prompt, params):
            return ''.join(part.get('text', '') for part in generate(
                session, [{'role': 'user', 'content': prompt}], max_tokens=params['max_tokens'],
                temperature=0, prompt_format='plain'))
        execute_evaluation_run(run, predict, decoding_params={'max_tokens': max_tokens})


def execute_local_character(run, *, tenant, project, max_tokens):
    """Run a pending evaluation of a CPU character model in this process, from checksum-verified committed weights."""
    from modelanvil.identity.models import check_resource_access
    from modelanvil.runners.local_execution import load_character_bundle
    from modelanvil.runners.training.engine import TrainingEngine
    validate_local_suite(run.suite_version.cases, run.suite_version.scorer_type, run.suite_version.scorer_config)
    if not check_resource_access(run.suite_version, project, tenant):
        raise ValueError('Evaluation suite is unavailable in this project.')
    candidate, candidate_artifact, verification = load_character_bundle(run.candidate_model_version, tenant=tenant, project=project)
    baseline_runner = None
    pins = {'candidate_artifact_id': str(candidate_artifact.artifact_id), 'candidate_bundle_sha256': candidate_artifact.sha256, 'candidate_weights_sha256': verification['weights_sha256'], 'suite_version_id': str(run.suite_version.suite_version_id), 'scorer_version': SCORER_VERSION, 'decoding': 'greedy', 'prompt_format': 'plain', 'device': 'cpu', 'environment': {'runtime': 'modelanvil.local-cpu-character', 'device': 'cpu', 'prompt_format': 'plain', 'decoding': 'greedy', 'scorer_version': SCORER_VERSION}}
    if run.baseline_model_version_id:
        baseline, baseline_artifact, baseline_verification = load_character_bundle(run.baseline_model_version, tenant=tenant, project=project)
        pins.update(baseline_artifact_id=str(baseline_artifact.artifact_id), baseline_bundle_sha256=baseline_artifact.sha256, baseline_weights_sha256=baseline_verification['weights_sha256'])
        baseline_runner = lambda prompt, params: TrainingEngine.generate_candidate_completion(baseline, prompt, params['max_tokens'])['completion']  # noqa: E731
    extra = {k: v for k, v in (run.protocol_ref or {}).items() if k == 'score_check_of'}
    run.protocol_ref = {'max_tokens': max_tokens, 'decoding': 'greedy', 'pins': pins, **extra, 'execution_evidence': {'level': 'integrated_execution', 'source': 'Actual bounded local CPU character inference from checksum-verified committed weight bundles; production qualification unavailable.'}}
    execute_evaluation_run(run, lambda prompt, params: TrainingEngine.generate_candidate_completion(candidate, prompt, params['max_tokens'])['completion'], baseline_runner_fn=baseline_runner, decoding_params={'max_tokens': max_tokens})
