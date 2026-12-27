"""Read-only admission preview; launch repeats every check before reserving compute."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from django.conf import settings
from django.core import signing
from django.utils import timezone

from modelanvil.artifacts.storage import artifact_storage_backend
from modelanvil.budgets.models import BudgetReservation
from modelanvil.jobs.models import Worker
from modelanvil.runners.models import TrainingRun
from modelanvil.runners.training.registry import capable_worker, resolve_inputs, runtime_for_architecture, checkpoint_bundle
from modelanvil.runners.training.runtime import digest

TOKEN_SALT = 'modelanvil.training-preflight.v1'
TOKEN_MAX_AGE = 600


def classify_reason(message):
    text = message.lower()
    if any(word in text for word in ('worker', 'memory', 'pool')):
        return 'capacity', 'Activate a pool with a free worker slot and the declared runtime and memory.'
    if 'budget' in text:
        return 'budget', 'Select an enabled training_steps policy with sufficient remaining budget.'
    return 'compatibility', 'Select matching published data, base weights, tokenizer and verified runner; correct the indicated input and check again.'


def storage_capacity(required_bytes):
    """Local shared-host envelope; disk space is observed, never reserved by this check."""
    root = artifact_storage_backend().root
    paths = {'artifacts': root}
    database = settings.DATABASES['default']
    if database['ENGINE'].endswith('sqlite3') and not str(database['NAME']).startswith(('file:', ':memory:')):
        paths['checkpoints'] = Path(database['NAME']).resolve().parent
    result = {}
    for label, path in paths.items():
        while not path.exists():
            path = path.parent
        result[label] = {'available_bytes': shutil.disk_usage(path).free, 'required_bytes': required_bytes}
    return result


def estimate_from_pilot(inputs, *, tenant, pool, project):
    estimate = {
        'known': False, 'source': 'No matching completed worker pilot.', 'assumptions': [],
        'units': {'duration': 'CPU seconds (engine only)', 'tokens': 'next-token pairs', 'currency': None},
        'currency': None, 'uncertainty': 'Unknown; no confidence interval has been measured.',
        'estimated_duration_seconds': None,
        'estimated_cost': {'known': False, 'value': None, 'reason': 'No measured monetary rate or currency is configured.'},
    }
    if not inputs:
        return estimate
    pins = inputs['pins']
    gpu = pins.get('accelerator', {}).get('device', {}).get('backend') not in (None, 'cpu')
    if gpu:
        estimate['units']['duration'] = 'GPU wall seconds (unknown until a matching GPU pilot is qualified)'
        estimate['source'] = 'GPU estimate unavailable; CPU process time is not GPU elapsed time.'
        if 'sequences' not in inputs:
            return estimate
    seqs = inputs['sequences']
    vision = pins.get('config', {}).get('model_role') == 'vision_language'
    pairs = sum(len(seqs[i % len(seqs)]) - (inputs['samples'][i % len(seqs)]['prompt_tokens'] if vision else 1) for i in range(pins['steps']))
    if pins.get('config',{}).get('model_role')=='text_to_speech':
        from modelanvil.runners.training.hf_runtime import training_sample_index
        pairs=sum(inputs['samples'][training_sample_index(i+1,len(inputs['samples']),pins)]['mel_frames'] for i in range(pins['steps']))
        estimate['units']['tokens']='target mel frames'
    estimate['total_tokens'] = pairs
    if gpu:
        return _with_cost(_similar_gpu_estimate(estimate, pins, pairs, tenant=tenant, project=project, pool=pool), tenant, pool)
    estimate['assumptions'] = ['One step passes one encoded sample; samples cycle in manifest order.',
        'Queue time, database writes, checkpoint storage and retries are excluded.',
        'Linear scaling by next-token pairs assumes the pilot worker hardware; placement and timing variation are unmeasured.']
    if pins.get('config',{}).get('model_role')=='text_to_speech':
        estimate['assumptions']=['One step passes one paired recording/transcript, in pinned seeded epoch order.',
            'Queue, input staging, checkpoint writes, independent scoring and retries are excluded.',
            'Linear scaling by target mel frames assumes the same pilot worker; timing variation is unmeasured.']
    if vision:
        estimate['units']['tokens'] = 'assistant response tokens'
        estimate['assumptions'][0] = 'One step passes one encoded image/question/answer pair; only assistant response tokens contribute to loss.'
    from modelanvil.identity.models import get_accessible_queryset
    pilots = get_accessible_queryset(TrainingRun, tenant_id=tenant, project_id=project).filter(pool=pool, status='completed').order_by('-completed_at')[:20]
    for run in pilots:
        prior = (run.hardware_config or {}).get('pins', {})
        if any(prior.get(k) != pins.get(k) for k in ('runtime', 'contract_digest', 'build_digest', 'config', 'optimizer', 'optimization', 'tokenizer_digest', 'dataset_digest', 'base_digest', 'sample_digest', 'validation')):
            continue
        checkpoint = run.checkpoints.filter(step=run.total_steps).first()
        if not checkpoint:
            continue
        try:
            checkpoint_bundle(run, checkpoint)
            metrics = list(run.checkpoints.order_by('step').values_list('metrics', flat=True))
            measured_pairs = sum(m['training_pairs'] for m in metrics)
            cpu = sum(m['cpu_seconds'] for m in metrics)
            if measured_pairs <= 0 or cpu <= 0 or len(metrics) != run.total_steps:
                continue
        except (ValueError, TypeError, KeyError):
            continue
        estimate.update(known=True, source=f'Measured completed worker pilot {run.run_id}',
            pilot={'run_id': str(run.run_id), 'cpu_seconds': cpu, 'training_pairs': measured_pairs},
            estimated_duration_seconds=cpu * pairs / measured_pairs)
        break
    return _with_cost(estimate, tenant, pool)


def _similar_gpu_estimate(estimate, pins, pairs, *, tenant, project, pool):
    from modelanvil.runners.training.economics import similar_run_estimate
    similar = similar_run_estimate(pins, tenant=tenant, project=project, pool=pool)
    if similar:
        estimate.update(known=True, source=f'Wall-clock rate of similar completed run {similar["run_id"]} on this pool',
            units={**estimate['units'], 'duration': 'wall seconds'}, similar_run=similar,
            estimated_duration_seconds=similar['seconds_per_pair'] * pairs,
            uncertainty='Scaled from one similar run; data, sequence lengths and device load can change it.',
            assumptions=['Same runtime, base model, recipe and device as the measured run.',
                         'Time scales with next-token pairs, including validation and checkpoint overhead seen in that run.'])
    return estimate


def _with_cost(estimate, tenant, pool):
    from modelanvil.runners.training.economics import estimated_cost
    seconds = estimate.get('estimated_duration_seconds') if estimate.get('known') else None
    if seconds is not None and 'wall' not in (estimate['units'].get('duration') or ''):
        seconds = None  # CPU process time is not what a rented machine bills.
    cost, currency = estimated_cost(seconds, tenant, getattr(pool, 'pk', None))
    if seconds is None and cost['known'] is False and estimated_cost(0, tenant, getattr(pool, 'pk', None))[0]['known']:
        cost['reason'] = 'Needs a wall-clock time estimate from a similar completed run on this pool.'
    estimate['estimated_cost'] = cost
    if currency:
        estimate['currency'] = currency
        estimate['units']['currency'] = currency
    return estimate


def build_preflight_report(*, recipe_type, tokenizer_version, base_model_version=None, dataset_revision=None,
                           pool=None, runner=None, total_steps=100, budget_policy=None,
                           execution_mode='worker', tenant=None, project=None, initialization_seed=42, hyperparameters=None):
    checks = []
    inputs = None

    def check(key, category, ok, reason, action='', detail=None):
        checks.append({'check': key, 'category': category, 'status': 'pass' if ok else 'fail',
                       'blocking': not ok, 'reason': reason, 'corrective_action': None if ok else action,
                       'detail': detail or {}})

    module = runtime_for_architecture(getattr(base_model_version, 'architecture_ref', None))
    scratch = recipe_type == 'scratch_pretraining' and base_model_version is None
    if scratch:
        # A scratch run has no base to select the runtime from; the any-model runtime trains the materialized stack.
        from modelanvil.runners.training import scale_runtime
        module = scale_runtime if scale_runtime.enabled() else None
    recipes = module.CONTRACT.get('recipes', [module.CONTRACT['recipe']]) if module else ['full_sft']
    supported_recipe = recipe_type in recipes
    check('recipe-execution-mode', 'compatibility', execution_mode == 'worker' and supported_recipe,
          'Worker recipe must match the selected runtime.', 'Choose a supported worker recipe: ' + ', '.join(recipes) + '.')
    required = [('dataset_revision', dataset_revision), ('tokenizer_version', tokenizer_version),
                ('runner_manifest', runner), ('pool', pool)]
    if not scratch:
        required.insert(1, ('base_model_version', base_model_version))
    for key, resource in required:
        check(key, 'compatibility', resource is not None, f'{key}: selected accessible resource.' if resource else f'{key}: missing or inaccessible.',
              f'Select an accessible {key.replace("_", " ")}.')
    if dataset_revision:
        check('dataset-published', 'compatibility', dataset_revision.state == 'published',
              'Dataset must be published with immutable prepared text.', 'Publish a prepared dataset revision.')
    if base_model_version and tokenizer_version:
        check('model-tokenizer', 'compatibility', base_model_version.tokenizer_id == tokenizer_version.pk,
              'Base weights must pin the selected tokenizer.', 'Select the tokenizer pinned by the base model.')
    if runner and module:
        check('runner-contract', 'compatibility', runner.enabled and runner.digest == digest(module.runner_manifest())
              and runner.manifest == module.runner_manifest() and runner.compatibility.get('contract_digest') == module.CONTRACT_DIGEST,
              'Runner must be enabled and match the qualified runtime contract.', 'Register or select the enabled exact runtime manifest.')
    profile_ok = True
    if module is not None and hasattr(module, 'validate_hyperparameters'):
        # Checked before inputs resolve, so an incompatible profile never stages files or touches the device.
        try:
            # The architecture spec is a preflight input, not a runtime hyperparameter.
            selected = module.validate_hyperparameters({key: value for key, value in (hyperparameters or {}).items() if key != 'architecture'})
            check('optimization-profile', 'compatibility', True, 'Optimization profile is supported for this runtime and hardware.', detail=selected)
        except ValueError as exc:
            profile_ok = False
            check('optimization-profile', 'compatibility', False, str(exc),
                'Correct hyperparameters.optimization to a supported combination, or omit it for the default profile.')
    if execution_mode == 'worker' and supported_recipe and profile_ok and all((dataset_revision, tokenizer_version, runner, pool)) and (base_model_version or scratch):
        try:
            inputs = resolve_inputs(dataset=dataset_revision, base=base_model_version, tokenizer=tokenizer_version,
                                    runner=runner, pool=pool, tenant=tenant, project=project, steps=total_steps, require_capacity=False,
                                    recipe_type=recipe_type, initialization_seed=initialization_seed, hyperparameters=hyperparameters)
            check('pinned-inputs', 'compatibility', True, 'Verified dataset bytes, base weights, tokenizer encoding and runner contract.')
        except (ValueError, TypeError, KeyError) as exc:
            category, action = classify_reason(str(exc))
            check('pinned-inputs', category, False, str(exc), action)
    workers = list(Worker.all_objects.filter(tenant_id=tenant, pool=pool, status__in=['available', 'busy'])) if pool else []
    matching = [w for w in workers if (module.capable_worker(w) if scratch else capable_worker(w, base_model_version))] if module else []
    check('worker-memory', 'capacity', bool(matching), 'A worker must declare the selected contract and sufficient memory.',
          'Register a worker with the selected runtime contract and required memory declaration.',
          {'required_memory_bytes': module.LIMITS['memory_bytes'] if module else None, 'matching_workers': len(matching)})
    free = sum(w.slots for w in matching)
    check('worker-slots', 'capacity', bool(pool and pool.status == 'active' and free >= 1),
          f'{free} free matching worker slot(s); one required.', 'Activate the pool and free or add a matching worker slot.', {'available_slots': free, 'required_slots': 1})
    budget = None
    valid_policy = budget_policy and budget_policy.enabled and budget_policy.unit == 'training_steps' and not budget_policy.currency
    if budget_policy:
        period, committed = BudgetReservation.current_commitment(budget_policy)
        budget = {'policy_id': str(budget_policy.policy_id), 'period': budget_policy.period, 'period_start': str(period),
                  'unit': budget_policy.unit, 'currency': budget_policy.currency or None, 'limit': str(budget_policy.limit_amount),
                  'committed': str(committed), 'remaining': str(budget_policy.limit_amount - committed), 'requested': total_steps}
        valid_policy = valid_policy and total_steps > 0 and committed + total_steps <= budget_policy.limit_amount
    check('budget', 'budget', bool(valid_policy), 'Budget must be enabled, use training_steps, and cover the requested sample passes.',
          'Select an enabled training_steps budget, increase its limit or reduce steps.', budget)
    requirements = {}
    if inputs:
        # shortcut: bounded JSON checkpoint sizing plus conservative database overhead; revisit for remote storage or a larger runtime.
        checkpoint_bytes = inputs.get('checkpoint_bytes', len(json.dumps(inputs['bundle']).encode()) + 65536)
        required = checkpoint_bytes * (inputs.get('checkpoint_count', total_steps) + 2) + inputs.get('staging_bytes', 0)
        requirements = {'runtime': inputs['pins']['runtime'], 'recipe': recipe_type, 'config': inputs['pins']['config'],
                        'optimizer': inputs['pins']['optimizer'], 'cpu_slots': 1, 'memory_bytes': module.LIMITS['memory_bytes'],
                        'storage_bytes': required, 'checkpoint_count': inputs.get('checkpoint_count', total_steps),
                        'storage_assumption': 'Planned checkpoints plus staging and candidate headroom; shared local host.'}
        if inputs['pins'].get('accelerator'):
            from modelanvil.device_admission import device_available
            try:
                available = device_available(inputs['pins']['accelerator']['device']['id'])
                check('device-admission', 'capacity', available, 'The named local device must be idle across cooperating API and training processes.',
                    'Wait for the current device user to finish, then preview again.')
            except (ValueError, OSError) as exc:
                check('device-admission', 'capacity', False, str(exc), 'Configure the same private device admission directory for local API and workers.')
            try:
                requirements['device_memory']=module.memory_observation(inputs['pins']['accelerator']['device']['id'])
            except (ValueError,OSError) as exc:
                check('device-current-memory','capacity',False,str(exc),'Release GPU allocations or repair the runtime, then preview again.')
            requirements.update(gpu_count=0 if module.CONTRACT.get('cpu_threads') else 1, accelerator=inputs['pins']['accelerator'], precision=module.CONTRACT['precision'],
                storage_assumption='FP32 weights and Adam moments for the planned checkpoint cadence, plus staging/candidate headroom; shared local host.')
            if recipe_type in {'lora_adapter', 'qlora_adapter'}:
                requirements.update(adapter=inputs['pins']['adapter'], trainable_parameters=inputs['pins']['trainable_parameters'],
                    storage_assumption='Immutable shared base references plus FP32 adapter weights and Adam moments per step; shared local host.')
            if recipe_type == 'qlora_adapter':
                requirements.update(quantization=inputs['pins']['quantization'], storage_assumption='Frozen four-bit base plus FP32 adapters and optimizer state per checkpoint; shared local host.')
            if inputs['pins'].get('optimization'):
                requirements.update(optimization=inputs['pins']['optimization'], precision=inputs['pins']['optimization']['compute_precision'])
        try:
            space = storage_capacity(required)
            check('storage', 'capacity', all(v['available_bytes'] >= required for v in space.values()),
                  'Local artifact and checkpoint storage must cover the projected states.', 'Free local disk space or reduce steps.', space)
        except (OSError, AttributeError, ValueError) as exc:
            check('storage', 'capacity', False, f'Storage capacity unknown: {exc}', 'Configure readable shared local storage and check again.')
    else:
        check('storage', 'capacity', False, 'Storage requirement unknown until inputs resolve.', 'Correct the input checks, then preview again.')
    blocked = [c['check'] for c in checks if c['blocking']]
    samples = [_sample_preview(s) for s in inputs['samples'][:5]] if inputs else []
    fingerprint = digest({'pins': inputs['pins'], 'recipe': recipe_type, 'project': str(project), 'tenant': str(tenant),
                          'revisions': [str(r.updated_at) for r in (dataset_revision, base_model_version, tokenizer_version, runner, pool, budget_policy) if r is not None],
                          'storage': str(artifact_storage_backend().root), 'budget_policy': str(budget_policy.policy_id)}) if inputs and budget_policy else None
    return {'status': 'blocked' if blocked else 'approved', 'recipe_type': recipe_type, 'execution_mode': execution_mode,
            'checks': checks, 'blocking_checks': blocked, 'samples': samples, 'sample_count': len(inputs['samples']) if inputs else None,
            'pins': inputs['pins'] if inputs else None, 'requirements': requirements, 'budget': budget,
            'estimate': estimate_from_pilot(inputs, tenant=tenant, pool=pool, project=project), 'fingerprint': fingerprint,
            'checked_at': timezone.now().isoformat(), 'expires_in_seconds': TOKEN_MAX_AGE,
            'runtime_scope': {'targets': [], 'available': [module.RUNTIME_ID] if inputs else [], 'unavailable': []},
            'capacity_note': 'Capacity is observed during preview. Launch rechecks; GPU claim revalidates placement/runtime/headroom/budget and reserves the physical local device for its fenced attempt. Process admission remains held until allocation cleanup; budget reservation is atomic.'}


def _sample_preview(sample):
    """Encoded preview; conversations also say which tokens the model learns (assistant replies only)."""
    value = {'sample_id': sample['sample_id'], 'text_preview': sample['text'], 'token_ids': sample['token_ids'],
             'token_count': len(sample['token_ids'])}
    labels = sample.get('labels')
    if labels is not None:
        learned = [index > 0 and label != -100 for index, label in enumerate(labels)]
        value.update(learned=learned, learned_token_count=sum(learned))
    return value


def issue_token(report, principal):
    if report['status'] != 'approved':
        return None
    return signing.dumps({'fingerprint': report['fingerprint'], 'principal': str(principal)}, salt=TOKEN_SALT)


def verify_token(token, report, principal):
    try:
        proof = signing.loads(token, salt=TOKEN_SALT, max_age=TOKEN_MAX_AGE)
    except signing.BadSignature:
        raise ValueError('Preflight expired or invalid. Preview again before launch.') from None
    if proof != {'fingerprint': report['fingerprint'], 'principal': str(principal)}:
        raise ValueError('Preflight inputs changed. Preview again before launch.')
