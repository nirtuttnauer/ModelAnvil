"""Runtime registry: dispatch training-run execution by pinned runtime contract.

The character runtime (:mod:`modelanvil.runners.training.runtime`) and the general
transformer runtime (:mod:`modelanvil.runners.training.general_runtime`) both implement
the same small protocol. Every durable code path resolves the run's pinned runtime and
delegates, so a second runtime can be added without rewriting the worker, launch, export
or accounting paths.
"""
from __future__ import annotations

from typing import Any

from modelanvil.runners.training import general_runtime, hf_runtime, mlx_runtime, cpu_hf_runtime, vlm_runtime, cpu_vlm_runtime, audio_runtime
from modelanvil.runners.training import scale_runtime
from modelanvil.runners.training import runtime as character_runtime
from modelanvil.runners.training.distillation import split_hyperparameters

CHARACTER_RUNTIME_ID = character_runtime.RUNTIME_ID

_MODULES = (character_runtime, general_runtime, hf_runtime, mlx_runtime, cpu_hf_runtime, vlm_runtime, cpu_vlm_runtime, audio_runtime, scale_runtime)
_BY_ID = {module.RUNTIME_ID: module for module in _MODULES}


def runtime_modules():
    return list(_MODULES)


def runtime_module(runtime_id):
    return _BY_ID.get(runtime_id)


def runtime_for_architecture(architecture_ref):
    # Imported Hugging Face snapshots train on the experimental any-model runtime when it is turned on.
    if architecture_ref == scale_runtime.ARCHITECTURE and scale_runtime.enabled():
        return scale_runtime
    return _BY_ID.get(architecture_ref)


def runtime_for_run(run):
    pins = (getattr(run, 'hardware_config', None) or {}).get('pins', {})
    return _BY_ID.get(pins.get('runtime'), character_runtime)


def is_worker_run(run):
    return (getattr(run, 'hardware_config', None) or {}).get('execution_mode') == 'worker'


def resolve_inputs(**kwargs):
    base = kwargs.get('base')
    module = runtime_for_architecture(getattr(base, 'architecture_ref', None) or base)
    if module is None:
        raise ValueError('The selected base model architecture is not a supported training runtime.')
    # Native MLX accepts only its validated optimization profile; the other pretrained profiles accept nothing.
    if module is hf_runtime:
        # The GPU profile accepts only run-shape settings that leave the optimizer pinned: early stopping,
        # and one experimental setting, a bigger teacher to distill from.
        distillation, rest = split_hyperparameters(kwargs.pop('hyperparameters', None))
        if set(rest) - {'early_stopping'}:
            raise ValueError('This pinned pretrained profile does not expose custom optimizer or validation settings.')
        if distillation:
            kwargs['distillation'] = distillation
        if rest.get('early_stopping'):
            kwargs['early_stopping'] = rest['early_stopping']
    if module is scale_runtime:
        return module.resolve_inputs(**kwargs)
    if module in (cpu_hf_runtime, vlm_runtime, cpu_vlm_runtime, audio_runtime) and kwargs.pop('hyperparameters', None):
        raise ValueError('This pinned pretrained profile does not expose custom optimizer or validation settings.')
    if module not in (hf_runtime, mlx_runtime, cpu_hf_runtime, vlm_runtime, cpu_vlm_runtime, audio_runtime):
        if kwargs.pop('recipe_type', 'full_sft') != 'full_sft':
            raise ValueError('This reference runtime supports full_sft only.')
        kwargs.pop('initialization_seed', None)
    return module.resolve_inputs(**kwargs)


def capable_worker(worker, base=None):
    module = runtime_for_architecture(getattr(base, 'architecture_ref', None)) if base is not None else character_runtime
    return (module or character_runtime).capable_worker(worker)


def checkpoint_bundle(run, checkpoint):
    return runtime_for_run(run).checkpoint_bundle(run, checkpoint)


def execute_training(run, context):
    return runtime_for_run(run).execute_training(run, context)


def finalize_job(job, status):
    from modelanvil.runners.models import TrainingRun
    run = TrainingRun.all_objects.filter(job=job, tenant_id=job.tenant_id).first()
    module = runtime_for_run(run) if run is not None else character_runtime
    return module.finalize_job(job, status)


def cancel_run(run):
    """Stop a queued or running training run and its worker job. Raises ValueError when the job has already ended."""
    from django.db import transaction
    from modelanvil.budgets.models import BudgetReservation
    from modelanvil.jobs.models import Job
    from modelanvil.runners.models import TrainingRun
    with transaction.atomic():
        if is_worker_run(run):
            job = Job.all_objects.select_for_update().get(pk=run.job_id)
            run = TrainingRun.all_objects.select_for_update().get(pk=run.pk)
            if job.status in (Job.Status.SUCCEEDED, Job.Status.FAILED, Job.Status.CANCELLED, Job.Status.INTERRUPTED):
                raise ValueError('Job is already terminal.')
            job.desired_action = Job.DesiredAction.CANCEL
            if job.status == Job.Status.QUEUED:
                job.status = Job.Status.CANCELLED
                finalize_job(job, job.status)
            job.save(update_fields=['desired_action', 'status', 'updated_at'])
            run.refresh_from_db()
            return run
        run.status = TrainingRun.Status.CANCELLED
        run.save(update_fields=['status', 'updated_at'])
        # Cleanup old fixture jobs created before worker mode was separated.
        if run.job:
            run.job.desired_action = Job.DesiredAction.CANCEL
            run.job.save(update_fields=['desired_action', 'updated_at'])
        if run.resource_reservation_id:
            reservation = BudgetReservation.all_objects.filter(tenant_id=run.tenant_id,
                reservation_id=run.resource_reservation_id, state=BudgetReservation.State.RESERVED).first()
            if reservation:
                reservation.release()
    return run


def runtime_contract(runtime_id=None):
    module = _BY_ID.get(runtime_id, character_runtime)
    return {'contract': module.CONTRACT, 'contract_digest': module.CONTRACT_DIGEST}


def _bundle_is_general(bundle: dict[str, Any]) -> bool:
    return (bundle or {}).get('config.json', {}).get('runtime') == general_runtime.RUNTIME_ID


def verify_bundle(bundle):
    if (bundle or {}).get('config.json', {}).get('runtime') == scale_runtime.RUNTIME_ID:
        return scale_runtime.verify_external_loadable(bundle)
    if (bundle or {}).get('config.json', {}).get('runtime') == audio_runtime.RUNTIME_ID:
        return audio_runtime.verify_external_loadable(bundle)
    if (bundle or {}).get('config.json', {}).get('runtime') in (vlm_runtime.RUNTIME_ID, cpu_vlm_runtime.RUNTIME_ID):
        return vlm_runtime.verify_external_loadable(bundle)
    if (bundle or {}).get('config.json', {}).get('runtime') == mlx_runtime.RUNTIME_ID:
        return mlx_runtime.verify_external_loadable(bundle)
    if (bundle or {}).get('config.json', {}).get('runtime') in (hf_runtime.RUNTIME_ID, cpu_hf_runtime.RUNTIME_ID):
        return hf_runtime.verify_external_loadable(bundle)
    if _bundle_is_general(bundle):
        return general_runtime.verify_external_loadable(bundle)
    from modelanvil.runners.training.engine import TrainingEngine
    return TrainingEngine.verify_external_loadable(bundle)


def generate_completion(bundle, prompt, max_new_tokens=8):
    if (bundle or {}).get('config.json', {}).get('runtime') == scale_runtime.RUNTIME_ID:
        return scale_runtime.generate_candidate_completion(bundle, prompt=prompt, max_new_tokens=max_new_tokens)
    if (bundle or {}).get('config.json', {}).get('runtime') == audio_runtime.RUNTIME_ID:
        raise ValueError('Speech candidates require the typed audio generation API.')
    if (bundle or {}).get('config.json', {}).get('runtime') in (vlm_runtime.RUNTIME_ID, cpu_vlm_runtime.RUNTIME_ID):
        raise ValueError('Vision candidates require an image artifact and the image chat API.')
    if (bundle or {}).get('config.json', {}).get('runtime') == mlx_runtime.RUNTIME_ID:
        return mlx_runtime.generate_candidate_completion(bundle, prompt=prompt, max_new_tokens=max_new_tokens)
    if (bundle or {}).get('config.json', {}).get('runtime') in (hf_runtime.RUNTIME_ID, cpu_hf_runtime.RUNTIME_ID):
        return hf_runtime.generate_candidate_completion(bundle, prompt=prompt, max_new_tokens=max_new_tokens)
    if _bundle_is_general(bundle):
        return general_runtime.generate_candidate_completion(bundle, prompt=prompt, max_new_tokens=max_new_tokens)
    from modelanvil.runners.training.engine import TrainingEngine
    return TrainingEngine.generate_candidate_completion(bundle, prompt=prompt, max_new_tokens=max_new_tokens)
