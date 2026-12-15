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
    from modelanvil.runners.models import TrainingRun
    base = kwargs.get('base')
    recipe = kwargs.get('recipe_type', 'full_sft')
    if base is None and recipe == TrainingRun.RecipeType.SCRATCH_PRETRAINING:
        # A scratch run has no base model; the architecture spec materializes one so the
        # any-model runtime can plan, pin and execute it like any other imported decoder.
        from modelanvil.runners.training import scale_runtime, scratch
        if not scale_runtime.enabled():
            raise ValueError('Scratch training needs the any-model runtime; enable MODELANVIL_EXPERIMENTAL_SCALE_TRAINING.')
        architecture = (kwargs.get('hyperparameters') or {}).get('architecture')
        base = scratch.materialize_scratch_model(architecture=architecture, tenant=kwargs.get('tenant'),
                                                 project=kwargs.get('project'), seed=kwargs.get('initialization_seed') or 42)
        # The materialized snapshot carries its own tokenizer; a scratch run has no other source.
        kwargs['base'] = base
        kwargs['tokenizer'] = base.tokenizer
        # The architecture is consumed above; the runtime only takes training settings.
        kwargs['hyperparameters'] = {key: value for key, value in (kwargs.get('hyperparameters') or {}).items()
                                     if key != 'architecture'}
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
