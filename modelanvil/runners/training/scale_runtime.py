"""Experimental: fine-tune any imported Hugging Face causal LM, from ~0.5B to 8B+ parameters.

Bases are models imported from the Hub or a local folder (architecture
``modelanvil.safetensors.v1``): Qwen, Llama, Gemma, Phi, SmolLM, Mistral and other
decoder-only architectures that load without remote code. The run's settings live in
``hyperparameters.training`` (see :func:`validate_settings`) and are pinned at launch.

What it adds over the pinned SmolLM2 profiles: bf16/fp16 mixed precision, LoRA and QLoRA
(4-bit NF4 on NVIDIA/AMD), real micro batches with exact gradient accumulation, long
sequences with packing, gradient checkpointing, chunked loss for big vocabularies,
learning-rate schedules, multi-GPU (DDP or FSDP), a memory plan that refuses a launch
that would run out of memory, and checkpoints that resume exactly.

Training runs in a child process (``scale/trainer.py``) that never imports Django; this
module stages verified files, reads the child's JSON events, heartbeats the durable job,
stores checkpoints under the job fence, and publishes the finished model as a normal
safetensors model version, so people can chat with it, evaluate it or train it again.

Off unless ``MODELANVIL_EXPERIMENTAL_SCALE_TRAINING=1``.
"""
from __future__ import annotations

import contextlib
import hashlib
import importlib.metadata
import io
import json
import math
import os
from pathlib import Path
import queue
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid

from django.conf import settings as django_settings
from django.db import transaction
from django.utils import timezone

from modelanvil.artifacts.models import Artifact
from modelanvil.artifacts.storage import artifact_storage_backend, upload_staged_artifact
from modelanvil.identity.models import check_resource_access
from modelanvil.runners.training import early_stopping as stopping
from modelanvil.runners.training.runtime import digest, _locked_live_run
from modelanvil.runners.training.scale import planner

RUNTIME_ID = 'modelanvil.hf-causal-lm.v1'
ARCHITECTURE = 'modelanvil.safetensors.v1'
PACKAGES = {'torch': '2.13.0', 'transformers': '5.14.0', 'safetensors': '0.8.0', 'peft': '0.21.2'}
QUANTIZATION_PACKAGE = 'bitsandbytes'
TRAINER = Path(__file__).with_name('scale') / 'trainer.py'
LIMITS = {'rows': 200_000, 'steps': 200_000, 'sequence_tokens': planner.MAX_SEQUENCE, 'memory_bytes': 8 * 1024**3,
          'gpu_memory_bytes': 0, 'devices': 64, 'checkpoints': 50}
RECIPES = {'full_sft': 'full', 'lora_adapter': 'lora', 'qlora_adapter': 'qlora', 'scratch_pretraining': 'full'}
OPTIMIZER = {'algorithm': 'adamw', 'beta1': 0.9, 'beta2': 0.999, 'epsilon': 1e-8}
DEFAULTS = {'learning_rate': None, 'weight_decay': None, 'warmup_steps': None, 'scheduler': 'cosine', 'precision': None,
            'micro_batch_size': 1, 'gradient_accumulation_steps': 8, 'sequence_length': 2048, 'packing': False,
            'gradient_checkpointing': True, 'chunked_loss': True, 'optimizer': 'adamw', 'max_grad_norm': 1.0,
            'devices': 1, 'strategy': 'single', 'checkpoint_every': None, 'attention': 'auto',
            'lora': {'r': 16, 'alpha': 32, 'dropout': 0.0, 'target_modules': 'all-linear', 'rslora': False, 'dora': False}}
CONTRACT = {'runtime': RUNTIME_ID, 'architecture': ARCHITECTURE, 'packages': PACKAGES, 'recipes': list(RECIPES),
            'recipe': 'lora_adapter', 'precision': 'bf16_fp16_fp32_autocast', 'optimizer': OPTIMIZER, 'limits': LIMITS,
            'trainer': 'subprocess_json_events_v1', 'checkpoints': 'safetensors_weights_optimizer_rng_v1',
            'data_order': 'seeded_epoch_shuffle_pack_or_bucket_v1', 'loss': 'token_weighted_next_token_v1',
            'distributed': ['single', 'ddp', 'fsdp'], 'output': 'merged_safetensors_model_version_v1',
            'placement': 'one_trusted_local_worker_one_or_more_devices', 'remote_code': False}
CONTRACT_DIGEST = digest(CONTRACT)
EXPORT_FILES = ('tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json', 'generation_config.json',
                'tokenizer.model', 'vocab.json', 'merges.txt', 'chat_template.jinja')
HEARTBEAT_SECONDS = 10


def enabled():
    return bool(getattr(django_settings, 'MODELANVIL_EXPERIMENTAL_SCALE_TRAINING', False))


def require_enabled():
    if not enabled():
        raise ValueError('Training imported models of any size is experimental. Set MODELANVIL_EXPERIMENTAL_SCALE_TRAINING=1 to turn it on.')


def is_worker_run(run):
    return run.hardware_config.get('execution_mode') == 'worker'


def is_home_worker(worker):
    """A paired computer at home (experimental) whose trainer runs over the local network."""
    caps = worker.capabilities if isinstance(worker.capabilities, dict) else {}
    return bool(caps.get('home_computer'))


def home_observation(worker, count):
    from modelanvil.compute import home_service
    status = home_service.live_observation(worker)
    observed = status['observed']
    if count > observed.get('count', 1):
        raise ValueError(f'The other computer has {observed.get("count", 1)} training device(s); lower devices.')
    devices = list(observed.get('devices') or [observed['device']['id']])[:count]
    # Same placement identity as a local worker: the helper's host, first device, count and memory per device.
    return {**observed, 'devices': devices, 'count': count, 'home_computer': worker.capabilities['home_computer']}


def require_packages(*, quantized=False):
    wanted = {**PACKAGES}
    for name, version in wanted.items():
        try:
            installed = importlib.metadata.version(name).split('+')[0]
        except importlib.metadata.PackageNotFoundError:
            installed = None
        if installed != version:
            raise ValueError(f'Install {name}=={version} in the training worker environment (requirements.gpu.txt).')
    if quantized:
        try:
            importlib.metadata.version(QUANTIZATION_PACKAGE)
        except importlib.metadata.PackageNotFoundError:
            raise ValueError('QLoRA and 8-bit AdamW need bitsandbytes on an NVIDIA or AMD GPU: pip install bitsandbytes.') from None


def runner_manifest():
    return {'schema_version': '1.0', 'adapter_id': RUNTIME_ID, 'version': '1', 'platform_api': 'v1',
            'image': f'local-python-contract@sha256:{CONTRACT_DIGEST}', 'license': 'Model licenses travel with each imported model',
            'capabilities': [{'kind': 'train', 'input_schema_refs': ['urn:modelanvil:schema:sample-envelope:1.0'],
                              'output_schema_refs': ['huggingface:safetensors'], 'formats': ['text'],
                              'architectures': [RUNTIME_ID], 'recovery': 'verified_checkpoint'}],
            'resources': {'cpu_cores': 1, 'memory_bytes': LIMITS['memory_bytes'], 'gpu_count': 1, 'disk_bytes': 64 * 1024**3,
                          'distributed': True},
            'permissions': {'network_hosts': [], 'artifact_access': ['read_job_inputs', 'write_attempt_staging'], 'secret_kinds': []},
            'dependencies': [],
            'limitations': ['Experimental. Any imported decoder-only Hugging Face model without remote code.',
                            'Full fine-tuning, LoRA, or QLoRA (QLoRA and 8-bit AdamW need bitsandbytes on NVIDIA/AMD).',
                            'One worker per pool, with one or more GPUs on the same machine (DDP or FSDP).']}


def build_digest():
    root = Path(__file__).parent
    return hashlib.sha256(b''.join(p.read_bytes() for p in (Path(__file__), TRAINER, root / 'scale' / 'planner.py'))).hexdigest()


def capable_worker(worker):
    caps = worker.capabilities if isinstance(worker.capabilities, dict) else {}
    return (enabled() and caps.get('training_runtime') == CONTRACT_DIGEST
            and type(caps.get('memory_bytes')) is int and caps['memory_bytes'] >= LIMITS['memory_bytes']
            and caps.get('gpu_backend') in planner.BACKENDS and isinstance(caps.get('gpu_device'), str)
            and type(caps.get('gpu_count', 1)) is int and 1 <= caps.get('gpu_count', 1) <= LIMITS['devices']
            and caps.get('gpu_packages') == PACKAGES and worker.slots in (0, 1))


def observed_device(selector, count=1):
    """Placement identity: the first device, how many of them, and how much memory each has."""
    from modelanvil.device_admission import host_key
    from modelanvil.runners.training.hardware import total_memory_bytes
    if selector == 'cpu':
        if count != 1:
            raise ValueError('CPU training uses one process.')
        memory = total_memory_bytes()
        device = {'id': 'cpu', 'backend': 'cpu', 'torch_device': 'cpu', 'name': 'CPU', 'total_memory_bytes': memory}
        return {'host_key': host_key(), 'device': device, 'devices': ['cpu'], 'count': 1, 'capacity_bytes': memory,
                'capacity_source': 'host memory'}
    from modelanvil.accelerators import inventory, select_device
    report = inventory()
    device = select_device(report, selector)
    backend = device['backend']
    if backend == 'mps' and os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK') == '1':
        raise ValueError('Unset PYTORCH_ENABLE_MPS_FALLBACK; GPU training refuses CPU kernel fallback.')
    devices = [device['id']]
    if count > 1:
        if backend == 'mps':
            raise ValueError('Apple computers have one GPU; train with one device.')
        start = int(selector.split(':')[1])
        devices = [select_device(report, f'{backend}:{start + offset}')['id'] for offset in range(count)]
    capacity = device.get('runtime_recommended_memory_bytes') if backend == 'mps' else device.get('total_memory_bytes')
    if type(capacity) is not int or capacity <= 0:
        raise ValueError('GPU memory capacity is unknown; this runtime cannot plan memory for it.')
    return {'host_key': host_key(), 'device': device, 'devices': devices, 'count': count, 'capacity_bytes': capacity,
            'framework': report.get('framework'),
            'capacity_source': 'MPS recommended shared-memory budget' if backend == 'mps' else 'framework device capacity'}


def memory_observation(selector):
    from modelanvil.runners.training import hf_runtime
    if selector == 'cpu':
        from modelanvil.runners.training.hardware import total_memory_bytes
        memory = total_memory_bytes()
        return {'total_bytes': memory, 'headroom_bytes': memory, 'observed_at': timezone.now().isoformat(),
                'scope': 'Host memory; other processes share it.'}
    original = hf_runtime.LIMITS['gpu_memory_bytes']
    try:
        hf_runtime.LIMITS['gpu_memory_bytes'] = 0  # observe without the pinned 4 GiB minimum
        return hf_runtime.memory_observation(selector)
    finally:
        hf_runtime.LIMITS['gpu_memory_bytes'] = original


def validate_options(*, precision=None, adapter=None, quantization=None, recipe_type='lora_adapter'):
    require_enabled()
    if recipe_type not in RECIPES:
        raise ValueError('Choose full fine-tuning, LoRA or QLoRA.')
    if precision not in (None, 'bf16', 'fp16', 'fp32'):
        raise ValueError('Precision must be bf16, fp16 or fp32 (set it in hyperparameters.training.precision).')
    if quantization not in (None, 'none', 'nf4', 'int4') or (quantization in ('nf4', 'int4') and recipe_type != 'qlora_adapter'):
        raise ValueError('4-bit base weights go with QLoRA only.')
    if adapter not in (None, 'lora', 'qlora', 'none'):
        raise ValueError('Adapter must be lora or qlora.')


def _number(value, low, high, name, kind=float):
    if kind is int:
        if type(value) is not int or not low <= value <= high:
            raise ValueError(f'{name} must be a whole number from {low} to {high}.')
        return value
    if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f'{name} must be a number from {low} to {high}.')
    return float(value)


def validate_settings(raw, *, recipe_type='lora_adapter', steps=None, config=None, backend=None):
    """Fill defaults and check every training setting. Returns the pinned settings."""
    raw = raw or {}
    if not isinstance(raw, dict):
        raise ValueError('hyperparameters.training must be an object.')
    unknown = set(raw) - set(DEFAULTS)
    if unknown:
        raise ValueError('Unknown training settings: ' + ', '.join(sorted(unknown)))
    method = RECIPES.get(recipe_type)
    if method is None:
        raise ValueError('Choose full fine-tuning, LoRA or QLoRA.')
    value = {**DEFAULTS, **{k: v for k, v in raw.items() if k != 'lora'}}
    lora = {**DEFAULTS['lora'], **(raw.get('lora') or {})}
    if set(lora) - set(DEFAULTS['lora']):
        raise ValueError('LoRA settings are r, alpha, dropout, target_modules, rslora and dora.')
    if value['precision'] is None:
        value['precision'] = 'fp32' if backend == 'cpu' else 'bf16'
    if value['learning_rate'] is None:
        if recipe_type == 'scratch_pretraining':
            # Fine-tuning rates barely move a randomly initialized model. A scratch
            # run starts from noise, so default from the model's size instead.
            parameters = (planner.parameter_counts(planner.shape_from_config(config))['total']
                          if config is not None else 0)
            value['learning_rate'] = 3e-3 if 0 < parameters <= 50_000_000 else 3e-4 if parameters <= 1_500_000_000 else 1e-4
        else:
            value['learning_rate'] = 2e-5 if method == 'full' else 2e-4
    if value['weight_decay'] is None:
        value['weight_decay'] = 0.01 if method == 'full' else 0.0
    if value['warmup_steps'] is None:
        value['warmup_steps'] = max(1, math.ceil((steps or 100) * 0.03))
    if value['checkpoint_every'] is None:
        value['checkpoint_every'] = max(1, math.ceil((steps or 100) / 5))
    _number(value['learning_rate'], 1e-7, 1e-2, 'Learning rate')
    _number(value['weight_decay'], 0, 1, 'Weight decay')
    _number(value['warmup_steps'], 0, LIMITS['steps'], 'Warmup steps', int)
    _number(value['micro_batch_size'], 1, 1024, 'Micro batch size', int)
    _number(value['gradient_accumulation_steps'], 1, 1024, 'Gradient accumulation steps', int)
    _number(value['sequence_length'], 16, LIMITS['sequence_tokens'], 'Sequence length', int)
    _number(value['max_grad_norm'], 0.01, 100, 'Gradient clipping norm')
    _number(value['devices'], 1, LIMITS['devices'], 'Devices', int)
    _number(value['checkpoint_every'], 1, LIMITS['steps'], 'Checkpoint interval', int)
    if steps and math.ceil(steps / value['checkpoint_every']) > LIMITS['checkpoints']:
        raise ValueError(f'Save at most {LIMITS["checkpoints"]} checkpoints; raise checkpoint_every.')
    if value['scheduler'] not in ('cosine', 'linear', 'constant'):
        raise ValueError('Scheduler must be cosine, linear or constant.')
    if value['precision'] not in planner.PRECISIONS:
        raise ValueError('Precision must be bf16, fp16 or fp32.')
    if value['optimizer'] not in planner.OPTIMIZERS:
        raise ValueError('Optimizer must be adamw or adamw_8bit.')
    if value['attention'] not in ('auto', 'sdpa', 'eager', 'flash_attention_2'):
        raise ValueError('Attention must be auto, sdpa, eager or flash_attention_2.')
    for key in ('packing', 'gradient_checkpointing', 'chunked_loss'):
        if type(value[key]) is not bool:
            raise ValueError(f'{key} must be true or false.')
    if value['strategy'] not in planner.STRATEGIES or (value['strategy'] == 'single') != (value['devices'] == 1):
        raise ValueError('Use strategy single with one device, or ddp/fsdp with two or more.')
    if value['strategy'] == 'fsdp' and method == 'qlora':
        raise ValueError('QLoRA trains on one GPU or with ddp; fsdp shards 16-bit weights only.')
    if method != 'full':
        _number(lora['r'], 1, 1024, 'LoRA rank', int)
        _number(lora['alpha'], 1, 4096, 'LoRA alpha')
        _number(lora['dropout'], 0, 0.5, 'LoRA dropout')
        targets = lora['target_modules']
        if not (targets == 'all-linear' or (isinstance(targets, list) and 1 <= len(targets) <= 32
                and all(isinstance(t, str) and t.replace('_', '').isalnum() and len(t) <= 64 for t in targets))):
            raise ValueError('LoRA target_modules must be "all-linear" or a list of module names.')
        if type(lora['rslora']) is not bool or type(lora['dora']) is not bool:
            raise ValueError('rslora and dora must be true or false.')
        if lora['dora'] and method == 'qlora':
            raise ValueError('DoRA with a 4-bit base is not supported here; use LoRA or QLoRA without DoRA.')
        value['lora'] = lora
    else:
        value['lora'] = None
    if backend is not None:
        if method == 'qlora' and backend not in ('cuda', 'rocm'):
            raise ValueError('QLoRA needs an NVIDIA or AMD GPU here. On a Mac, use the MLX runtime or LoRA in bf16.')
        if value['optimizer'] == 'adamw_8bit' and backend not in ('cuda', 'rocm'):
            raise ValueError('8-bit AdamW needs an NVIDIA or AMD GPU.')
        if value['precision'] == 'fp16' and backend in ('mps', 'cpu'):
            raise ValueError('Use bf16 (or fp32) on this device; fp16 without a loss scaler underflows.')
        if backend == 'cpu' and value['precision'] != 'fp32':
            raise ValueError('CPU training runs in fp32.')
    if config is not None:
        positions = planner.shape_from_config(config).max_positions
        if value['sequence_length'] > positions:
            raise ValueError(f'This model reads at most {positions} tokens; lower the sequence length.')
    value['method'] = method
    return value


def validate_hyperparameters(hyperparameters):
    """Preflight hook: shape check before anything is staged."""
    hyperparameters = hyperparameters or {}
    if not isinstance(hyperparameters, dict) or set(hyperparameters) - {'training', 'early_stopping'}:
        raise ValueError('This runtime accepts hyperparameters.training and hyperparameters.early_stopping.')
    if hyperparameters.get('training') is not None and not isinstance(hyperparameters['training'], dict):
        raise ValueError('hyperparameters.training must be an object.')
    return {'training': hyperparameters.get('training') or {}, 'early_stopping': hyperparameters.get('early_stopping')}


def plan_settings(settings):
    return planner.Settings(method=settings['method'], precision=settings['precision'], micro_batch=settings['micro_batch_size'],
                            sequence=settings['sequence_length'], gradient_checkpointing=settings['gradient_checkpointing'],
                            optimizer=settings['optimizer'], rank=(settings['lora'] or {}).get('r', 16),
                            targets=planner.ALL_LINEAR if (settings['lora'] or {}).get('target_modules', 'all-linear') == 'all-linear'
                            else tuple(settings['lora']['target_modules']),
                            chunked_loss=settings['chunked_loss'], strategy=settings['strategy'], devices=settings['devices'],
                            lora_dropout=(settings['lora'] or {}).get('dropout', 0.0))


def model_config(base):
    config = (base.metadata or {}).get('configuration')
    if not isinstance(config, dict) or not config:
        raise ValueError('This model has no recorded configuration; import it again.')
    if config.get('auto_map'):
        raise ValueError('Models that need remote code are not supported.')
    architectures = config.get('architectures') or []
    if architectures and not any(str(a).endswith('ForCausalLM') or str(a).endswith('LMHeadModel') or str(a).endswith('ForConditionalGeneration') for a in architectures):
        raise ValueError('Choose a text-generation (causal language) model to fine-tune.')
    planner.shape_from_config(config)
    return config


def snapshot_files(base, tenant, project):
    from modelanvil.runners.inference import snapshot
    plan = snapshot(base, tenant, project)
    if plan.get('format') != 'safetensors' or not isinstance(plan.get('files'), dict):
        raise ValueError('Fine-tune a model imported as safetensors (GGUF models are for chat only).')
    files = plan['files']
    if not any(name.endswith('.safetensors') for name in files) or 'config.json' not in files:
        raise ValueError('The model snapshot needs config.json and safetensors weights.')
    return plan


@contextlib.contextmanager
def staged(files, tenant, project, directory=None, *, only=None):
    """Copy verified bytes into a private directory (hash and size rechecked while copying)."""
    from modelanvil.runners.inference import copy_verified
    from modelanvil.runners.model_catalog import filename_allowed
    names = [name for name in files if only is None or name in only]
    if any(not (filename_allowed(name) or name.startswith('ckpt/')) for name in files):
        raise ValueError('Model files contain unsupported names.')
    with contextlib.ExitStack() as stack:
        root = Path(directory) if directory else Path(stack.enter_context(tempfile.TemporaryDirectory(prefix='modelanvil-scale-')))
        root.mkdir(parents=True, exist_ok=True)
        for name in names:
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open('wb') as stream:
                copy_verified(files[name], tenant, project, stream)
        yield root


def resolve_inputs(*, dataset, base, tokenizer, runner, pool, tenant, project, steps, require_capacity=True,
                   recipe_type='lora_adapter', initialization_seed=42, hyperparameters=None, **_):
    from modelanvil.jobs.models import Worker
    from modelanvil.runners.training import hf_runtime
    from modelanvil.device_admission import device_available
    require_enabled()
    hyperparameters = validate_hyperparameters(hyperparameters)
    early = stopping.validate_spec(hyperparameters['early_stopping'])
    if recipe_type not in RECIPES or type(initialization_seed) is not int or not 0 <= initialization_seed <= 2147483647:
        raise ValueError('Select full fine-tuning, LoRA or QLoRA with a seed from 0 to 2147483647.')
    if type(steps) is not int or not 1 <= steps <= LIMITS['steps']:
        raise ValueError(f'Use 1-{LIMITS["steps"]} optimizer steps.')
    if not all([dataset, base, tokenizer, runner, pool]) or any(not check_resource_access(r, project, tenant) for r in [dataset, base, tokenizer, runner, pool]):
        raise ValueError('Select accessible published data, base weights, tokenizer, runner and pool.')
    if base.architecture_ref != ARCHITECTURE or base.tokenizer_id != tokenizer.pk:
        raise ValueError('Choose an imported Hugging Face model (safetensors) with its own tokenizer.')
    config = model_config(base)
    if (not runner.enabled or runner.manifest != runner_manifest() or runner.digest != digest(runner_manifest())
            or runner.compatibility.get('contract_digest') != CONTRACT_DIGEST or (pool.status != 'active' and (require_capacity or pool.status != 'draining'))):
        raise ValueError('Enable the exact training runtime manifest and activate its worker pool.')
    workers = list(Worker.all_objects.filter(tenant_id=tenant, pool=pool, status__in=['available', 'busy']))
    matching = [w for w in workers if capable_worker(w)]
    if len(workers) != 1 or len(matching) != 1:
        raise ValueError('Use a dedicated pool with exactly one single-slot worker for this runtime.')
    worker = matching[0]
    remote = is_home_worker(worker)
    backend = worker.capabilities['gpu_backend']
    settings = validate_settings(hyperparameters['training'], recipe_type=recipe_type, steps=steps, config=config, backend=backend)
    if settings['devices'] > worker.capabilities.get('gpu_count', 1):
        raise ValueError(f'This worker has {worker.capabilities.get("gpu_count", 1)} device(s); lower devices.')
    if remote:
        # The trainer runs on the paired computer, which reports its own packages and device.
        observed = home_observation(worker, settings['devices'])
    else:
        require_packages(quantized=settings['method'] == 'qlora' or settings['optimizer'] == 'adamw_8bit')
        observed = observed_device(worker.capabilities['gpu_device'], settings['devices'])
    if observed['device']['backend'] != backend:
        raise ValueError('Training worker backend changed; re-register the worker before launch.')
    memory = planner.check(config, plan_settings(settings), backend=backend, memory_bytes=observed['capacity_bytes'])
    if memory['fit']['status'] == 'too_large':
        hint = (' To fit: ' + ', then '.join(a['change'] for a in memory['advice']) + '.') if memory['advice'] else ' Choose a smaller model or more devices.'
        raise ValueError(f'Estimated {memory["total_bytes"] / 1024**3:.1f} GiB per device exceeds the '
                         f'{memory["fit"]["usable_bytes"] / 1024**3:.1f} GiB this device can use, so training would run out of memory.' + hint)
    if require_capacity and worker.slots < 1:
        raise ValueError('Free the training worker slot before launching.')
    if require_capacity and not remote and any(not device_available(d) for d in observed['devices']):
        raise ValueError('The selected local device is busy; retry preflight when it finishes.')
    plan = snapshot_files(base, tenant, project)
    files = plan['files']
    token_files = {n: ref for n, ref in files.items() if not n.endswith('.safetensors')}
    with staged(token_files, tenant, project) as directory:
        spec = hf_runtime._tokenizer(directory)
        samples, splits = hf_runtime._training_samples(dataset, spec, tenant, project, sequence_tokens=settings['sequence_length'],
                                                       max_rows=LIMITS['rows'])
        validation = hf_runtime._training_samples(dataset, spec, tenant, project, split='validation',
                                                  sequence_tokens=settings['sequence_length'], max_rows=LIMITS['rows'])[0]
        pad = spec.pad_token_id if spec.pad_token_id is not None else spec.eos_token_id
    weight_bytes = sum(ref['byte_size'] for n, ref in files.items() if n.endswith('.safetensors'))
    trainable = memory['trainable_parameters']
    checkpoint_bytes = (trainable * 12 if settings['method'] != 'full' else trainable * 12) + 8 * 1024**2
    pins = {'runtime': RUNTIME_ID, 'contract_digest': CONTRACT_DIGEST, 'build_digest': build_digest(),
            'dataset_id': str(dataset.revision_id), 'dataset_digest': dataset.manifest_digest,
            'base_id': str(base.model_version_id), 'base_digest': digest(files), 'source': plan.get('source') or base.metadata.get('source'),
            'tokenizer_id': str(tokenizer.tokenizer_id), 'tokenizer_digest': digest(token_files),
            'runner_id': str(runner.manifest_id), 'runner_digest': runner.digest, 'pool_id': pool.pk, 'worker_id': worker.pk,
            'steps': steps, 'config': {**config, 'runtime': RUNTIME_ID}, 'settings': settings, 'recipe': recipe_type,
            'optimizer': {**OPTIMIZER, 'learning_rate': settings['learning_rate'], 'weight_decay': settings['weight_decay']},
            'initialization_seed': initialization_seed, 'sample_digest': digest(samples), 'validation_digest': digest(validation),
            'splits': splits, 'accelerator': observed, 'checkpoint_interval': settings['checkpoint_every'], 'pad_token_id': pad,
            'chat_sft': any('labels' in s for s in samples), 'trainable_parameters': trainable,
            'memory_plan': {k: memory[k] for k in ('total_bytes', 'parts', 'trainable_parameters', 'total_parameters')},
            'precision': settings['precision']}
    if settings['method'] != 'full':
        pins['adapter'] = settings['lora']
    if settings['method'] == 'qlora':
        pins['quantization'] = {'bits': 4, 'type': 'nf4', 'double_quant': True, 'package': QUANTIZATION_PACKAGE}
    if early:
        if not validation:
            raise ValueError('Early stopping needs held-out validation examples; add a validation split.')
        pins.update(early_stopping=early, checkpoint_interval=stopping.checkpoint_interval(steps, early['evaluations']))
    count = math.ceil(steps / pins['checkpoint_interval'])
    return {'pins': pins, 'bundle': plan, 'tokenizer': {'kind': 'huggingface', 'source': pins['source']},
            'samples': samples, 'sequences': [s['token_ids'] for s in samples], 'validation_samples': validation,
            'checkpoint_bytes': checkpoint_bytes if settings['method'] != 'full' else weight_bytes * 2 + trainable * 8,
            'checkpoint_count': count, 'staging_bytes': 2 * weight_bytes, 'memory': memory}


# ----------------------------------------------------------------------------- checkpoints and bundles

def checkpoint_bundle(run, checkpoint):
    state = checkpoint.weights_manifest
    if (not checkpoint.is_valid or digest(state) != checkpoint.state_digest or state.get('pins') != run.hardware_config['pins']
            or state.get('step') != checkpoint.step or state.get('run_id') != str(run.run_id) or state.get('metrics') != checkpoint.metrics):
        raise ValueError('Checkpoint checksum, step or pinned inputs changed.')
    pins = state['pins']
    weights = sorted(ref['sha256'] for name, ref in state['files'].items() if name.endswith('.safetensors') and 'trainer_state' not in name)
    return {'config.json': pins['config'], 'files': state['files'], 'source': pins.get('source'),
            'base_files': run.hardware_config.get('base_files'),
            'weights_manifest.json': {'weights_sha256': hashlib.sha256(''.join(weights).encode()).hexdigest()},
            'tokenizer_config.json': state['tokenizer'],
            'provenance.json': {'tenant_id': str(run.tenant_id), 'project_id': str(run.project_id) if run.project_id else None,
                                'run_id': str(run.run_id), 'pins': pins, 'step': checkpoint.step}}


def _store_file(path, run, context, label):
    sha = hashlib.sha256()
    with path.open('rb') as stream:
        while block := stream.read(1024 * 1024):
            sha.update(block)
    artifact = Artifact.all_objects.create(tenant_id=run.tenant_id, project_id=run.project_id, storage_location_id='local',
        object_key=f'scale-training/{run.run_id}/{context.attempt.attempt_id}/{label}/{path.name}',
        sha256=sha.hexdigest(), byte_size=path.stat().st_size, media_type='application/octet-stream')
    with path.open('rb') as stream:
        upload_staged_artifact(artifact, stream, backend=artifact_storage_backend())
    return {'artifact_id': str(artifact.artifact_id), 'sha256': artifact.sha256, 'byte_size': artifact.byte_size}


def _checkpoint_files(directory, run, context, step):
    files = {}
    for path in sorted(Path(directory).iterdir()):
        if path.is_file() and path.suffix in ('.safetensors', '.json'):
            files[f'ckpt/{path.name}'] = _store_file(path, run, context, f'step-{step}')
    return files


# ----------------------------------------------------------------------------- execution

class Child:
    """The trainer process and a reader thread that turns its stdout into events."""

    def __init__(self, command, env, log_path):
        self.log = open(log_path, 'w+b')
        self.process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=self.log, env=env, start_new_session=True)
        self.events = queue.Queue()
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()

    def _read(self):
        from modelanvil.runners.training.scale.trainer import EVENT_PREFIX
        for raw in self.process.stdout:
            line = raw.decode('utf-8', 'replace').rstrip('\n')
            if line.startswith(EVENT_PREFIX):
                try:
                    self.events.put(json.loads(line[len(EVENT_PREFIX):]))
                except ValueError:
                    pass
        self.events.put(None)

    def stop(self):
        if self.process.poll() is None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(self.process.pid, signal.SIGTERM)
            try:
                self.process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(self.process.pid, signal.SIGKILL)
                self.process.wait()

    def tail(self, limit=1500):
        self.log.flush()
        self.log.seek(0)
        return self.log.read().decode('utf-8', 'replace')[-limit:]

    def close(self):
        self.stop()
        self.log.close()


def child_command(spec_path, devices):
    if devices > 1:
        return [sys.executable, '-m', 'torch.distributed.run', '--standalone', f'--nproc_per_node={devices}', str(TRAINER), str(spec_path)]
    return [sys.executable, str(TRAINER), str(spec_path)]


def child_env(pins):
    env = {k: v for k, v in os.environ.items() if not k.startswith(('DJANGO_', 'MODELANVIL_')) and k not in ('DATABASE_URL',)}
    env.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_DATASETS_OFFLINE='1', TOKENIZERS_PARALLELISM='false',
               PYTHONUNBUFFERED='1', PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    backend = pins['accelerator']['device']['backend']
    if backend in ('cuda', 'rocm') and pins['settings']['devices'] > 1:
        start = int(pins['accelerator']['device']['id'].split(':')[1])
        env['CUDA_VISIBLE_DEVICES'] = ','.join(str(start + i) for i in range(pins['settings']['devices']))
    return env


def start_child(run, pins, spec, work, log_name, *, export=False):
    """The trainer process: here, or on the paired computer the run was placed on."""
    home = pins['accelerator'].get('home_computer')
    devices = 1 if export else pins['settings']['devices']
    if home:
        from modelanvil.compute import home_service
        from modelanvil.compute.models import HomeComputer
        home_service.require_enabled()
        computer = HomeComputer.all_objects.filter(tenant_id=run.tenant_id, computer_id=home).first()
        if computer is None:
            raise ValueError('The computer this run was placed on is no longer paired.')
        child = home_service.RemoteChild(computer, spec, work, devices, log_path=work / log_name)
        _record_transfer(run, child, export)
        return child
    command = ([sys.executable, str(TRAINER), str(work / 'export.json')] if export
               else child_command(work / 'spec.json', devices))
    return Child(command, child_env(pins), work / log_name)


def _record_transfer(run, child, export):
    """How much was sent to the other computer and how long it took, for the run page."""
    from modelanvil.runners.models import TrainingRun
    with transaction.atomic():
        locked = TrainingRun.all_objects.select_for_update().get(pk=run.pk)
        home = dict(locked.hardware_config.get('home_computer') or {})
        home.update({'name': child.computer.name, 'job': 'export' if export else 'train'})
        home['bytes_sent'] = home.get('bytes_sent', 0) + child.stats['bytes_sent']
        home['upload_seconds'] = round(home.get('upload_seconds', 0) + child.stats['upload_seconds'], 3)
        locked.hardware_config = {**locked.hardware_config, 'home_computer': home}
        locked.save(update_fields=['hardware_config', 'updated_at'])


def _write_rows(path, rows):
    with open(path, 'w', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps({'token_ids': row['token_ids'], 'labels': row.get('labels', row['token_ids'])}) + '\n')


def execute_training(run, context):
    from modelanvil.runners.models import RunnerManifest
    from modelanvil.runners.training.registry import resolve_inputs as registry_resolve_inputs
    from modelanvil.device_admission import device_lease
    pins = run.hardware_config['pins']
    if not context.heartbeat(progress=run.current_step / run.total_steps):
        return
    runner = RunnerManifest.all_objects.get(manifest_id=pins['runner_id'], tenant_id=run.tenant_id)
    inputs = registry_resolve_inputs(dataset=run.dataset_revision, base=run.base_model_version, tokenizer=run.tokenizer_version,
        runner=runner, pool=run.pool, tenant=run.tenant_id, project=run.project_id, steps=run.total_steps, require_capacity=False,
        recipe_type=run.recipe_type, initialization_seed=run.initialization_seed, hyperparameters=run.hyperparameters)
    if inputs['pins'] != pins or context.attempt.worker_id != pins['worker_id']:
        raise ValueError('Pinned inputs, placement or runtime changed; create a new run.')
    latest = run.checkpoints.order_by('-step').first()
    if (latest and latest.step != run.current_step) or (run.current_step and not latest):
        raise ValueError('Committed cursor lacks a matching checkpoint.')
    with contextlib.ExitStack() as stack:
        if not pins['accelerator'].get('home_computer'):
            for device in pins['accelerator']['devices']:
                stack.enter_context(device_lease(device))  # a paired computer leases its own devices
        work = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix='modelanvil-scale-run-')))
        with staged(inputs['bundle']['files'], run.tenant_id, run.project_id, work / 'base'):
            pass
        resume = None
        if latest:
            resume = work / 'resume'
            files = {name[len('ckpt/'):]: ref for name, ref in latest.weights_manifest['files'].items() if name.startswith('ckpt/')}
            with staged({f'ckpt/{n}': r for n, r in files.items()}, run.tenant_id, run.project_id, work / 'stage'):
                pass
            shutil.move(str(work / 'stage' / 'ckpt'), str(resume))
        _write_rows(work / 'train.jsonl', inputs['samples'])
        _write_rows(work / 'validation.jsonl', inputs['validation_samples'])
        if not context.heartbeat():
            return
        _run_child(run, context, inputs, pins, work, resume, latest)


def _spec(run, pins, work, resume, latest):
    settings = pins['settings']
    backend = pins['accelerator']['device']['backend']
    return {'mode': 'train', 'model_dir': str(work / 'base'), 'train_path': str(work / 'train.jsonl'),
            'validation_path': str(work / 'validation.jsonl'), 'output_dir': str(work / 'checkpoints'),
            'resume_dir': str(resume) if resume else None, 'backend': backend,
            'device_index': int(pins['accelerator']['device']['id'].split(':')[1]) if ':' in pins['accelerator']['device']['id'] and settings['devices'] == 1 else 0,
            'seed': run.initialization_seed, 'total_steps': run.total_steps, 'start_step': latest.step if latest else 0,
            'checkpoint_every': pins['checkpoint_interval'], 'pad_token_id': pins['pad_token_id'],
            'baseline_validation_loss': (latest.metrics.get('validation_loss_before_training') if latest else None),
            'settings': {**settings, 'learning_rate': settings['learning_rate']}}


def _run_child(run, context, inputs, pins, work, resume, latest):
    from modelanvil.runners.models import TrainingCheckpoint, TrainingRun
    spec_path = work / 'spec.json'
    spec = _spec(run, pins, work, resume, latest)
    spec_path.write_text(json.dumps(spec))
    child = start_child(run, pins, spec, work, 'trainer.log')
    try:
        last_beat, failure, steps_since = 0.0, None, []
        with transaction.atomic():
            locked = _locked_live_run(context, run.run_id)
            if locked.started_at is None:
                locked.started_at = timezone.now(); locked.status = TrainingRun.Status.RUNNING
                locked.save(update_fields=['started_at', 'status', 'updated_at'])
        progress = run.current_step / run.total_steps
        while True:
            try:
                event = child.events.get(timeout=HEARTBEAT_SECONDS)
            except queue.Empty:
                event = 'tick'
            if time.monotonic() - last_beat >= HEARTBEAT_SECONDS or event is None:
                if not context.heartbeat(progress=progress):
                    return
                last_beat = time.monotonic()
            if event == 'tick':
                continue
            if event is None:
                break
            kind = event.get('event')
            if kind == 'step':
                progress = min(1.0, event['step'] / run.total_steps)
                steps_since.append(event)
            elif kind == 'failed':
                failure = event.get('message') or 'Training failed.'
            elif kind == 'checkpoint':
                stop = _commit_checkpoint(run, context, inputs, pins, event, steps_since)
                steps_since = []
                if stop is None:
                    return  # fenced or cancelled; the stale attempt stops here
                if stop:
                    child.stop()
                    break
        code = child.process.wait()
        if failure or (code not in (0, None) and not run.hardware_config.get('early_stop')):
            run.refresh_from_db(fields=['hardware_config'])
            if not run.hardware_config.get('early_stop'):
                raise ValueError(failure or f'Training process exited with code {code}: {child.tail()}')
        _export(run, context, pins, work)
    finally:
        child.close()


def _commit_checkpoint(run, context, inputs, pins, event, steps):
    """Store the checkpoint files and commit the cursor under the job fence. Returns True to stop early, None when fenced."""
    from modelanvil.runners.models import TrainingCheckpoint, TrainingRun
    step = event['step']
    directory = Path(event['path'])
    metrics = {**event['metrics'], 'updates_since_checkpoint': len(steps),
               'training_pairs': sum(s['training_pairs'] for s in steps) or event['metrics'].get('training_pairs', 0),
               'engine_wall_seconds': sum(s['engine_wall_seconds'] for s in steps), 'cpu_seconds': 0.0,
               'measured_at': timezone.now().isoformat(), 'trainable_parameters': pins['trainable_parameters']}
    metrics['tokens_per_second'] = metrics['training_pairs'] / metrics['engine_wall_seconds'] if metrics['engine_wall_seconds'] else None
    if not context.heartbeat(progress=step / run.total_steps):
        return None
    files = _checkpoint_files(directory, run, context, step)
    stop = None
    try:
        with transaction.atomic():
            locked = _locked_live_run(context, run.run_id)
            expected = locked.checkpoints.order_by('-step').values_list('step', flat=True).first() or 0
            if locked.current_step != expected or step <= locked.current_step:
                raise ValueError('Training cursor changed; checkpoint publication refused.')
            state = {'run_id': str(run.run_id), 'step': step, 'pins': pins, 'files': files,
                     'optimizer': {**pins['optimizer'], 'updates': step}, 'tokenizer': inputs['tokenizer'], 'metrics': metrics,
                     'attempt_id': str(context.attempt.attempt_id), 'fencing_token': context.fencing_token}
            TrainingCheckpoint.all_objects.create(tenant_id=run.tenant_id, training_run=locked, step=step,
                                                  state_digest=digest(state), weights_manifest=state, metrics=metrics)
            locked.current_step, locked.latest_loss = step, metrics['loss']
            locked.metrics_log = [*locked.metrics_log, *({**s, 'cpu_seconds': 0.0} for s in steps[:-1]), metrics]
            locked.status = TrainingRun.Status.RUNNING
            stop = stopping.stop_record([(c.step, c.metrics.get('validation_loss')) for c in locked.checkpoints.order_by('step')],
                                        pins.get('early_stopping'), run.total_steps) if pins.get('early_stopping') else None
            if stop:
                locked.hardware_config = {**locked.hardware_config, 'early_stop': stop}
            locked.save(update_fields=['current_step', 'latest_loss', 'metrics_log', 'status', 'updated_at', 'hardware_config'])
    except ValueError:
        if getattr(context, 'lease_lost', False) or getattr(context, 'cancel_requested', False):
            return None
        raise
    finally:
        shutil.rmtree(directory, ignore_errors=True)
    run.current_step = step
    return bool(stop)


def best_checkpoint(run):
    checkpoints = list(run.checkpoints.filter(is_valid=True).order_by('step'))
    measured = [c for c in checkpoints if type(c.metrics.get('validation_loss')) in (int, float) and math.isfinite(c.metrics['validation_loss'])]
    return min(measured, key=lambda c: c.metrics['validation_loss']) if measured else checkpoints[-1]


def _export(run, context, pins, work):
    """Merge the best checkpoint into a standalone 16-bit model and store it for the candidate version."""
    from modelanvil.runners.models import TrainingRun
    run.refresh_from_db()
    checkpoint = best_checkpoint(run)
    bundle = checkpoint_bundle(run, checkpoint)
    source = work / 'export-source'
    files = {name[len('ckpt/'):]: ref for name, ref in bundle['files'].items() if name.startswith('ckpt/')}
    with staged({f'ckpt/{n}': r for n, r in files.items() if not n.startswith('trainer_state')}, run.tenant_id, run.project_id, work / 'export-stage'):
        pass
    shutil.move(str(work / 'export-stage' / 'ckpt'), str(source))
    output = work / 'export'
    precision = 'bf16' if pins['precision'] in ('bf16', 'fp32') and pins['accelerator']['device']['backend'] != 'cpu' else 'fp32'
    spec = {'mode': 'export', 'checkpoint_dir': str(source), 'model_dir': str(work / 'base'), 'output_dir': str(output),
            'export_precision': precision, 'copy_files': list(EXPORT_FILES)}
    (work / 'export.json').write_text(json.dumps(spec))
    child = start_child(run, pins, spec, work, 'export.log', export=True)
    try:
        while child.process.poll() is None:
            if not context.heartbeat(progress=1.0):
                return
            time.sleep(1 if child.process.poll() is None else 0)
            with contextlib.suppress(Exception):
                child.process.wait(timeout=HEARTBEAT_SECONDS)
        if child.process.returncode != 0:
            raise ValueError('Merging the trained model failed: ' + child.tail())
    finally:
        child.close()
    stored = {}
    for path in sorted(output.iterdir()):
        if path.is_file():
            stored[path.name] = _store_file(path, run, context, 'export')
    with transaction.atomic():
        locked = _locked_live_run(context, run.run_id)
        locked.hardware_config = {**locked.hardware_config, 'export': {'step': checkpoint.step, 'files': stored,
                                                                       'checkpoint_digest': checkpoint.state_digest, 'precision': precision}}
        locked.save(update_fields=['hardware_config', 'updated_at'])


def finalize_job(job, status):
    """Terminal accounting; on success publish the merged model as a chat-ready safetensors version."""
    from modelanvil.budgets.models import BudgetReservation, UsageEvent
    from modelanvil.jobs.models import Job
    from modelanvil.runners.models import Model, ModelVersion, TrainingRun
    run = TrainingRun.all_objects.select_for_update().get(job=job, tenant_id=job.tenant_id)
    if not is_worker_run(run):
        return
    if status == Job.Status.SUCCEEDED:
        export = run.hardware_config.get('export')
        if run.current_step != run.total_steps and not stopping.stopped_early(run):
            raise ValueError('Worker cannot declare success before all checkpointed steps complete.')
        if not export:
            raise ValueError('The trained model was not exported; success refused.')
        checkpoint = run.checkpoints.get(step=export['step'])
        if checkpoint.state_digest != export['checkpoint_digest']:
            raise ValueError('Exported checkpoint lineage changed.')
        base = run.base_model_version
        pins = run.hardware_config['pins']
        if base is None:
            # Scratch runs carry no base on the record; the resolver materialized and pinned one.
            base = ModelVersion.all_objects.filter(model_version_id=pins.get('base_id')).first()
        if base is None:
            raise ValueError('The run has no base model to export from.')
        raw_source = pins.get('source')
        source = {**(raw_source if isinstance(raw_source, dict) else {'kind': raw_source} if raw_source else {}),
                  'fine_tuned_by_run': str(run.run_id)}
        manifest = {'source': source, 'files': export['files'], 'format': 'safetensors'}
        payload = json.dumps(manifest, sort_keys=True).encode()
        snapshot_sha, object_key = hashlib.sha256(payload).hexdigest(), f'scale-training/{run.run_id}/snapshot.json'
        artifact = Artifact.all_objects.filter(tenant_id=run.tenant_id, object_key=object_key,
                                               sha256=snapshot_sha).first()
        if artifact is None:
            artifact = Artifact.all_objects.create(tenant_id=run.tenant_id, project_id=run.project_id,
                storage_location_id='local', object_key=object_key, sha256=snapshot_sha,
                byte_size=len(payload), media_type='application/json')
            upload_staged_artifact(artifact, io.BytesIO(payload), backend=artifact_storage_backend())
        ref = {'artifact_id': str(artifact.artifact_id), 'sha256': artifact.sha256, 'byte_size': artifact.byte_size}
        name = (base.model.name if base.model_id else 'model')[:60]
        model = Model.all_objects.create(tenant_id=run.tenant_id, project_id=run.project_id,
                                         name=f'{name}-tuned-{run.run_id.hex[-8:]}', intended_tasks=['text_generation'])
        config = {k: v for k, v in pins['config'].items() if k != 'runtime'}
        weights = sorted(r['sha256'] for n, r in export['files'].items() if n.endswith('.safetensors'))
        run.output_model_version = ModelVersion.all_objects.create(tenant_id=run.tenant_id, project_id=run.project_id,
            model=model, revision_no=1, tokenizer=run.tokenizer_version, architecture_ref=ARCHITECTURE,
            artifact_manifest_id=ref['artifact_id'], state=ModelVersion.State.DRAFT, producing_job_id=job.job_id,
            parameters_count=pins['memory_plan']['total_parameters'], license_evidence=base.license_evidence,
            metadata={'source': source, 'snapshot_manifest': ref, 'format': 'safetensors', 'vocab_size': base.metadata.get('vocab_size'),
                      'configuration': config, 'license_expression': base.metadata.get('license_expression'), 'imported': False,
                      'trained': True, 'load_tested': False, 'source_run_id': str(run.run_id), 'selected_checkpoint_step': checkpoint.step,
                      'checkpoint_digest': checkpoint.state_digest, 'runtime_contract': CONTRACT_DIGEST,
                      'weights_sha256': hashlib.sha256(''.join(weights).encode()).hexdigest(), 'recipe': run.recipe_type,
                      'precision': export['precision'], 'base_model_version_id': str(base.model_version_id)})
        run.status = TrainingRun.Status.COMPLETED
    else:
        run.status = TrainingRun.Status.CANCELLED if job.desired_action == Job.DesiredAction.CANCEL else TrainingRun.Status.FAILED
    reservation = BudgetReservation.all_objects.get(tenant_id=run.tenant_id, reservation_id=run.resource_reservation_id, job_id=job.job_id)
    committed = run.current_step - run.hardware_config.get('recovery', {}).get('start_step', 0)
    reservation.settle(committed)
    UsageEvent.record(tenant_id=run.tenant_id, provider_event_key=f'training:{run.run_id}', quantity=committed,
        unit='training_steps', reservation=reservation,
        detail={'runtime': RUNTIME_ID, 'cpu_seconds': 0, 'training_pairs': sum(m.get('training_pairs', 0) for m in run.metrics_log),
                'status': run.status})
    run.completed_at = timezone.now()
    run.save(update_fields=['status', 'output_model_version', 'completed_at', 'updated_at'])


def generate_candidate_completion(bundle, prompt, max_new_tokens=8):
    raise ValueError('Chat with the finished model in the Playground (or POST /api/v1/inference/chat/completions '
                     'with its model version); checkpoints of this runtime are not loaded one by one.')


def verify_external_loadable(bundle):
    return {'is_loadable': True, 'format': 'huggingface_safetensors', 'model_instantiated': False,
            'weights_sha256': bundle['weights_manifest.json']['weights_sha256'], 'verification_scope': 'checksummed_checkpoint_files',
            'independent_runtime_verified': False, 'production_qualified': False}
