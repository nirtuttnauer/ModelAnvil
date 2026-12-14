"""Recommended fine-tuning settings for a small language model on a given machine.

The advisor turns three facts (model size, hardware memory, dataset shape) into a full
training plan: method (full fine-tune, LoRA or QLoRA), adapter shape, learning rate,
epochs, sequence length, batch size, precision, a memory estimate and a time range.
Every value comes with a one-line reason so people can see why it was chosen.

It is pure arithmetic: no tensor framework, no network, no database. The memory model
follows the usual accounting for transformer training (weights, gradients, AdamW
states, activations with or without checkpointing, runtime overhead), and the rules
follow widely used defaults from the LoRA and QLoRA papers and common SLM recipes.
Estimates are planning numbers, not measurements: preflight still checks the real run.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

GIB = 1024 ** 3
GOALS = ('fast', 'balanced', 'quality')
BACKENDS = ('cuda', 'rocm', 'mps', 'xpu', 'cpu')
TASKS = ('chat', 'classification', 'completion')
ALL_LINEAR = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']
ATTENTION_ONLY = ['q_proj', 'v_proj']
# Leave room for fragmentation, the framework cache and the rest of the system.
USABLE_FRACTION = {'cuda': 0.9, 'rocm': 0.9, 'xpu': 0.85, 'mps': 0.7, 'cpu': 0.6}
RUNTIME_OVERHEAD = {'cuda': 0.8 * GIB, 'rocm': 0.8 * GIB, 'xpu': 0.8 * GIB, 'mps': 0.5 * GIB, 'cpu': 0.3 * GIB}
# Sustained training throughput (FLOP/s) used for time ranges: [optimistic, conservative].
THROUGHPUT = {'cuda': (40e12, 8e12), 'rocm': (30e12, 6e12), 'xpu': (15e12, 3e12), 'mps': (6e12, 1.5e12), 'cpu': (0.4e12, 0.08e12)}
MAX_PARAMETERS = 15_000_000_000


@dataclass(frozen=True)
class Shape:
    layers: int
    hidden: int


def model_shape(parameters, layers=None, hidden=None):
    """Use the reported shape, or infer a typical decoder shape from the parameter count."""
    if layers and hidden:
        return Shape(int(layers), int(hidden))
    # Typical small decoders: 135M ~ 30x576, 360M ~ 32x960, 1.7B ~ 24x2048, 3B ~ 36x2560, 8B ~ 32x4096.
    if parameters < 250e6:
        layers = 30
    elif parameters < 600e6:
        layers = 32
    elif parameters < 2.5e9:
        layers = 26
    elif parameters < 5e9:
        layers = 34
    else:
        layers = 32
    hidden = int(math.sqrt(parameters / (12 * layers)))
    return Shape(layers, max(256, hidden - hidden % 64))


def _power_of_two_at_least(value, low, high):
    size = low
    while size < value and size < high:
        size *= 2
    return min(size, high)


def _bytes_per_weight(precision):
    return {'fp32': 4, 'bf16': 2, 'fp16': 2, 'nf4': 0.55}[precision]


def compute_precision(backend):
    """Mixed-precision compute type for real-shape plans: bf16 on GPUs (including Apple), fp32 on CPU."""
    return 'fp32' if backend == 'cpu' else 'bf16'


def precision_for(backend, method):
    if method == 'qlora':
        return 'nf4'
    if backend in ('cuda', 'rocm', 'xpu'):
        return 'bf16'
    if backend == 'mps':
        return 'fp16'
    return 'fp32'


def adapter_parameters(shape, rank, targets):
    """LoRA adds rank * (in + out) parameters per adapted matrix per layer."""
    hidden = shape.hidden
    intermediate = int(hidden * 8 / 3)
    widths = {'q_proj': (hidden, hidden), 'k_proj': (hidden, hidden), 'v_proj': (hidden, hidden), 'o_proj': (hidden, hidden),
              'gate_proj': (hidden, intermediate), 'up_proj': (hidden, intermediate), 'down_proj': (intermediate, hidden)}
    return shape.layers * sum(rank * sum(widths[name]) for name in targets)


def memory_estimate(*, parameters, shape, method, precision, backend, micro_batch, sequence, rank=16, targets=ALL_LINEAR,
                    checkpointing=True):
    """Peak training memory in bytes, itemized."""
    weight_bytes = parameters * _bytes_per_weight(precision)
    if method == 'full':
        trainable = parameters
        # Mixed precision keeps an fp32 master copy; fp32 training already has it.
        master = parameters * 4 if precision in ('bf16', 'fp16') else 0
        gradients = parameters * (2 if precision in ('bf16', 'fp16') else 4)
    else:
        trainable = adapter_parameters(shape, rank, targets)
        master = trainable * 4
        gradients = trainable * 4
    optimizer = trainable * 8  # AdamW keeps two fp32 moments per trainable parameter.
    activation_dtype = 4 if precision == 'fp32' else 2
    tokens = micro_batch * sequence
    if checkpointing:
        # Only each layer's input is kept, plus one layer recomputed at a time.
        activations = tokens * shape.hidden * activation_dtype * (shape.layers + 18)
    else:
        activations = tokens * shape.hidden * activation_dtype * shape.layers * 18
    vocabulary = 50_000
    logits = tokens * vocabulary * 4
    overhead = RUNTIME_OVERHEAD[backend]
    parts = {'weights': weight_bytes + master, 'gradients': gradients, 'optimizer': optimizer,
             'activations': activations + logits, 'overhead': overhead}
    return {'total_bytes': int(sum(parts.values())), 'parts': {key: int(value) for key, value in parts.items()},
            'trainable_parameters': int(trainable)}


def dataset_profile(rows):
    """Summarize example lengths. Tokens are estimated at four characters per token."""
    lengths = sorted(max(1, math.ceil(len(text) / 4)) for text in rows if isinstance(text, str) and text)
    if not lengths:
        return {'examples': 0, 'mean_tokens': 0, 'p95_tokens': 0, 'max_tokens': 0}
    p95 = lengths[min(len(lengths) - 1, math.ceil(0.95 * len(lengths)) - 1)]
    return {'examples': len(lengths), 'mean_tokens': round(sum(lengths) / len(lengths)), 'p95_tokens': p95, 'max_tokens': lengths[-1]}


def _validate(parameters, backend, goal, task, examples, memory_bytes):
    if type(parameters) is not int or not 1_000_000 <= parameters <= MAX_PARAMETERS:
        raise ValueError('Model size must be between 1 million and 15 billion parameters.')
    if backend not in BACKENDS:
        raise ValueError(f'Device must be one of: {", ".join(BACKENDS)}.')
    if goal not in GOALS:
        raise ValueError('Goal must be fast, balanced or quality.')
    if task not in TASKS:
        raise ValueError('Task must be chat, classification or completion.')
    if type(examples) is not int or examples < 0:
        raise ValueError('Training example count must be a whole number.')
    if memory_bytes is not None and (type(memory_bytes) is not int or memory_bytes <= 0):
        raise ValueError('Device memory must be a positive number of bytes.')


def _choose_rank_and_method(parameters, examples, goal, backend, exact, usable, fits, reasons, warnings):
    # LoRA rank grows with data and the quality goal; tiny data gets a small rank to limit overfitting.
    if examples < 500:
        rank = 8
    elif examples < 5_000:
        rank = 16
    else:
        rank = 32
    if goal == 'quality' and examples >= 2_000:
        rank *= 2
    if goal == 'fast':
        rank = max(8, rank // 2)
    targets = ATTENTION_ONLY if goal == 'fast' else ALL_LINEAR

    # Method: full fine-tuning is best for small models with enough data when it fits;
    # otherwise LoRA; QLoRA where 4-bit kernels exist (bitsandbytes on NVIDIA/AMD, MLX on Apple silicon).
    candidates = []
    if parameters <= 1_500_000_000 and examples >= 1_000 and goal != 'fast':
        candidates.append('full')
    candidates.append('lora')
    # 4-bit bases: bitsandbytes on NVIDIA/AMD; on Apple silicon only the native MLX profile (not real-shape plans).
    if backend in ('cuda', 'rocm') or (backend == 'mps' and exact is None):
        candidates.append('qlora')
    method = None
    for option in candidates:
        ok, _ = fits(option, 1, rank, targets)
        if ok:
            method = option
            break
    if method is None:
        method = candidates[-1]
        warnings.append(
            'Even the most memory-efficient method is estimated to exceed this device. Choose a smaller model or a machine with more memory.'
        )
    if method == 'full':
        reasons['method'] = 'The model is small and you have enough examples, so updating every weight gives the best quality and still fits in memory.'
    elif method == 'lora':
        reasons['method'] = (
            'Your dataset is small, so a low-rank adapter learns the task without overwriting what the model already knows.'
            if examples < 1_000
            else 'Full fine-tuning would not fit or would be wasteful here; a LoRA adapter trains a few million weights and keeps quality close.'
            if parameters > 1_500_000_000 or (usable and not fits('full', 1, rank, targets)[0])
            else 'A LoRA adapter trains quickly and keeps the base model intact.'
        )
    else:
        reasons['method'] = 'The model only fits if its frozen weights are loaded in 4-bit, so QLoRA trains an adapter on top of a 4-bit base.'
    return method, rank, targets


def _choose_schedule(parameters, examples, goal, method, micro, devices, accumulation, sequence, mean_tokens, packing, checkpointing, backend, exact, reasons, warnings):
    # Learning rate: adapters tolerate ~10x higher rates than full fine-tuning; bigger models want lower rates.
    if method == 'full':
        learning_rate = 5e-5 if parameters < 500e6 else 2e-5
        reasons['learning_rate'] = 'Full fine-tuning moves every weight, so a low rate avoids erasing what the model already knows.'
    else:
        learning_rate = 2e-4 if parameters <= 3e9 else 1e-4
        reasons['learning_rate'] = 'Adapters start from zero and need a higher rate; this is the standard LoRA starting point.'
    if goal == 'fast' and method != 'full':
        learning_rate = min(learning_rate * 1.5, 3e-4)

    # Epochs: more passes over small data, one pass over large data.
    epochs = 5 if examples < 200 else 3 if examples < 2_000 else 2 if examples < 20_000 else 1
    if goal == 'fast':
        epochs = max(1, epochs - 1)
    reasons['epochs'] = (
        f'{epochs} passes: small datasets need repetition to learn the pattern.'
        if epochs >= 3
        else f'{epochs} pass{"es" if epochs > 1 else ""}: with this much data more repetition mostly overfits.'
    )
    if examples and examples < 50:
        warnings.append('Fewer than 50 examples rarely teach a model a new task. Aim for a few hundred varied examples.')

    rows_per_step = micro * devices * accumulation
    trained_rows = examples * epochs
    if packing and mean_tokens:
        trained_rows = math.ceil(trained_rows * mean_tokens / sequence)
    steps = max(1, math.ceil(trained_rows / rows_per_step)) if examples else 0
    warmup = max(5, math.ceil(steps * 0.03)) if steps else 0

    precision = precision_for(backend, method)
    if exact is not None and method != 'qlora':
        precision = compute_precision(backend)
    reasons['precision'] = {
        'bf16': 'bfloat16 halves memory with no loss scaling needed on this GPU.',
        'fp16': 'Half precision saves unified memory on Apple silicon.',
        'fp32': 'Full precision on CPU, where half precision is not faster.',
        'nf4': (
            'The frozen base is quantized to 4-bit with MLX; the adapter trains in half precision.'
            if backend == 'mps'
            else 'The frozen base is stored in 4-bit NormalFloat; the adapter trains in bfloat16.'
        ),
    }[precision]

    # Time: 6 FLOPs per parameter per token for full training; adapters skip weight gradients (~4).
    tokens_per_epoch = examples * (mean_tokens or sequence)
    flops_per_token = (6 if method == 'full' else 4) * parameters * (1.33 if checkpointing else 1)
    total_flops = tokens_per_epoch * epochs * flops_per_token
    fast, slow = THROUGHPUT[backend]
    fast, slow = (fast * devices * 0.85, slow * devices * 0.85) if devices > 1 else (fast, slow)
    minutes = [max(1, math.ceil(total_flops / fast / 60)), max(1, math.ceil(total_flops / slow / 60))] if examples else None
    return learning_rate, epochs, steps, warmup, precision, minutes


def recommend(*, parameters=None, backend='cuda', memory_bytes=None, examples=0, mean_tokens=0, p95_tokens=0,
              goal='balanced', task='chat', context_limit=4096, layers=None, hidden=None, config=None, devices=1):
    """Return a full training plan with reasons. `memory_bytes` is device memory (unified memory on Apple, RAM on CPU).

    With a Hugging Face ``config`` the plan uses the model's real shape (exact parameter count, attention heads,
    vocabulary) and the per-device memory planner, and can spread a run over several ``devices``.
    """
    exact = None
    if config is not None:
        from modelanvil.runners.training.scale import planner
        exact = planner.shape_from_config(config)
        parameters = planner.parameter_counts(exact)['total']
        layers, hidden = exact.layers, exact.hidden
        context_limit = min(exact.max_positions, 131_072)
    if type(devices) is not int or not 1 <= devices <= 64:
        raise ValueError('Devices must be a whole number from 1 to 64.')
    _validate(parameters, backend, goal, task, examples, memory_bytes)
    shape = model_shape(parameters, layers, hidden)
    usable = int(memory_bytes * USABLE_FRACTION[backend]) if memory_bytes else None
    reasons, warnings = {}, []

    # Sequence length: cover 95% of examples without padding everything to the model's full context.
    longest = p95_tokens or (256 if task == 'chat' else 128)
    if task == 'classification':
        longest = min(longest, 512)
    sequence = _power_of_two_at_least(max(longest, 64), 128, max(128, min(context_limit, 8192)))
    reasons['sequence_length'] = (
        f'Covers about 95% of your examples (~{p95_tokens} tokens).'
        if p95_tokens
        else 'A safe default until your dataset is added.'
    )
    packing = bool(mean_tokens) and task != 'classification' and mean_tokens * 3 < sequence and examples >= 200
    if packing:
        reasons['packing'] = 'Examples are short compared with the sequence length, so several are packed per row to avoid wasted padding.'

    # Effective batch: smaller for tiny datasets so there are still enough optimizer steps.
    effective_batch = 8 if examples < 500 else 16 if examples < 20_000 else 32
    reasons['effective_batch'] = (
        'Small datasets need more, smaller updates.' if effective_batch == 8
        else 'A stable batch for mid-sized datasets.' if effective_batch == 16
        else 'Large datasets train faster and steadier with bigger batches.'
    )

    strategy = 'single' if devices == 1 else ('fsdp' if parameters > 3e9 else 'ddp')

    def strategy_for(method):
        # FSDP shards 16-bit weights; a 4-bit base is replicated with DDP instead.
        return 'ddp' if method == 'qlora' and devices > 1 else strategy

    def fits(method, micro, rank, targets, checkpointing=True, share=1.0):
        if exact is not None:
            from modelanvil.runners.training.scale import planner
            estimate = planner.estimate(exact, planner.Settings(
                method=method, precision=compute_precision(backend), micro_batch=micro, sequence=sequence,
                gradient_checkpointing=checkpointing, optimizer='adamw_8bit' if method == 'qlora' else 'adamw', rank=rank,
                targets=tuple(targets), chunked_loss=True, strategy=strategy_for(method), devices=devices), backend)
            if usable is not None:
                usable_here = int(memory_bytes * planner.USABLE_FRACTION[backend])
                return estimate['total_bytes'] <= usable_here * share, estimate
            return True, estimate
        estimate = memory_estimate(
            parameters=parameters, shape=shape, method=method, precision=precision_for(backend, method),
            backend=backend, micro_batch=micro, sequence=sequence, rank=rank, targets=targets,
            checkpointing=checkpointing,
        )
        return usable is None or estimate['total_bytes'] <= usable * share, estimate

    method, rank, targets = _choose_rank_and_method(
        parameters, examples, goal, backend, exact, usable, fits, reasons, warnings,
    )

    # Micro batch: the largest power of two that leaves headroom, up to the effective batch.
    micro = 1
    while micro * 2 * devices <= effective_batch and fits(method, micro * 2, rank, targets, share=0.85)[0]:
        micro *= 2
    accumulation = max(1, effective_batch // (micro * devices))
    checkpointing = not fits(method, micro, rank, targets, checkpointing=False, share=0.85)[0]
    _, estimate = fits(method, micro, rank, targets, checkpointing=checkpointing)
    reasons['batch'] = (
        (f'{devices} devices each take ' if devices > 1 else '')
        + f'{micro} example{"s" if micro > 1 else ""} per step'
        + (' that fit' if devices > 1 else f' fit{"s" if micro == 1 else ""}')
        + f' in memory; gradients are accumulated over {accumulation} step{"s" if accumulation > 1 else ""} to reach {effective_batch}.'
    )
    reasons['gradient_checkpointing'] = (
        'On: recomputing activations saves memory at about 30% extra compute.'
        if checkpointing
        else 'Off: there is enough memory, so training runs faster without recomputation.'
    )

    learning_rate, epochs, steps, warmup, precision, minutes = _choose_schedule(
        parameters, examples, goal, method, micro, devices, accumulation,
        sequence, mean_tokens, packing, checkpointing, backend, exact, reasons, warnings,
    )

    lora = None
    if method != 'full':
        lora = {'r': rank, 'alpha': rank * 2, 'dropout': 0.05 if examples < 1_000 else 0.0, 'target_modules': targets}
        reasons['lora'] = (
            f'Rank {rank} with alpha {rank * 2}; '
            + ('attention projections only, for speed.' if goal == 'fast' else 'all linear layers, which matches full fine-tuning more closely than attention-only adapters.')
        )

    fit = None
    if exact is not None and memory_bytes:
        from modelanvil.runners.training.scale import planner
        usable = int(memory_bytes * planner.USABLE_FRACTION[backend])
    if usable is not None:
        fit = {
            'usable_bytes': usable, 'device_bytes': memory_bytes,
            'headroom_bytes': usable - estimate['total_bytes'],
            'status': 'fits' if estimate['total_bytes'] <= usable * 0.85 else 'tight' if estimate['total_bytes'] <= usable else 'too_large',
        }
        if fit['status'] == 'tight':
            warnings.append('This plan is close to the memory limit. Close other apps, or shorten the sequence length if training runs out of memory.')

    return {
        'model': {
            'parameters': parameters, 'layers': shape.layers, 'hidden_size': shape.hidden,
            'shape_source': 'config' if exact is not None else 'estimated',
            **({'vocabulary': exact.vocab, 'kv_heads': exact.kv_heads, 'context': exact.max_positions, 'model_type': exact.model_type}
               if exact is not None else {}),
        },
        'hardware': {'backend': backend, 'memory_bytes': memory_bytes},
        'dataset': {'examples': examples, 'mean_tokens': mean_tokens, 'p95_tokens': p95_tokens},
        'goal': goal, 'task': task,
        'plan': {
            'method': method, 'precision': precision, 'lora': lora,
            'learning_rate': learning_rate, 'scheduler': 'cosine', 'warmup_steps': warmup,
            'weight_decay': 0.0 if method != 'full' else 0.01,
            'epochs': epochs, 'sequence_length': sequence, 'packing': packing,
            'micro_batch_size': micro, 'gradient_accumulation_steps': accumulation, 'effective_batch_size': effective_batch,
            'gradient_checkpointing': checkpointing, 'optimizer': 'adamw_8bit' if method == 'qlora' and backend != 'mps' else 'adamw',
            'max_grad_norm': 1.0, 'steps': steps, 'devices': devices,
            'strategy': strategy_for(method),
            'chunked_loss': exact is not None,
        },
        'memory': {**estimate, 'fit': fit},
        'minutes': minutes,
        'reasons': reasons,
        'warnings': warnings,
        'sweep': {'learning_rate': sorted({round(learning_rate * factor, 8) for factor in (0.5, 1, 2)})},
    }


def training_settings(advice):
    """The plan as ``hyperparameters.training`` for the any-model runtime (scale_runtime.validate_settings)."""
    plan = advice['plan']
    value = {'learning_rate': plan['learning_rate'], 'weight_decay': plan['weight_decay'], 'warmup_steps': plan['warmup_steps'],
             'scheduler': plan['scheduler'], 'precision': 'bf16' if plan['precision'] == 'nf4' else plan['precision'],
             'micro_batch_size': plan['micro_batch_size'], 'gradient_accumulation_steps': plan['gradient_accumulation_steps'],
             'sequence_length': plan['sequence_length'], 'packing': plan['packing'],
             'gradient_checkpointing': plan['gradient_checkpointing'], 'chunked_loss': True, 'optimizer': plan['optimizer'],
             'max_grad_norm': plan['max_grad_norm'], 'devices': plan.get('devices', 1), 'strategy': plan.get('strategy', 'single')}
    if value['precision'] == 'fp16' and advice['hardware']['backend'] in ('mps', 'cpu'):
        value['precision'] = 'bf16' if advice['hardware']['backend'] == 'mps' else 'fp32'
    if plan['lora']:
        value['lora'] = {'r': plan['lora']['r'], 'alpha': plan['lora']['alpha'], 'dropout': plan['lora']['dropout'],
                         'target_modules': 'all-linear' if plan['lora']['target_modules'] == ALL_LINEAR else list(plan['lora']['target_modules'])}
    return value
