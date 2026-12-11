"""Training process for any decoder-only Hugging Face model, one device or many.

Runs as its own process (``python trainer.py spec.json``, or under
``torch.distributed.run`` for several GPUs) so that a run's memory is returned to the
system when it ends and a cancelled run can be stopped at once. It never imports
Django and never touches the network: the parent stages verified files, reads the
JSON events this process prints on stdout (one per line, rank 0 only) and stores
checkpoints.

Features: bf16/fp16/fp32 mixed precision, full fine-tuning, LoRA and QLoRA (4-bit NF4
via bitsandbytes), gradient checkpointing, micro batches with exact token-weighted
gradient accumulation, sequence packing with per-example attention isolation, chunked
next-token loss for large vocabularies, AdamW or 8-bit AdamW, warmup + cosine/linear
schedules, periodic validation, DDP or FSDP across GPUs, and checkpoints that resume
bit-for-bit in data order (weights, optimizer moments, scaler, RNG, data cursor).

Nothing here uses pickle: checkpoints are safetensors plus JSON.
"""
from __future__ import annotations

import contextlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path

EVENT_PREFIX = '@@modelanvil '
LOSS_CHUNK_TOKENS = 1024
LAYER_NORM_HINTS = ('norm', 'ln_', 'layernorm', 'bias')


# ----------------------------------------------------------------------------- events

class Events:
    def __init__(self, rank):
        self.rank = rank

    def emit(self, _event, **values):
        if self.rank == 0:
            sys.stdout.write(EVENT_PREFIX + json.dumps({'event': _event, **values}, allow_nan=False, default=float) + '\n')
            sys.stdout.flush()


# ----------------------------------------------------------------------------- data

def load_rows(path):
    rows = []
    with open(path, encoding='utf-8') as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                ids = row['token_ids']
                labels = row.get('labels') or list(ids)
                if len(ids) != len(labels) or len(ids) < 2:
                    raise ValueError('Every example needs at least two tokens and one label per token.')
                rows.append({'token_ids': ids, 'labels': labels})
    return rows


def pack_rows(rows, sequence):
    """Greedy packing in the given order. Each packed row keeps example boundaries in position_ids."""
    packed, current = [], {'input_ids': [], 'labels': [], 'position_ids': [], 'examples': 0}
    for row in rows:
        ids, labels = row['token_ids'][:sequence], row['labels'][:sequence]
        if current['input_ids'] and len(current['input_ids']) + len(ids) > sequence:
            packed.append(current)
            current = {'input_ids': [], 'labels': [], 'position_ids': [], 'examples': 0}
        # The first token of an example is never predicted from the previous example.
        current['input_ids'] += ids
        current['labels'] += [-100] + labels[1:]
        current['position_ids'] += list(range(len(ids)))
        current['examples'] += 1
    if current['input_ids']:
        packed.append(current)
    return packed


def epoch_rows(rows, *, seed, epoch, sequence, packing):
    """Deterministic order for one epoch: shuffle, then pack or length-bucket to limit padding."""
    order = list(range(len(rows)))
    random.Random(seed * 1_000_003 + epoch).shuffle(order)
    shuffled = [rows[i] for i in order]
    if packing:
        return pack_rows(shuffled, sequence)
    # Sort inside windows of 64 so a micro batch holds similar lengths, keeping the shuffle's randomness.
    out = []
    for start in range(0, len(shuffled), 64):
        window = sorted(shuffled[start:start + 64], key=lambda r: len(r['token_ids']))
        out += [{'input_ids': r['token_ids'][:sequence], 'labels': [-100] + r['labels'][1:sequence],
                 'position_ids': list(range(min(len(r['token_ids']), sequence))), 'examples': 1} for r in window]
    return out


class MicroBatches:
    """Global micro batch ``i`` is a pure function of (seed, i): resume needs only the step."""

    def __init__(self, rows, *, seed, sequence, packing, micro_batch):
        self.rows, self.seed, self.sequence, self.packing, self.micro_batch = rows, seed, sequence, packing, micro_batch
        self._epoch, self._items = None, None
        first = epoch_rows(rows, seed=seed, epoch=0, sequence=sequence, packing=packing)
        self.per_epoch = max(1, len(first) // micro_batch)
        self._epoch, self._items = 0, first

    def get(self, index):
        epoch, offset = divmod(index, self.per_epoch)
        if epoch != self._epoch:
            self._epoch, self._items = epoch, epoch_rows(self.rows, seed=self.seed, epoch=epoch, sequence=self.sequence, packing=self.packing)
        return self._items[offset * self.micro_batch:(offset + 1) * self.micro_batch], epoch

    def tokens(self, items):
        return sum(sum(1 for label in item['labels'] if label != -100) for item in items)


def collate(items, pad_id, device):
    import torch
    width = max(len(item['input_ids']) for item in items)
    ids = torch.full((len(items), width), pad_id, dtype=torch.long)
    labels = torch.full((len(items), width), -100, dtype=torch.long)
    positions = torch.zeros((len(items), width), dtype=torch.long)
    mask = torch.zeros((len(items), width), dtype=torch.long)
    for row, item in enumerate(items):
        n = len(item['input_ids'])
        ids[row, :n] = torch.tensor(item['input_ids'])
        labels[row, :n] = torch.tensor(item['labels'])
        positions[row, :n] = torch.tensor(item['position_ids'])
        mask[row, :n] = 1
    packed = any(item['examples'] > 1 for item in items)
    batch = {'input_ids': ids.to(device), 'labels': labels.to(device), 'position_ids': positions.to(device)}
    if not packed:
        # Packed rows rely on position_ids resets for per-example attention; padding needs a mask.
        batch['attention_mask'] = mask.to(device)
    elif bool((mask == 0).any()):
        # Padding after packed examples continues as its own "example" so it never attends into real tokens.
        for row, item in enumerate(items):
            n = len(item['input_ids'])
            batch['position_ids'][row, n:] = torch.arange(width - n, device=device)
    return batch


# ----------------------------------------------------------------------------- model

def compute_dtype(name):
    import torch
    return {'bf16': torch.bfloat16, 'fp16': torch.float16, 'fp32': torch.float32}[name]


def resolve_device(spec, local_rank):
    import torch
    backend = spec['backend']
    if backend in ('cuda', 'rocm'):
        index = local_rank if spec.get('world', 1) > 1 else int(spec.get('device_index', 0))
        torch.cuda.set_device(index)
        return torch.device('cuda', index)
    if backend == 'xpu':
        index = local_rank if spec.get('world', 1) > 1 else int(spec.get('device_index', 0))
        torch.xpu.set_device(index)
        return torch.device('xpu', index)
    if backend == 'mps':
        return torch.device('mps')
    return torch.device('cpu')


def attention_implementation(device, requested):
    if requested and requested != 'auto':
        return requested
    if device.type == 'cuda':
        try:
            import flash_attn  # noqa: F401
            return 'flash_attention_2'
        except ImportError:
            pass
    return 'sdpa'


def lora_targets(model, requested):
    """'all-linear' or names; keep only modules this architecture actually has (never the output head)."""
    if requested in (None, 'all-linear') or requested == ['all-linear']:
        return 'all-linear'
    present = {name.rsplit('.', 1)[-1] for name, _ in model.named_modules()}
    chosen = [name for name in requested if name in present]
    if not chosen:
        raise ValueError('None of the requested LoRA target modules exist in this model: ' + ', '.join(requested))
    return chosen


def build_model(spec, device, *, training=True):
    import torch
    from transformers import AutoModelForCausalLM
    settings = spec['settings']
    method = settings['method']
    dtype = compute_dtype(settings['precision'])
    kwargs = {'local_files_only': True, 'trust_remote_code': False, 'use_safetensors': True,
              'attn_implementation': attention_implementation(device, settings.get('attention'))}
    if method == 'qlora':
        from transformers import BitsAndBytesConfig
        kwargs['quantization_config'] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype if dtype != torch.float32 else torch.bfloat16,
            bnb_4bit_quant_storage=torch.bfloat16)
        kwargs['dtype'] = dtype if dtype != torch.float32 else torch.bfloat16
        kwargs['device_map'] = {'': device.index if device.type == 'cuda' else str(device)}
    elif method == 'full':
        kwargs['dtype'] = torch.float32  # FP32 master weights; compute runs under autocast
    else:
        kwargs['dtype'] = dtype  # frozen base in compute precision; adapters stay FP32
    model = AutoModelForCausalLM.from_pretrained(spec['model_dir'], **kwargs)
    model.config.use_cache = False
    if method != 'qlora':
        model.to(device)
    if method in ('lora', 'qlora'):
        from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
        if method == 'qlora':
            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=settings['gradient_checkpointing'],
                                                    gradient_checkpointing_kwargs={'use_reentrant': False})
        lora = settings['lora']
        if spec.get('resume_dir') and (Path(spec['resume_dir']) / 'adapter_config.json').exists():
            model = PeftModel.from_pretrained(model, spec['resume_dir'], is_trainable=training)
        elif spec.get('init_adapter_dir'):
            # Start from an existing adapter (for example a merged federated round) with a fresh optimizer.
            model = PeftModel.from_pretrained(model, spec['init_adapter_dir'], is_trainable=training)
        else:
            torch.manual_seed(spec['seed'])
            model = get_peft_model(model, LoraConfig(r=lora['r'], lora_alpha=lora['alpha'], lora_dropout=lora.get('dropout', 0.0),
                target_modules=lora_targets(model, lora.get('target_modules')), bias='none', task_type='CAUSAL_LM',
                use_rslora=bool(lora.get('rslora')), use_dora=bool(lora.get('dora'))))
        for name, parameter in model.named_parameters():
            if parameter.requires_grad and parameter.dtype != torch.float32:
                parameter.data = parameter.data.float()  # FP32 adapters under 16-bit autocast
    if settings['gradient_checkpointing'] and training:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        if method != 'full' and hasattr(model, 'enable_input_require_grads'):
            model.enable_input_require_grads()
    model.train(training)
    return model


def _base_causal_lm(model):
    from peft import PeftModel
    return model.get_base_model() if isinstance(model, PeftModel) else model


def chunked_loss_supported(model):
    base = _base_causal_lm(model)
    config = base.config
    return (hasattr(base, 'get_decoder') and base.get_output_embeddings() is not None
            and not getattr(config, 'logit_scale', None) and getattr(config, 'model_type', '') not in {'cohere', 'cohere2', 'granite', 'granitemoe'})


def token_loss_sum(model, batch, *, chunked):
    """Sum of next-token cross entropy over labelled tokens (never materializes all FP32 logits when chunked)."""
    import torch
    import torch.nn.functional as F
    labels = batch['labels']
    inputs = {k: v for k, v in batch.items() if k != 'labels'}
    if not chunked:
        logits = model(**inputs, use_cache=False).logits[:, :-1].float()
        return F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels[:, 1:].reshape(-1), ignore_index=-100, reduction='sum')
    base = _base_causal_lm(model)
    decoder = base.get_decoder()
    hidden = decoder(**inputs, use_cache=False).last_hidden_state[:, :-1]
    head = base.get_output_embeddings()
    cap = getattr(base.config, 'final_logit_softcapping', None)
    targets = labels[:, 1:]
    hidden = hidden.reshape(-1, hidden.size(-1))
    targets = targets.reshape(-1)

    def piece(h, t):
        logits = head(h).float()
        if cap:
            logits = torch.tanh(logits / cap) * cap
        return F.cross_entropy(logits, t, ignore_index=-100, reduction='sum')

    total = hidden.new_zeros((), dtype=torch.float32)
    for start in range(0, hidden.size(0), LOSS_CHUNK_TOKENS):
        h, t = hidden[start:start + LOSS_CHUNK_TOKENS], targets[start:start + LOSS_CHUNK_TOKENS]
        if bool((t != -100).any()):
            total = total + torch.utils.checkpoint.checkpoint(piece, h, t, use_reentrant=False)
    return total


def _loss_model_class():
    import torch

    class LossModel(torch.nn.Module):
        """Runs the whole loss inside forward, so DDP and FSDP hooks see every parameter use."""

        def __init__(self, model, chunked):
            super().__init__()
            self.model, self.chunked = model, chunked

        def forward(self, **batch):
            return token_loss_sum(self.model, batch, chunked=self.chunked)

    return LossModel


def loss_model(model, chunked):
    return _loss_model_class()(model, chunked)


# ----------------------------------------------------------------------------- optimizer and schedule

def build_optimizer(model, settings, device):
    import torch
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            (no_decay if parameter.ndim < 2 or any(h in name.lower() for h in LAYER_NORM_HINTS) else decay).append(parameter)
    groups = [{'params': decay, 'weight_decay': settings['weight_decay']}, {'params': no_decay, 'weight_decay': 0.0}]
    groups = [g for g in groups if g['params']]
    betas = (settings.get('beta1', 0.9), settings.get('beta2', 0.999))
    if settings['optimizer'] == 'adamw_8bit':
        import bitsandbytes as bnb
        return bnb.optim.AdamW8bit(groups, lr=settings['learning_rate'], betas=betas, eps=settings.get('epsilon', 1e-8))
    fused = device.type == 'cuda'
    return torch.optim.AdamW(groups, lr=settings['learning_rate'], betas=betas, eps=settings.get('epsilon', 1e-8),
                             fused=fused, foreach=False if not fused else None)


def lr_factor(step, *, total, warmup, schedule, minimum=0.1):
    """Multiplier for the optimizer step about to happen (1-based)."""
    if warmup and step <= warmup:
        return step / warmup
    if schedule == 'constant':
        return 1.0
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    if schedule == 'linear':
        return minimum + (1 - minimum) * (1 - progress)
    return minimum + (1 - minimum) * 0.5 * (1 + math.cos(math.pi * progress))


# ----------------------------------------------------------------------------- checkpoints

def _flatten_optimizer(state):
    import torch
    tensors, meta = {}, {'param_groups': state.get('param_groups', []), 'scalars': {}}
    for fqn, values in state.get('state', {}).items():
        for key, value in values.items():
            name = f'{fqn}::{key}'
            if isinstance(value, torch.Tensor):
                tensors[name] = value.detach().to('cpu').contiguous()
            else:
                meta['scalars'][name] = value
    return tensors, meta


def _unflatten_optimizer(tensors, meta):
    state = {}
    for name, value in list(tensors.items()) + list(meta['scalars'].items()):
        fqn, key = name.rsplit('::', 1)
        state.setdefault(fqn, {})[key] = value
    return {'state': state, 'param_groups': meta['param_groups']}


def _strip(state):
    return {(k[len('model.'):] if k.startswith('model.') else k): v for k, v in state.items()}


def save_checkpoint(directory, *, wrapped, inner, optimizer, scaler, step, spec, metrics, rank, world):
    import torch
    from safetensors.torch import save_file
    from torch.distributed.checkpoint.state_dict import StateDictOptions, get_state_dict
    directory = Path(directory)
    method = spec['settings']['method']
    options = StateDictOptions(full_state_dict=True, cpu_offload=True, ignore_frozen_params=method != 'full')
    model_state, optimizer_state = get_state_dict(wrapped, optimizer, options=options)
    if rank != 0:
        return None
    directory.mkdir(parents=True, exist_ok=True)
    state = _strip(model_state)
    if method == 'full':
        inner.save_pretrained(str(directory), state_dict=state, safe_serialization=True, max_shard_size='4GB')
    else:
        inner.save_pretrained(str(directory), state_dict=state, safe_serialization=True)
    tensors, meta = _flatten_optimizer(optimizer_state)
    rng = {'torch': torch.get_rng_state()}
    if torch.cuda.is_available() and _device_type(inner) == 'cuda':
        rng['cuda'] = torch.cuda.get_rng_state()
    save_file({**{f'optimizer::{k}': v for k, v in tensors.items()}, **{f'rng::{k}': v for k, v in rng.items()}},
              str(directory / 'trainer_state.safetensors'))
    (directory / 'trainer_state.json').write_text(json.dumps({
        'step': step, 'optimizer': meta, 'scaler_scale': float(scaler.get_scale()) if scaler is not None and scaler.is_enabled() else None,
        'metrics': metrics, 'world': world, 'method': method}, default=float))
    return directory


def load_checkpoint(directory, *, wrapped, inner, optimizer, scaler):
    import torch
    from safetensors.torch import load_file
    from torch.distributed.checkpoint.state_dict import StateDictOptions, set_state_dict
    directory = Path(directory)
    state = json.loads((directory / 'trainer_state.json').read_text())
    tensors = load_file(str(directory / 'trainer_state.safetensors'))
    optimizer_tensors = {k[len('optimizer::'):]: v for k, v in tensors.items() if k.startswith('optimizer::')}
    optimizer_state = _unflatten_optimizer(optimizer_tensors, state['optimizer'])
    method = state['method']
    # Weights were loaded from the checkpoint directory itself; restore the optimizer moments.
    set_state_dict(wrapped, optimizer, model_state_dict={}, optim_state_dict=optimizer_state,
                   options=StateDictOptions(full_state_dict=True, strict=False, ignore_frozen_params=method != 'full'))
    if 'rng::torch' in tensors:
        torch.set_rng_state(tensors['rng::torch'])
    if 'rng::cuda' in tensors and torch.cuda.is_available() and _device_type(inner) == 'cuda':
        torch.cuda.set_rng_state(tensors['rng::cuda'])
    if scaler is not None and state.get('scaler_scale'):
        scaler.update(state['scaler_scale'])
    return state


def _device_type(model):
    return next(model.parameters()).device.type


# ----------------------------------------------------------------------------- distributed

def setup_distributed(spec):
    world = int(os.environ.get('WORLD_SIZE', '1'))
    rank = int(os.environ.get('RANK', '0'))
    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    if world > 1:
        import torch.distributed as dist
        backend = {'cuda': 'nccl', 'rocm': 'nccl', 'xpu': 'xccl'}.get(spec['backend'], 'gloo')
        dist.init_process_group(backend=backend)
    return world, rank, local_rank


def wrap_distributed(model, inner, spec, device, world):
    if world == 1:
        return model
    import torch
    strategy = spec['settings']['strategy']
    if strategy == 'ddp':
        from torch.nn.parallel import DistributedDataParallel
        return DistributedDataParallel(model, device_ids=[device.index] if device.type in ('cuda', 'xpu') else None,
                                       find_unused_parameters=False, static_graph=bool(spec['settings']['gradient_checkpointing']))
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
    precision = spec['settings']['precision']
    policy = MixedPrecisionPolicy(param_dtype=compute_dtype(precision) if precision != 'fp32' else None,
                                  reduce_dtype=torch.float32)
    base = _base_causal_lm(inner)
    names = set(getattr(base, '_no_split_modules', None) or [])
    layers = [m for m in model.modules() if type(m).__name__ in names]
    if not layers:
        raise ValueError('This architecture does not name its decoder layers, so it cannot be sharded. Use ddp.')
    for layer in layers:
        fully_shard(layer, mp_policy=policy)
    fully_shard(model, mp_policy=policy)
    return model


def all_reduce_sum(value, world, device):
    if world == 1:
        return value
    import torch
    import torch.distributed as dist
    tensor = torch.tensor([float(value)], device=device if device.type != 'mps' else 'cpu')
    dist.all_reduce(tensor)
    return tensor.item()


# ----------------------------------------------------------------------------- loop

_MPS_PEAK = [0]


def sample_memory(device):
    """MPS has no peak counter: sample the driver's allocation at the high points of a step (after forward, after backward)."""
    import torch
    if device.type == 'mps':
        _MPS_PEAK[0] = max(_MPS_PEAK[0], torch.mps.driver_allocated_memory())


def memory_stats(device):
    import torch
    if device.type == 'cuda':
        return {'peak_allocated_bytes': torch.cuda.max_memory_allocated(device), 'peak_reserved_bytes': torch.cuda.max_memory_reserved(device)}
    if device.type == 'mps':
        sample_memory(device)
        peak, _MPS_PEAK[0] = _MPS_PEAK[0], 0
        return {'peak_allocated_bytes': peak, 'peak_reserved_bytes': None, 'peak_source': 'sampled after forward and backward'}
    return {'peak_allocated_bytes': None, 'peak_reserved_bytes': None}


def validation_loss(model, rows, spec, device, pad_id, *, autocast):
    import torch
    if not rows:
        return None
    sequence = spec['settings']['sequence_length']
    items = [{'input_ids': r['token_ids'][:sequence], 'labels': [-100] + r['labels'][1:sequence],
              'position_ids': list(range(min(len(r['token_ids']), sequence))), 'examples': 1} for r in rows]
    items.sort(key=lambda item: len(item['input_ids']))
    total = tokens = 0.0
    model.eval()
    micro = max(1, spec['settings']['micro_batch_size'])
    with torch.no_grad():
        for start in range(0, len(items), micro):
            chunk = items[start:start + micro]
            batch = collate(chunk, pad_id, device)
            with autocast():
                total += model(**batch).item()
            tokens += sum(sum(1 for label in item['labels'] if label != -100) for item in chunk)
    model.train()
    return total / max(1.0, tokens)


def train(spec):
    import torch
    events = Events(int(os.environ.get('RANK', '0')))
    world, rank, local_rank = setup_distributed(spec)
    events.rank = rank
    spec['world'] = world
    settings = spec['settings']
    device = resolve_device(spec, local_rank)
    torch.manual_seed(spec['seed'])
    random.seed(spec['seed'])
    resume = spec.get('resume_dir')
    if resume and settings['method'] == 'full':
        spec = {**spec, 'model_dir': resume}  # resume full fine-tuning from the checkpoint's weights
    inner = build_model(spec, device)
    trainable = [p for p in inner.parameters() if p.requires_grad]
    if not trainable:
        raise ValueError('No trainable parameters.')
    chunked = bool(settings.get('chunked_loss', True)) and chunked_loss_supported(inner)
    total_parameters = sum(p.numel() for p in inner.parameters())
    trainable_parameters = sum(p.numel() for p in trainable)
    model = wrap_distributed(loss_model(inner, chunked), inner, spec, device, world)
    optimizer = build_optimizer(model, settings, device)
    precision = settings['precision']
    amp_dtype = compute_dtype(precision)
    use_amp = precision != 'fp32' and not (world > 1 and settings['strategy'] == 'fsdp')
    scaler = torch.amp.GradScaler(device.type, enabled=precision == 'fp16' and device.type in ('cuda', 'xpu'))

    def autocast():
        if not use_amp:
            return contextlib.nullcontext()
        return torch.autocast(device_type=device.type, dtype=amp_dtype)

    start_step = 0
    if resume:
        state = load_checkpoint(resume, wrapped=model, inner=inner, optimizer=optimizer, scaler=scaler)
        start_step = state['step']
        if start_step != spec['start_step']:
            raise ValueError('Checkpoint step does not match the committed cursor.')
    rows = load_rows(spec['train_path'])
    validation = load_rows(spec['validation_path']) if spec.get('validation_path') else []
    pad_id = spec.get('pad_token_id')
    pad_id = 0 if pad_id is None else pad_id
    batches = MicroBatches(rows, seed=spec['seed'], sequence=settings['sequence_length'], packing=settings['packing'],
                           micro_batch=settings['micro_batch_size'])
    accumulation = settings['gradient_accumulation_steps']
    total_steps = spec['total_steps']
    every = spec['checkpoint_every']
    events.emit('started', step=start_step, world=world, device=str(device), chunked_loss=chunked,
                micro_batches_per_epoch=batches.per_epoch, trainable_parameters=trainable_parameters,
                total_parameters=total_parameters)
    baseline = validation_loss(model, validation, spec, device, pad_id, autocast=autocast) if validation and start_step == 0 else None
    if baseline is not None:
        events.emit('validation', step=0, validation_loss=baseline)
    window_tokens, window_seconds = 0, 0.0
    for step in range(start_step + 1, total_steps + 1):
        started = time.perf_counter()
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        factor = lr_factor(step, total=total_steps, warmup=settings['warmup_steps'], schedule=settings['scheduler'])
        for group in optimizer.param_groups:
            group['lr'] = settings['learning_rate'] * factor
        indices = [((step - 1) * accumulation + a) * world + rank for a in range(accumulation)]
        micro = [batches.get(i) for i in indices]
        local_tokens = sum(batches.tokens(items) for items, _ in micro)
        step_tokens = all_reduce_sum(local_tokens, world, device)
        if step_tokens <= 0:
            raise ValueError('This step has no labelled tokens; check the dataset labels.')
        loss_sum = 0.0
        for position, (items, epoch) in enumerate(micro):
            batch = collate(items, pad_id, device)
            sync = position == accumulation - 1 or world == 1 or settings['strategy'] != 'ddp'
            context = contextlib.nullcontext() if sync else model.no_sync()
            with context:
                with autocast():
                    loss = model(**batch)
                sample_memory(device)
                # Exact token-weighted average over the whole effective batch on every device.
                scaled = loss * (world / step_tokens)
                scaler.scale(scaled).backward()
                sample_memory(device)
            loss_sum += loss.item()
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], settings['max_grad_norm'])
        grad_norm = float(grad_norm.full_tensor() if hasattr(grad_norm, 'full_tensor') else grad_norm)
        if not math.isfinite(grad_norm) and not scaler.is_enabled():
            raise ValueError(f'Gradients became non-finite at step {step}. Lower the learning rate or use bf16.')
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        elif device.type == 'mps':
            torch.mps.synchronize()
        elapsed = time.perf_counter() - started
        loss_value = all_reduce_sum(loss_sum, world, device) / step_tokens
        if not math.isfinite(loss_value):
            raise ValueError(f'Training loss became non-finite at step {step}.')
        window_tokens += step_tokens
        window_seconds += elapsed
        metrics = {'step': step, 'loss': loss_value, 'learning_rate': settings['learning_rate'] * factor,
                   'gradient_norm': grad_norm, 'training_pairs': int(step_tokens), 'engine_wall_seconds': elapsed,
                   'tokens_per_second': step_tokens / elapsed if elapsed else None, 'epoch': micro[-1][1],
                   'gpu_backend': spec['backend'], 'devices': world, **memory_stats(device)}
        events.emit('step', **metrics)
        if step % every == 0 or step == total_steps:
            value = validation_loss(model, validation, spec, device, pad_id, autocast=autocast) if validation else None
            metrics = {**metrics, 'validation_loss': value, 'validation_loss_before_training': spec.get('baseline_validation_loss', baseline),
                       'window_tokens_per_second': window_tokens / window_seconds if window_seconds else None}
            path = Path(spec['output_dir']) / f'step-{step:07d}'
            save_checkpoint(path, wrapped=model, inner=inner, optimizer=optimizer, scaler=scaler, step=step, spec=spec,
                            metrics=metrics, rank=rank, world=world)
            if world > 1:
                import torch.distributed as dist
                dist.barrier()
            events.emit('checkpoint', step=step, path=str(path), metrics=metrics)
            window_tokens, window_seconds = 0, 0.0
    events.emit('finished', step=total_steps)
    if world > 1:
        import torch.distributed as dist
        dist.destroy_process_group()


# ----------------------------------------------------------------------------- export

def export(spec):
    """Write a standalone Hugging Face model: LoRA adapters are merged into a 16-bit copy of the base."""
    import shutil
    import torch
    from transformers import AutoModelForCausalLM
    source = Path(spec['checkpoint_dir'])
    output = Path(spec['output_dir'])
    output.mkdir(parents=True, exist_ok=True)
    dtype = compute_dtype(spec.get('export_precision', 'bf16'))
    if (source / 'adapter_config.json').exists():
        from peft import PeftModel
        base = AutoModelForCausalLM.from_pretrained(spec['model_dir'], dtype=dtype, local_files_only=True, trust_remote_code=False,
                                                    use_safetensors=True)
        model = PeftModel.from_pretrained(base, str(source)).merge_and_unload()
    else:
        model = AutoModelForCausalLM.from_pretrained(str(source), dtype=dtype, local_files_only=True, trust_remote_code=False,
                                                     use_safetensors=True)
    model.config.use_cache = True
    model.save_pretrained(str(output), safe_serialization=True, max_shard_size='4GB')
    for name in spec.get('copy_files', []):
        if (Path(spec['model_dir']) / name).exists() and not (output / name).exists():
            shutil.copyfile(Path(spec['model_dir']) / name, output / name)
    Events(0).emit('exported', path=str(output), files=sorted(p.name for p in output.iterdir()))


def main(argv):
    spec = json.loads(Path(argv[1]).read_text())
    try:
        if spec.get('mode') == 'export':
            export(spec)
        else:
            train(spec)
    except Exception as exc:  # noqa: BLE001 - reported to the parent as a structured failure
        message = str(exc) or type(exc).__name__
        if 'out of memory' in message.lower() or type(exc).__name__ == 'OutOfMemoryError':
            message = ('The device ran out of memory. Turn on gradient checkpointing, lower the micro batch or sequence length, '
                       'or use LoRA/QLoRA. Detail: ' + message[:300])
        Events(int(os.environ.get('RANK', '0'))).emit('failed', message=message[:2000], kind=type(exc).__name__)
        raise


if __name__ == '__main__':
    main(sys.argv)
