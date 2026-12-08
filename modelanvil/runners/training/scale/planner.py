"""Exact-shape memory planning for training any decoder-only Hugging Face model.

Given a model's ``config.json``, a device and a set of training settings, ``estimate``
returns peak memory per device, itemized. ``fit`` searches settings (method, precision,
micro batch, gradient checkpointing, chunked loss, sharding) for the fastest plan that
fits, so a run is refused or reshaped *before* it runs out of memory.

Pure arithmetic: no tensor framework, no network, no database.

The accounting follows the usual mixed-precision training budget:

- weights: frozen base in 16-bit (or 4-bit NF4 for QLoRA linear layers), plus an FP32
  master copy for every trainable parameter;
- gradients: FP32 per trainable parameter;
- optimizer: AdamW keeps two FP32 moments (8 bytes), 8-bit AdamW keeps two bytes;
- activations: the tensors each decoder layer saves for backward, per token, with
  memory-efficient attention; gradient checkpointing keeps one layer input per layer
  and recomputes one layer at a time;
- logits: next-token loss upcasts logits to FP32 and keeps their gradient, so a large
  vocabulary costs ``tokens x vocab x 10`` bytes unless the loss is computed in chunks;
- sharding (FSDP) splits weights, gradients and optimizer state across devices and
  gathers one layer at a time; data parallel (DDP) replicates everything and adds
  gradient buckets.

These are planning numbers, typically within 10-20% of measured peaks. Launch still
observes live device headroom.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict

GIB = 1024 ** 3
BACKENDS = ('cuda', 'rocm', 'xpu', 'mps', 'cpu')
METHODS = ('full', 'lora', 'qlora')
PRECISIONS = ('bf16', 'fp16', 'fp32')
OPTIMIZERS = ('adamw', 'adamw_8bit')
STRATEGIES = ('single', 'ddp', 'fsdp')
ALL_LINEAR = ('q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj')
ATTENTION = ('q_proj', 'k_proj', 'v_proj', 'o_proj')
# Share of device memory a plan may use: leaves room for the allocator cache,
# fragmentation and (on unified memory) the operating system and other apps.
USABLE_FRACTION = {'cuda': 0.92, 'rocm': 0.9, 'xpu': 0.85, 'mps': 0.72, 'cpu': 0.6}
CONTEXT_BYTES = {'cuda': 0.6 * GIB, 'rocm': 0.7 * GIB, 'xpu': 0.7 * GIB, 'mps': 0.4 * GIB, 'cpu': 0.3 * GIB}
FRAGMENTATION = 1.08
LOSS_CHUNK_TOKENS = 1024
# 4-bit NormalFloat with double-quantized absmax: 4 bits + ~0.127 bits of scales per weight.
NF4_BYTES = 0.5 + 0.127 / 8
MAX_SEQUENCE = 131_072


@dataclass(frozen=True)
class Shape:
    """The parts of a decoder config that decide parameter count and activation size."""
    layers: int
    hidden: int
    intermediate: int
    heads: int
    kv_heads: int
    head_dim: int
    vocab: int
    tied: bool
    gated: bool = True
    experts: int = 1
    active_experts: int = 1
    expert_intermediate: int = 0
    shared_intermediate: int = 0
    attention_bias: bool = False
    max_positions: int = 4096
    model_type: str = 'llama'

    @property
    def q_width(self):
        return self.heads * self.head_dim

    @property
    def kv_width(self):
        return self.kv_heads * self.head_dim


def _int(config, *names, default=None):
    for name in names:
        value = config.get(name)
        if type(value) is int and value > 0:
            return value
    return default


def shape_from_config(config):
    """Read a Hugging Face ``config.json`` (multimodal configs use their ``text_config``)."""
    if not isinstance(config, dict):
        raise ValueError('Model configuration must be a JSON object.')
    if isinstance(config.get('text_config'), dict) and not config.get('num_hidden_layers'):
        config = {**config['text_config'], 'tie_word_embeddings': config.get('tie_word_embeddings', config['text_config'].get('tie_word_embeddings'))}
    layers = _int(config, 'num_hidden_layers', 'n_layer', 'num_layers')
    hidden = _int(config, 'hidden_size', 'n_embd', 'd_model')
    heads = _int(config, 'num_attention_heads', 'n_head')
    vocab = _int(config, 'vocab_size')
    if not all((layers, hidden, heads, vocab)):
        raise ValueError('Model configuration is missing layer count, hidden size, attention heads or vocabulary size.')
    model_type = str(config.get('model_type') or 'llama')
    experts = _int(config, 'num_local_experts', 'num_experts', 'n_routed_experts', default=1)
    active = _int(config, 'num_experts_per_tok', 'num_experts_per_token', 'moe_topk', default=1) if experts > 1 else 1
    intermediate = _int(config, 'intermediate_size', 'n_inner', 'ffn_dim', default=4 * hidden)
    expert_intermediate = _int(config, 'moe_intermediate_size', 'expert_intermediate_size', default=intermediate) if experts > 1 else 0
    shared = _int(config, 'shared_expert_intermediate_size', default=0) if experts > 1 else 0
    # GPT-2/GPT-NeoX/Phi-2 style MLPs have two matrices; Llama-family MLPs are gated (three).
    gated = model_type not in {'gpt2', 'gpt_neox', 'phi', 'gpt_bigcode', 'opt', 'falcon', 'bloom', 'gptj', 'starcoder2'}
    return Shape(layers=layers, hidden=hidden, intermediate=intermediate, heads=heads,
                 kv_heads=_int(config, 'num_key_value_heads', 'n_head_kv', 'num_kv_heads', default=heads),
                 head_dim=_int(config, 'head_dim', default=hidden // heads), vocab=vocab,
                 tied=bool(config.get('tie_word_embeddings', model_type in {'gemma', 'gemma2', 'gemma3_text'})),
                 gated=gated, experts=experts, active_experts=active, expert_intermediate=expert_intermediate,
                 shared_intermediate=shared, attention_bias=bool(config.get('attention_bias') or model_type in {'qwen2', 'qwen2_moe'}),
                 max_positions=_int(config, 'max_position_embeddings', 'n_positions', 'seq_length', default=4096),
                 model_type=model_type)


def _mlp_parameters(shape, width):
    return (3 if shape.gated else 2) * shape.hidden * width


def linear_widths(shape):
    """(in, out) of each adaptable projection, per layer. MoE experts count once per expert."""
    widths = {'q_proj': (shape.hidden, shape.q_width), 'k_proj': (shape.hidden, shape.kv_width),
              'v_proj': (shape.hidden, shape.kv_width), 'o_proj': (shape.q_width, shape.hidden)}
    width = shape.expert_intermediate if shape.experts > 1 else shape.intermediate
    copies = shape.experts if shape.experts > 1 else 1
    widths['up_proj'] = (shape.hidden, width, copies)
    widths['down_proj'] = (width, shape.hidden, copies)
    if shape.gated:
        widths['gate_proj'] = (shape.hidden, width, copies)
    return widths


def parameter_counts(shape):
    """Total, active-per-token and per-group parameter counts."""
    attention = shape.hidden * shape.q_width * 2 + shape.hidden * shape.kv_width * 2
    if shape.attention_bias:
        attention += shape.q_width + 2 * shape.kv_width
    if shape.experts > 1:
        mlp = shape.experts * _mlp_parameters(shape, shape.expert_intermediate) + shape.hidden * shape.experts
        mlp += _mlp_parameters(shape, shape.shared_intermediate) if shape.shared_intermediate else 0
        active_mlp = shape.active_experts * _mlp_parameters(shape, shape.expert_intermediate) + (
            _mlp_parameters(shape, shape.shared_intermediate) if shape.shared_intermediate else 0)
    else:
        mlp = active_mlp = _mlp_parameters(shape, shape.intermediate)
    norms = 2 * shape.hidden
    layer = attention + mlp + norms
    embedding = shape.vocab * shape.hidden
    head = 0 if shape.tied else embedding
    linear = shape.layers * (attention + mlp)
    total = shape.layers * layer + embedding + head + shape.hidden
    active = shape.layers * (attention + active_mlp + norms) + embedding + head + shape.hidden
    return {'total': total, 'active': active, 'linear': linear, 'embedding': embedding, 'head': head,
            'per_layer': layer, 'other': total - linear}


def adapter_parameters(shape, rank, targets=ALL_LINEAR):
    count = 0
    for name, value in linear_widths(shape).items():
        if name in targets:
            fan_in, fan_out, *copies = value
            count += rank * (fan_in + fan_out) * (copies[0] if copies else 1)
    return shape.layers * count


@dataclass(frozen=True)
class Settings:
    method: str = 'lora'
    precision: str = 'bf16'
    micro_batch: int = 1
    sequence: int = 2048
    gradient_checkpointing: bool = True
    optimizer: str = 'adamw'
    rank: int = 16
    targets: tuple = ALL_LINEAR
    chunked_loss: bool = True
    strategy: str = 'single'
    devices: int = 1
    lora_dropout: float = 0.0

    def validate(self):
        if self.method not in METHODS:
            raise ValueError('Method must be full, lora or qlora.')
        if self.precision not in PRECISIONS:
            raise ValueError('Precision must be bf16, fp16 or fp32.')
        if self.optimizer not in OPTIMIZERS:
            raise ValueError('Optimizer must be adamw or adamw_8bit.')
        if self.strategy not in STRATEGIES:
            raise ValueError('Strategy must be single, ddp or fsdp.')
        if type(self.devices) is not int or not 1 <= self.devices <= 64 or (self.strategy == 'single') != (self.devices == 1):
            raise ValueError('Use one device for single-device training and 2-64 devices for ddp or fsdp.')
        if type(self.micro_batch) is not int or not 1 <= self.micro_batch <= 1024:
            raise ValueError('Micro batch must be 1-1024 rows.')
        if type(self.sequence) is not int or not 16 <= self.sequence <= MAX_SEQUENCE:
            raise ValueError(f'Sequence length must be 16-{MAX_SEQUENCE} tokens.')
        if self.method != 'full' and (type(self.rank) is not int or not 1 <= self.rank <= 1024 or not self.targets):
            raise ValueError('LoRA needs a rank of 1-1024 and at least one target module.')
        return self


def activation_bytes_per_token_layer(shape, settings, backend):
    """Saved-for-backward tensors of one decoder layer for one token, in bytes."""
    element = 4 if settings.precision == 'fp32' else 2
    width = shape.expert_intermediate * shape.active_experts + shape.shared_intermediate if shape.experts > 1 else shape.intermediate
    # Norm inputs/outputs and residuals (5H), q/k/v before and after RoPE plus attention output (4Q + 3KV),
    # MLP: up, gate, activation and product (4I gated; 2I plain).
    elements = 5 * shape.hidden + 4 * shape.q_width + 3 * shape.kv_width + (4 if shape.gated else 2) * width
    if settings.method != 'full' and settings.lora_dropout > 0:
        elements += len(settings.targets) * shape.hidden  # dropout keeps a masked copy of each adapted input
    bytes_ = elements * element
    if backend == 'mps':
        bytes_ += shape.heads * 2 * min(settings.sequence, 4096) // 8  # math attention fallback keeps partial scores
    return bytes_


def estimate(config_or_shape, settings: Settings, backend='cuda'):
    """Peak bytes per device for ``settings``, itemized."""
    if backend not in BACKENDS:
        raise ValueError(f'Device must be one of: {", ".join(BACKENDS)}.')
    settings.validate()
    shape = config_or_shape if isinstance(config_or_shape, Shape) else shape_from_config(config_or_shape)
    counts = parameter_counts(shape)
    total = counts['total']
    shards = settings.devices if settings.strategy == 'fsdp' else 1
    weight_element = 4 if settings.precision == 'fp32' else 2
    if settings.method == 'full':
        trainable = total
        # FP32 master weights (bf16/fp16 compute uses autocast), FP32 gradients.
        weights = total * 4
        gradients = total * 4
    else:
        trainable = adapter_parameters(shape, settings.rank, settings.targets)
        if settings.method == 'qlora':
            frozen = counts['linear'] * NF4_BYTES + counts['other'] * 2
        else:
            frozen = total * weight_element
        weights = frozen + trainable * 4
        gradients = trainable * 4
    optimizer = trainable * (8 if settings.optimizer == 'adamw' else 2)
    gathered = 0
    if shards > 1:
        weights, gradients, optimizer = weights / shards, gradients / shards, optimizer / shards
        # FSDP gathers one layer's parameters (and its gradients during backward) at a time, with prefetch of the next.
        gathered = 2 * counts['per_layer'] * (4 if settings.method == 'full' else weight_element) * 2
    buckets = 0
    if settings.strategy == 'ddp':
        buckets = min(trainable * 4, 2 * 25 * 1024 ** 2 * 2)  # two 25 MB gradient buckets in flight, x2 for copies
    tokens = settings.micro_batch * settings.sequence
    per_layer = activation_bytes_per_token_layer(shape, settings, backend)
    element = 4 if settings.precision == 'fp32' else 2
    if settings.gradient_checkpointing:
        activations = tokens * (shape.layers * shape.hidden * element + per_layer)
    else:
        activations = tokens * shape.layers * per_layer
    loss_tokens = min(tokens, LOSS_CHUNK_TOKENS) if settings.chunked_loss else tokens
    logits = loss_tokens * shape.vocab * 10 + tokens * shape.hidden * 4
    context = CONTEXT_BYTES[backend] + (0.3 * GIB if settings.method == 'qlora' else 0)
    parts = {'weights': weights + gathered, 'gradients': gradients + buckets, 'optimizer': optimizer,
             'activations': (activations + logits) * FRAGMENTATION, 'overhead': context}
    return {'total_bytes': int(sum(parts.values())), 'parts': {k: int(v) for k, v in parts.items()},
            'trainable_parameters': int(trainable), 'total_parameters': int(total),
            'active_parameters': int(counts['active']), 'tokens_per_micro_batch': tokens,
            'per_device': True, 'devices': settings.devices, 'strategy': settings.strategy}


def usable_bytes(memory_bytes, backend):
    return int(memory_bytes * USABLE_FRACTION[backend])


def tokens_per_second(shape, settings, backend, devices=1):
    """Rough sustained training throughput, for time estimates only."""
    counts = parameter_counts(shape)
    flops_per_token = (6 if settings.method == 'full' else 4) * counts['active'] * (1.33 if settings.gradient_checkpointing else 1)
    flops_per_token += 12 * shape.layers * shape.hidden * settings.sequence  # attention scores
    sustained = {'cuda': 60e12, 'rocm': 40e12, 'xpu': 20e12, 'mps': 7e12, 'cpu': 0.3e12}[backend]
    if settings.method == 'qlora':
        sustained *= 0.75  # dequantizing the 4-bit base on every matmul
    scaling = 1 if devices == 1 else devices * (0.9 if settings.strategy == 'ddp' else 0.8)
    return sustained * scaling / flops_per_token


def fit(config, *, backend, memory_bytes, devices=1, sequence=2048, effective_batch=16, prefer=None,
        allow_qlora=None, rank=16, targets=ALL_LINEAR, optimizer=None, precision=None):
    """The fastest plan that fits ``memory_bytes`` per device, or the smallest one with a warning.

    Order of preference: the requested (or cheapest-quality-loss) method first, then bigger
    micro batches, no recomputation, and only then sharding or 4-bit weights.
    """
    shape = config if isinstance(config, Shape) else shape_from_config(config)
    if backend not in BACKENDS:
        raise ValueError(f'Device must be one of: {", ".join(BACKENDS)}.')
    if type(memory_bytes) is not int or memory_bytes <= 0:
        raise ValueError('Device memory must be a positive number of bytes.')
    usable = usable_bytes(memory_bytes, backend)
    sequence = max(16, min(int(sequence), MAX_SEQUENCE, max(shape.max_positions, 16)))
    if precision is None:
        precision = 'bf16' if backend in ('cuda', 'rocm', 'xpu', 'mps') else 'fp32'
    if allow_qlora is None:
        allow_qlora = backend in ('cuda', 'rocm')  # bitsandbytes 4-bit kernels; Apple uses the MLX runtime instead
    methods = [prefer] if prefer else ['full', 'lora', 'qlora']
    if prefer == 'full':
        methods += ['lora', 'qlora']
    elif prefer == 'lora':
        methods += ['qlora']
    methods = [m for m in dict.fromkeys(methods) if m in METHODS and (m != 'qlora' or allow_qlora)]
    strategies = [('single', 1)] if devices == 1 else [('ddp', devices), ('fsdp', devices)]
    tried = []
    optimizers = [optimizer] if optimizer else (['adamw', 'adamw_8bit'] if backend in ('cuda', 'rocm') else ['adamw'])
    for method in methods:
        fitting = []
        for strategy, count in strategies:
            for opt in optimizers:
                for checkpointing in (False, True):
                    micro = 1
                    while micro <= effective_batch:
                        settings = Settings(method=method, precision=precision, micro_batch=micro, sequence=sequence,
                                            gradient_checkpointing=checkpointing, optimizer=opt, rank=rank, targets=tuple(targets),
                                            chunked_loss=True, strategy=strategy, devices=count)
                        result = estimate(shape, settings, backend)
                        tried.append((settings, result))
                        if result['total_bytes'] > usable * 0.9:
                            break
                        fitting.append((_speed(settings), settings, result))
                        micro *= 2
        if fitting:
            _, settings, result = max(fitting, key=lambda item: item[0])
            return _plan(shape, settings, result, usable, memory_bytes, backend, effective_batch, fitted=True)
    # Nothing fits: report the leanest attempt so people see by how much.
    leanest = min(tried, key=lambda item: item[1]['total_bytes'])
    return _plan(shape, leanest[0], leanest[1], usable, memory_bytes, backend, effective_batch, fitted=False)


def _speed(settings):
    """Relative step speed: bigger micro batches use the device better; recomputation and 8-bit states cost time."""
    utilization = min(1.0, settings.micro_batch * settings.sequence / 8192) ** 0.5
    return (utilization / (1.33 if settings.gradient_checkpointing else 1.0) * (0.97 if settings.optimizer == 'adamw_8bit' else 1.0)
            * (0.9 if settings.strategy == 'fsdp' else 1.0))


def _plan(shape, settings, result, usable, memory_bytes, backend, effective_batch, *, fitted):
    accumulation = max(1, math.ceil(effective_batch / (settings.micro_batch * settings.devices)))
    status = ('fits' if result['total_bytes'] <= usable * 0.85 else 'tight') if fitted and result['total_bytes'] <= usable else 'too_large'
    return {'settings': {**asdict(settings), 'targets': list(settings.targets), 'gradient_accumulation_steps': accumulation,
                         'effective_batch_size': settings.micro_batch * settings.devices * accumulation},
            'memory': {**result, 'fit': {'usable_bytes': usable, 'device_bytes': memory_bytes,
                                         'headroom_bytes': usable - result['total_bytes'], 'status': status}},
            'tokens_per_second': round(tokens_per_second(shape, settings, backend, settings.devices)),
            'shape': {**asdict(shape)}}


_RUNTIME_NAMES = {'micro_batch': 'micro_batch_size', 'sequence': 'sequence_length', 'method': 'method'}


def _runtime_names(change):
    """Planner field names as the runtime's hyperparameters.training names (method maps to a recipe)."""
    return {_RUNTIME_NAMES.get(key, key): value for key, value in change.items()}


def check(config, settings: Settings, *, backend, memory_bytes):
    """Refuse settings that would run out of memory, with the closest fitting change as advice."""
    result = estimate(config, settings, backend)
    usable = usable_bytes(memory_bytes, backend)
    status = 'fits' if result['total_bytes'] <= usable * 0.85 else 'tight' if result['total_bytes'] <= usable else 'too_large'
    advice = []
    if status == 'too_large':
        # Apply the cheapest changes one after another until the plan fits; report the steps taken.
        shape = config if isinstance(config, Shape) else shape_from_config(config)
        steps = [('save memory by recomputing (gradient checkpointing)', {'gradient_checkpointing': True}),
                 ('compute the loss in chunks', {'chunked_loss': True})]
        steps += [('use 8-bit AdamW', {'optimizer': 'adamw_8bit'})] if backend in ('cuda', 'rocm') else []
        micro = settings.micro_batch
        while micro > 1:
            micro //= 2
            steps.append((f'lower examples per pass to {micro}', {'micro_batch': micro}))
        steps += [('train a LoRA adapter instead', {'method': 'lora'})] if settings.method == 'full' else []
        steps += [('load the base in 4-bit (QLoRA)', {'method': 'qlora'})] if backend in ('cuda', 'rocm') and settings.method != 'qlora' else []
        sequence = settings.sequence
        while sequence > 512:
            sequence //= 2
            steps.append((f'shorten sequences to {sequence} tokens', {'sequence': sequence}))
        current = settings
        for label, change in steps:
            candidate = Settings(**{**asdict(current), **change})
            if candidate == current:
                continue
            current = candidate
            value = estimate(shape, current, backend)['total_bytes']
            advice.append({'change': label, 'total_bytes': value, 'settings': _runtime_names(change)})
            if value <= usable * 0.9:
                break
        else:
            advice = []
    return {**result, 'fit': {'usable_bytes': usable, 'device_bytes': memory_bytes, 'headroom_bytes': usable - result['total_bytes'],
                              'status': status}, 'advice': advice}
