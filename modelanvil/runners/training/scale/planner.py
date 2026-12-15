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

Hybrid and sparse stacks are covered too. ``Shape`` can describe a mix of dense,
sparse and linear-attention layers, so the parameter count and the inference cache
follow Qwen4 (Gated DeltaNet + Qwen Sparse Attention, gated residual lanes, a
per-layer n-gram table, an MTP head) and DeepSeek-V4.1 (a causal encoder-decoder
that shares the decoder's global KV, CSA2 with MLA latents in an FP4 cache,
sliding windows and Engram conditional memory). ``kv_cache`` itemizes that cache
instead of folding it into training activations.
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
    # Looped (recurrent-depth) transformers such as the reported Astra design: one
    # stack of `layers` applied `loops` times. Weights count once; compute and cache per loop.
    loops: int = 1
    # Hybrid attention stacks, bottom-up: Qwen4 alternates Gated DeltaNet (fixed-size
    # state) with Qwen Sparse Attention; DeepSeek-V4.1 uses CSA2 plus sliding windows.
    linear_layers: int = 0
    sparse_layers: int = 0
    sparse_budget: int = 0
    sliding_window: int = 0
    linear_heads: int = 0
    linear_key_heads: int = 0
    linear_head_dim: int = 0
    indexer_heads: int = 0
    indexer_head_dim: int = 0
    indexer_block: int = 0
    attention_gate: bool = False
    # Residual stream and sparse embedding tables (gated residual, n-gram/PLE, Engram, MTP).
    residual_branches: int = 1
    residual_rank: int = 0
    ngram_rows: int = 0
    ngram_dim: int = 0
    ngram_lookups: int = 0
    engram_parameters: int = 0
    mtp_parameters: int = 0
    # Cache layout: CED shares the decoder's global KV with the encoder, MLA stores a
    # latent per token, and FP4 halves (quarters) the element size.
    encoder_layers: int = 0
    kv_shared_layers: int = 0
    kv_lora_rank: int = 0
    qk_rope_dim: int = 0
    kv_element_bytes: float = 2.0

    @property
    def q_width(self):
        return self.heads * self.head_dim

    @property
    def kv_width(self):
        return self.kv_heads * self.head_dim

    @property
    def cache_width(self):
        """Elements cached per token by one full-attention layer."""
        if self.kv_lora_rank:
            return self.kv_lora_rank + self.qk_rope_dim
        return 2 * self.kv_width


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
    if experts > 1 and not shared:
        shared = _int(config, 'n_shared_experts', default=0) * expert_intermediate
    # GPT-2/GPT-NeoX/Phi-2 style MLPs have two matrices; Llama-family MLPs are gated (three).
    gated = model_type not in {'gpt2', 'gpt_neox', 'phi', 'gpt_bigcode', 'opt', 'falcon', 'bloom', 'gptj', 'starcoder2'}
    layer_types = config.get('layer_types') or config.get('hybrid_layer_types') or []
    names = [str(name).lower() for name in layer_types] if isinstance(layer_types, list) else []
    linear_layers = sum(1 for name in names if 'linear' in name or 'delta' in name or 'mamba' in name)
    sparse_layers = sum(1 for name in names if 'sparse' in name)
    if not names:
        interval = _int(config, 'full_attention_interval', default=0)
        if interval and interval > 1 and layers > interval:
            sparse_layers = layers // interval
            linear_layers = layers - sparse_layers
        linear_layers = _int(config, 'linear_num_layers', 'num_linear_attention_layers', default=linear_layers)
        sparse_layers = _int(config, 'sparse_num_layers', 'num_sparse_attention_layers', default=sparse_layers)
    window = config.get('sliding_window', config.get('window_size'))
    if isinstance(window, (list, tuple)) and window:
        window = window[0]
    sliding_window = window if type(window) is int and window > 0 else 0
    dtype = str(config.get('kv_cache_dtype') or '').lower()
    return Shape(layers=layers, hidden=hidden, intermediate=intermediate, heads=heads,
                 kv_heads=_int(config, 'num_key_value_heads', 'n_head_kv', 'num_kv_heads', default=heads),
                 head_dim=_int(config, 'head_dim', default=hidden // heads), vocab=vocab,
                 tied=bool(config.get('tie_word_embeddings', model_type in {'gemma', 'gemma2', 'gemma3_text'})),
                 gated=gated, experts=experts, active_experts=active, expert_intermediate=expert_intermediate,
                 shared_intermediate=shared, attention_bias=bool(config.get('attention_bias') or model_type in {'qwen2', 'qwen2_moe'}),
                 max_positions=_int(config, 'max_position_embeddings', 'n_positions', 'seq_length', default=4096),
                 model_type=model_type, loops=_int(config, 'num_loops', 'loop_count', 'recurrent_depth', default=1),
                 linear_layers=linear_layers, sparse_layers=sparse_layers,
                 sparse_budget=_int(config, 'sparse_attention_budget', 'index_topk', 'index_top_k', default=0),
                 sliding_window=sliding_window,
                 linear_heads=_int(config, 'linear_num_value_heads', 'linear_attention_heads', default=0),
                 linear_key_heads=_int(config, 'linear_num_key_heads', default=_int(config, 'linear_num_value_heads', default=0)),
                 linear_head_dim=_int(config, 'linear_value_head_dim', 'linear_key_head_dim', 'linear_head_dim', default=0),
                 indexer_heads=_int(config, 'index_n_heads', 'indexer_heads', default=0),
                 indexer_head_dim=_int(config, 'index_head_dim', 'indexer_head_dim', default=0),
                 indexer_block=_int(config, 'indexer_block_size', 'index_block', default=0),
                 attention_gate=bool(config.get('attn_output_gate') or config.get('attention_gate')),
                 residual_branches=_int(config, 'hc_count', 'residual_branches', default=1),
                 residual_rank=_int(config, 'hc_rank', 'residual_rank', default=0),
                 ngram_rows=_int(config, 'ngram_embedding_rows', 'ple_vocab_size', 'ngram_vocab_size', default=0),
                 ngram_dim=_int(config, 'ngram_embedding_dim', 'ple_dim', 'ngram_dim', default=0),
                 ngram_lookups=_int(config, 'ngram_heads', 'ngram_lookups', default=0),
                 engram_parameters=_int(config, 'engram_parameters', 'engram_num_parameters', default=0),
                 mtp_parameters=_int(config, 'mtp_parameters', default=0),
                 encoder_layers=_int(config, 'encoder_layers', default=0),
                 kv_shared_layers=_int(config, 'kv_shared_layers', default=0),
                 kv_lora_rank=_int(config, 'kv_lora_rank', default=0),
                 qk_rope_dim=_int(config, 'qk_rope_head_dim', default=0),
                 kv_element_bytes=0.5 if dtype in {'fp4', 'nvfp4', 'mxfp4'} else 1.0 if dtype in {'fp8', 'int8'} else 2.0)


def _mlp_parameters(shape, width):
    return (3 if shape.gated else 2) * shape.hidden * width


def layer_mix(shape):
    """(dense, sparse, linear) layer counts. Hybrid stacks list their layers bottom-up."""
    linear = max(0, min(shape.linear_layers, shape.layers))
    sparse = max(0, min(shape.sparse_layers, shape.layers - linear))
    return shape.layers - linear - sparse, sparse, linear


def _dense_attention_parameters(shape):
    count = shape.hidden * shape.q_width * 2 + shape.hidden * shape.kv_width * 2
    if shape.attention_bias:
        count += shape.q_width + 2 * shape.kv_width
    if shape.attention_gate:
        count += shape.hidden * shape.q_width
    return count


def _linear_attention_parameters(shape):
    """Gated DeltaNet-style layer: q, k, v, output gate, short convolution and beta."""
    value_width = shape.linear_heads * shape.linear_head_dim
    key_width = shape.linear_key_heads * shape.linear_head_dim
    if not value_width:
        return 0
    return (shape.hidden * (2 * key_width + value_width) + value_width * shape.hidden
            + shape.hidden * value_width + 4 * value_width + shape.hidden * shape.linear_heads)


def _indexer_parameters(shape):
    """Lightweight MQA indexer that scores blocks before sparse attention reads them."""
    if not shape.indexer_heads or not shape.indexer_head_dim:
        return 0
    return shape.hidden * shape.indexer_heads * shape.indexer_head_dim + shape.hidden * shape.indexer_head_dim


def _residual_parameters(shape):
    """Gated residual: two blocks per layer, each reading and writing every branch through a bottleneck."""
    if shape.residual_branches <= 1 or not shape.residual_rank:
        return 0
    return 2 * shape.residual_branches * 2 * shape.hidden * shape.residual_rank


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
    dense, sparse, linear_layers = layer_mix(shape)
    dense_attention = _dense_attention_parameters(shape)
    attention = (dense * dense_attention
                 + sparse * (dense_attention + _indexer_parameters(shape))
                 + linear_layers * _linear_attention_parameters(shape))
    residual_per_layer = _residual_parameters(shape)
    if shape.experts > 1:
        mlp = shape.experts * _mlp_parameters(shape, shape.expert_intermediate) + shape.hidden * shape.experts
        mlp += _mlp_parameters(shape, shape.shared_intermediate) if shape.shared_intermediate else 0
        active_mlp = shape.active_experts * _mlp_parameters(shape, shape.expert_intermediate) + (
            _mlp_parameters(shape, shape.shared_intermediate) if shape.shared_intermediate else 0)
    else:
        mlp = active_mlp = _mlp_parameters(shape, shape.intermediate)
    norms = 2 * shape.hidden
    widest_attention = max(dense_attention if dense else 0,
                           dense_attention + _indexer_parameters(shape) if sparse else 0,
                           _linear_attention_parameters(shape) if linear_layers else 0)
    per_layer = widest_attention + mlp + norms + residual_per_layer
    embedding = shape.vocab * shape.hidden
    head = 0 if shape.tied else embedding
    ngram_width = shape.ngram_lookups * shape.ngram_dim or shape.hidden
    ngram = shape.ngram_rows * shape.ngram_dim
    if ngram:
        # Per-layer embedding (PLE) table plus the key/value projections that gate it into the residual lanes.
        ngram += shape.hidden * (ngram_width * max(1, shape.residual_branches) + ngram_width)
    ngram_active = shape.ngram_lookups * shape.ngram_dim if ngram else 0
    extra = ngram + shape.engram_parameters + shape.mtp_parameters
    repeated = attention + shape.layers * mlp + shape.layers * residual_per_layer
    total = repeated + shape.layers * norms + embedding + head + shape.hidden + extra
    active = (attention + shape.layers * active_mlp + shape.layers * residual_per_layer
              + shape.layers * norms + embedding + head + shape.hidden + ngram_active)
    return {'total': total, 'active': active, 'linear': repeated, 'embedding': embedding, 'head': head,
            'per_layer': per_layer, 'other': total - repeated, 'ngram': ngram,
            'engram': shape.engram_parameters, 'mtp': shape.mtp_parameters}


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
    dense, sparse, linear_layers = layer_mix(shape)
    value_width = shape.linear_heads * shape.linear_head_dim
    key_width = shape.linear_key_heads * shape.linear_head_dim
    # Attention tensors differ by layer type; average over the stack.
    attention = ((dense + sparse) * (4 * shape.q_width + 3 * shape.kv_width)
                 + sparse * (shape.indexer_heads + 1) * shape.indexer_head_dim
                 + linear_layers * (4 * max(key_width, value_width) + 3 * min(key_width, value_width))) / shape.layers
    # Norm inputs/outputs and residuals (5H), q/k/v before and after RoPE plus attention output,
    # MLP: up, gate, activation and product (4I gated; 2I plain).
    elements = 5 * shape.hidden + attention + (4 if shape.gated else 2) * width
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
    depth = shape.layers * max(1, shape.loops)  # a looped stack stores activations on every application
    if settings.gradient_checkpointing:
        activations = tokens * (depth * shape.hidden * element + per_layer)
    else:
        activations = tokens * depth * per_layer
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
    dense, sparse, linear_layers = layer_mix(shape)
    budget = shape.sparse_budget or settings.sequence
    reads = (dense * settings.sequence + sparse * min(settings.sequence, budget + shape.sliding_window)
             + linear_layers * max(shape.linear_head_dim, 1))
    flops_per_token += 12 * shape.hidden * reads  # attention scores and weighted values
    flops_per_token *= max(1, shape.loops)  # every loop applies the same weights again
    sustained = {'cuda': 60e12, 'rocm': 40e12, 'xpu': 20e12, 'mps': 7e12, 'cpu': 0.3e12}[backend]
    if settings.method == 'qlora':
        sustained *= 0.75  # dequantizing the 4-bit base on every matmul
    scaling = 1 if devices == 1 else devices * (0.9 if settings.strategy == 'ddp' else 0.8)
    return sustained * scaling / flops_per_token


def kv_cache(shape, sequence, *, batch=1, element_bytes=None):
    """Inference cache bytes for one sequence, itemized by cache kind.

    Full-attention layers store ``cache_width`` values per token; sliding-window
    layers keep only the window; CED decoder layers share the encoder's global KV;
    linear-attention layers keep a fixed FP32 recurrent state; and the sparse
    indexer stores one compressed key per block.
    """
    limit = max(MAX_SEQUENCE, shape.max_positions)
    if type(sequence) is not int or not 16 <= sequence <= limit:
        raise ValueError(f'Sequence length must be 16-{limit} tokens.')
    if type(batch) is not int or batch < 1:
        raise ValueError('Batch must be a positive integer.')
    element = float(shape.kv_element_bytes if element_bytes is None else element_bytes)
    if element <= 0:
        raise ValueError('KV element size must be positive.')
    _, sparse, linear_layers = layer_mix(shape)
    full = sliding = 0.0
    for index in range(shape.layers * max(1, shape.loops)):
        layer = index % shape.layers
        if layer < linear_layers:
            continue
        shared = bool(shape.encoder_layers) and layer >= shape.encoder_layers and shape.kv_shared_layers > 0
        if not shared:
            full += sequence * shape.cache_width * element
        if shape.sliding_window:
            sliding += min(sequence, shape.sliding_window) * shape.cache_width * element
    state = linear_layers * shape.linear_heads * shape.linear_head_dim ** 2 * 4  # FP32 recurrent state
    indexer = 0.0
    if sparse and shape.indexer_head_dim and shape.indexer_block:
        blocks = (sequence + shape.indexer_block - 1) // shape.indexer_block
        indexer = sparse * max(1, shape.loops) * blocks * shape.indexer_head_dim * element
    return {'full_attention': int(full * batch), 'sliding_window': int(sliding * batch),
            'linear_state': int(state * batch), 'indexer': int(indexer * batch),
            'total': int((full + sliding + state + indexer) * batch), 'tokens': sequence,
            'batch': batch, 'element_bytes': element}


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
