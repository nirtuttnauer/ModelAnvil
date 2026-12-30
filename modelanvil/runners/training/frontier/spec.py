"""Exact-shape arithmetic for decoder-only language-model architecture families.

Covers dense and mixture-of-experts transformers, grouped/multi-query and compressed
latent attention (DeepSeek MLA), sliding-window + global hybrids, interleaved and
first-dense MoE layouts, linear-attention / SSM hybrid layers (Mamba-2, gated DeltaNet,
lightning attention and a generic linear layer), QK-norm, attention sinks and
multi-token-prediction modules. See docs/engineering/llm-architecture-research-2026-12.md
for the shipped models behind each pattern and the assumptions in each formula.

Pure Python, no framework and no database. Parameter counts follow the same definitions
as ``runners/training/scale/planner.py``: every routed expert counts in the total and
only the top-k routed experts per token count in the active count. The presets are
planning envelopes chosen by this repository, not claims about another company's model.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import hashlib
import json
from typing import Any

MAX_LAYERS = 512
MAX_HIDDEN =65_536
MAX_EXPERTS = 4_096
MAX_VOCAB = 2_000_000
MAX_CONTEXT = 10_000_000
MAX_INTERMEDIATE = 1_048_576
ATTENTION_KINDS = ("gqa", "mla")
LINEAR_KINDS = ("none", "mamba2", "gated_deltanet", "lightning", "generic")
LINEAR_STATE_DIM = 128  # recurrent state width used for the default state-size estimate


def _positive_int(value: Any, name: str, *, low: int = 1, high: int = 1 << 30) -> int:
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} must be an integer from {low} to {high}.")
    return value


def _whole(value: Any, name: str, *, low: int = 0, high: int = 1 << 30) -> int:
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} must be an integer from {low} to {high}.")
    return value


@dataclass(frozen=True)
class ModelSpec:
    """One decoder-only transformer architecture with optional pattern extensions.

    ``attention='gqa'`` uses ``heads``, ``kv_heads`` and ``head_dim`` (MHA when equal,
    MQA when ``kv_heads == 1``). ``attention='mla'`` uses the ``mla_*`` fields and
    ignores ``kv_heads``/``head_dim`` (set them to 0).
    """

    layers: int
    hidden: int
    heads: int
    kv_heads: int
    head_dim: int
    intermediate: int
    vocab: int = 128_000
    context: int = 8_192
    experts: int = 1
    active_experts: int = 1
    expert_intermediate: int = 0
    shared_intermediate: int = 0
    tied: bool = False
    gated: bool = True
    attention_bias: bool = False
    name: str = "custom"
    # --- attention pattern ---
    attention: str = "gqa"
    mla_kv_lora_rank: int = 0
    mla_q_lora_rank: int = 0
    mla_qk_nope_head_dim: int = 0
    mla_qk_rope_head_dim: int = 0
    mla_v_head_dim: int = 0
    sliding_window: int = 0
    local_attention_layers: int = 0
    # --- linear-attention / SSM hybrid layers ---
    linear_attention_layers: int = 0
    linear_kind: str = "none"
    linear_expand: int = 2
    linear_state_bytes: int = 0
    # --- MoE placement and structural options ---
    first_dense_layers: int = 0
    moe_layer_frequency: int = 1
    qk_norm: bool = False
    attention_sinks: bool = False
    mtp_modules: int = 0
    # --- P0 2026 patterns: inventories, KV sharing, K=V, norms, biases, extra parameter buckets ---
    attention_pattern: str = ""      # per layer: g global, l local sliding-window, m linear/SSM
    ffn_pattern: str = ""            # per layer: d dense MLP, m mixture-of-experts
    k_eq_v: bool = False             # K and V share one projection on softmax layers (halves KV cache)
    kv_shared_layers: int = 0        # softmax layers that reuse an earlier layer's KV (no KV weights or cache)
    sandwich_norm: bool = False      # extra pre/post norm per sublayer (4 norms per layer)
    output_bias: bool = False        # bias on the attention output projection
    mlp_bias: bool = False           # bias on MLP/expert matrices
    encoder_parameters: int = 0      # vision/audio encoder and projector parameters (total only)
    engram_parameters: int = 0       # conditional lookup-memory tables (total only)

    def validate(self) -> "ModelSpec":
        _positive_int(self.layers, "layers", high=MAX_LAYERS)
        _positive_int(self.hidden, "hidden", high=MAX_HIDDEN)
        _positive_int(self.heads, "heads", high=MAX_HIDDEN)
        _positive_int(self.vocab, "vocab", low=256, high=MAX_VOCAB)
        _positive_int(self.context, "context", low=512, high=MAX_CONTEXT)
        _positive_int(self.experts, "experts", high=MAX_EXPERTS)
        _whole(self.intermediate, "intermediate", high=MAX_INTERMEDIATE * 16)
        _whole(self.expert_intermediate, "expert_intermediate", high=MAX_INTERMEDIATE * 16)
        _whole(self.shared_intermediate, "shared_intermediate", high=MAX_INTERMEDIATE * 16)
        _positive_int(self.active_experts, "active_experts", high=MAX_EXPERTS)
        _whole(self.local_attention_layers, "local_attention_layers", high=self.layers)
        _whole(self.sliding_window, "sliding_window", high=MAX_CONTEXT)
        _whole(self.linear_attention_layers, "linear_attention_layers", high=self.layers)
        _positive_int(self.linear_expand, "linear_expand", low=1, high=16)
        _whole(self.linear_state_bytes, "linear_state_bytes", low=0, high=1 << 40)
        _whole(self.first_dense_layers, "first_dense_layers", high=self.layers)
        _positive_int(self.moe_layer_frequency, "moe_layer_frequency", high=max(1, self.layers))
        _whole(self.mtp_modules, "mtp_modules", high=32)
        _whole(self.encoder_parameters, "encoder_parameters", high=1 << 46)
        _whole(self.engram_parameters, "engram_parameters", high=1 << 46)
        _whole(self.kv_shared_layers, "kv_shared_layers", high=self.layers)
        for field in ("gated", "qk_norm", "attention_sinks", "tied", "attention_bias", "k_eq_v", "sandwich_norm",
                      "output_bias", "mlp_bias"):
            if type(getattr(self, field)) is not bool:
                raise ValueError(f"{field} must be true or false.")
        if not isinstance(self.attention, str) or self.attention not in ATTENTION_KINDS:
            raise ValueError(f"attention must be one of: {', '.join(ATTENTION_KINDS)}.")
        if self.attention == "gqa":
            _positive_int(self.kv_heads, "kv_heads", high=MAX_HIDDEN)
            _positive_int(self.head_dim, "head_dim", high=MAX_HIDDEN)
            if self.heads % self.kv_heads:
                raise ValueError("kv_heads must divide heads (grouped-query attention).")
            if any((self.mla_kv_lora_rank, self.mla_q_lora_rank, self.mla_qk_nope_head_dim,
                    self.mla_qk_rope_head_dim, self.mla_v_head_dim)):
                raise ValueError("MLA fields only apply when attention is 'mla'.")
        else:
            _whole(self.kv_heads, "kv_heads", high=MAX_HIDDEN)
            _whole(self.head_dim, "head_dim", high=MAX_HIDDEN)
            _positive_int(self.mla_kv_lora_rank, "mla_kv_lora_rank", high=MAX_HIDDEN)
            _whole(self.mla_q_lora_rank, "mla_q_lora_rank", high=MAX_HIDDEN)
            _positive_int(self.mla_qk_nope_head_dim, "mla_qk_nope_head_dim", high=MAX_HIDDEN)
            _whole(self.mla_qk_rope_head_dim, "mla_qk_rope_head_dim", high=MAX_HIDDEN)  # 0 for NoPE MLA
            _positive_int(self.mla_v_head_dim, "mla_v_head_dim", high=MAX_HIDDEN)
        if not isinstance(self.linear_kind, str) or self.linear_kind not in LINEAR_KINDS:
            raise ValueError(f"linear_kind must be one of: {', '.join(LINEAR_KINDS)}.")
        if self.linear_attention_layers:
            if self.linear_kind == "none":
                raise ValueError(f"linear_kind must be one of: {', '.join(k for k in LINEAR_KINDS if k != 'none')} when linear_attention_layers > 0.")
        elif self.linear_kind != "none":
            raise ValueError("linear_kind must be 'none' when linear_attention_layers is 0.")
        softmax_layers = self.layers - self.linear_attention_layers
        if self.local_attention_layers > softmax_layers:
            raise ValueError("local_attention_layers cannot exceed the number of softmax-attention layers.")
        if self.local_attention_layers and not self.sliding_window:
            raise ValueError("sliding_window must be > 0 when local_attention_layers > 0.")
        if self.attention_pattern:
            if not isinstance(self.attention_pattern, str) or len(self.attention_pattern) != self.layers or set(self.attention_pattern) - set("glm"):
                raise ValueError(f"attention_pattern must have {self.layers} characters from g (global), l (local), m (linear).")
            if self.attention_pattern.count("m") != self.linear_attention_layers or self.attention_pattern.count("l") != self.local_attention_layers:
                raise ValueError("attention_pattern counts must match linear_attention_layers and local_attention_layers.")
            if self.attention_pattern.count("m") and self.linear_kind == "none":
                raise ValueError("attention_pattern uses m (linear) layers; set linear_kind.")
            if self.attention_pattern.count("l") and not self.sliding_window:
                raise ValueError("attention_pattern uses l (local) layers; set sliding_window.")
        elif not isinstance(self.attention_pattern, str):
            raise ValueError("attention_pattern must be a string.")
        if not isinstance(self.ffn_pattern, str) or (self.ffn_pattern and (len(self.ffn_pattern) != self.layers or set(self.ffn_pattern) - set("dm"))):
            raise ValueError(f"ffn_pattern must have {self.layers} characters from d (dense) and m (mixture-of-experts).")
        if self.ffn_pattern:
            if self.first_dense_layers or self.moe_layer_frequency != 1:
                raise ValueError("With ffn_pattern, leave first_dense_layers 0 and moe_layer_frequency 1.")
            if self.ffn_pattern.count("m") and self.experts == 1:
                raise ValueError("ffn_pattern uses m (mixture-of-experts) layers; set experts > 1.")
            if not self.ffn_pattern.count("m") and self.experts > 1:
                raise ValueError("A mixture-of-experts model needs at least one m layer in ffn_pattern.")
            if self.experts > 1 and self.ffn_pattern.count("d") and not self.intermediate:
                raise ValueError("ffn_pattern has dense layers, so intermediate must be > 0.")
        if self.experts == 1:
            if self.active_experts != 1:
                raise ValueError("A dense model has active_experts set to 1.")
            if not self.intermediate:
                raise ValueError("A dense model needs intermediate > 0.")
            if self.expert_intermediate or self.shared_intermediate:
                raise ValueError("A dense model has no expert_intermediate or shared_intermediate.")
            if self.first_dense_layers or self.moe_layer_frequency != 1:
                raise ValueError("Dense models have first_dense_layers 0 and moe_layer_frequency 1.")
        else:
            if not 1 <= self.active_experts <= self.experts:
                raise ValueError("active_experts must be between 1 and experts.")
            if not self.expert_intermediate:
                raise ValueError("A mixture-of-experts model needs expert_intermediate > 0.")
            if not self.ffn_pattern and layer_plan(self)["dense_layers"] and not self.intermediate:
                raise ValueError("A mixture-of-experts model with dense layers needs intermediate > 0.")
        if self.kv_shared_layers:
            if self.kv_shared_layers >= softmax_layers:
                raise ValueError("kv_shared_layers must be smaller than the number of softmax-attention layers.")
            if self.attention == "mla":
                raise ValueError("kv_shared_layers applies to GQA/MHA models; MLA already compresses KV.")
        if self.k_eq_v and self.attention == "mla":
            raise ValueError("k_eq_v applies to GQA/MHA models, not MLA.")
        if not isinstance(self.name, str) or not 1 <= len(self.name) <= 80:
            raise ValueError("name must be 1-80 characters.")
        return self

    @property
    def q_width(self) -> int:
        if self.attention == "mla":
            return self.heads * (self.mla_qk_nope_head_dim + self.mla_qk_rope_head_dim)
        return self.heads * self.head_dim

    @property
    def kv_width(self) -> int:
        if self.attention == "mla":
            return self.mla_kv_lora_rank + self.mla_qk_rope_head_dim
        return self.kv_heads * self.head_dim

    @property
    def is_moe(self) -> bool:
        return self.experts > 1

    @property
    def active_mlp_width(self) -> int:
        widths = [self.active_experts * self.expert_intermediate + self.shared_intermediate] if self.is_moe else []
        if not self.is_moe or layer_plan(self)["dense_layers"]:
            widths.append(self.intermediate)
        return max(widths or [0])

    @property
    def attention_kind(self) -> str:
        if self.attention == "mla":
            return "mla"
        if self.kv_heads == self.heads:
            return "mha"
        if self.kv_heads == 1:
            return "mqa"
        return "gqa"


def layer_plan(spec: ModelSpec) -> dict[str, int]:
    """How many layers use each attention and feed-forward pattern, plus KV-sharing counts."""
    if spec.attention_pattern:
        linear = spec.attention_pattern.count("m")
        softmax = spec.layers - linear
        local = spec.attention_pattern.count("l")
    else:
        linear = spec.linear_attention_layers
        softmax = spec.layers - linear
        local = spec.local_attention_layers
    global_softmax = softmax - local
    if spec.ffn_pattern:
        moe = spec.ffn_pattern.count("m")
        dense = spec.layers - moe
    elif spec.is_moe:
        first, frequency = spec.first_dense_layers, spec.moe_layer_frequency
        moe = sum(1 for index in range(first, spec.layers) if (index - first) % frequency == 0)
        dense = spec.layers - moe
    else:
        moe, dense = 0, spec.layers
    shared = min(spec.kv_shared_layers, softmax)
    shared_from_local = max(0, shared - global_softmax)
    return {"layers": spec.layers, "linear_layers": linear, "softmax_layers": softmax,
            "local_attention_layers": local, "global_attention_layers": global_softmax,
            "shared_kv_layers": shared, "global_cache_layers": max(0, global_softmax - shared),
            "local_cache_layers": max(0, local - shared_from_local),
            "moe_layers": moe, "dense_layers": dense}


def softmax_attention_parameters(spec: ModelSpec, *, kv_owner: bool = True) -> int:
    """Parameters of one softmax-attention layer (GQA or MLA), including optional norms and sinks.

    ``kv_owner=False`` is a layer that reuses an earlier layer's KV (cross-layer KV sharing),
    so it has no key/value projections of its own.
    """
    if spec.attention == "mla":
        qk_head = spec.mla_qk_nope_head_dim + spec.mla_qk_rope_head_dim
        if spec.mla_q_lora_rank:
            query = spec.hidden * spec.mla_q_lora_rank + spec.mla_q_lora_rank * spec.heads * qk_head
        else:
            query = spec.hidden * spec.heads * qk_head
        kv = (spec.hidden * (spec.mla_kv_lora_rank + spec.mla_qk_rope_head_dim)
              + spec.mla_kv_lora_rank * spec.heads * (spec.mla_qk_nope_head_dim + spec.mla_v_head_dim))
        output = spec.heads * spec.mla_v_head_dim * spec.hidden
        params = query + kv + output
        if spec.qk_norm:
            params += spec.mla_kv_lora_rank + (spec.mla_q_lora_rank or 0)
        if spec.attention_bias:
            params += spec.q_width + 2 * spec.kv_width
    else:
        params = spec.hidden * spec.q_width * 2
        if kv_owner:
            params += (1 if spec.k_eq_v else 2) * spec.hidden * spec.kv_width
        if spec.qk_norm:
            params += spec.head_dim * (2 if kv_owner else 1)
        if spec.attention_bias:
            params += spec.q_width + ((1 if spec.k_eq_v else 2) * spec.kv_width if kv_owner else 0)
    if spec.output_bias:
        params += spec.hidden
    if spec.attention_sinks:
        params += spec.heads
    return params


def linear_layer_parameters(spec: ModelSpec) -> int:
    """Approximate parameters of one linear-attention / SSM layer.

    Dominant projections are modelled as ``3 * expand * H^2`` (in-projection, gate and
    output projection) plus a small convolution and decay term. This is a planning
    approximation; exact module shapes differ between Mamba-2, gated DeltaNet and
    lightning attention implementations.
    """
    if not spec.linear_attention_layers:
        return 0
    h, expand = spec.hidden, spec.linear_expand
    return 3 * expand * h * h + 6 * expand * h


def linear_state_bytes_per_layer(spec: ModelSpec, element_bytes: int = 2) -> int:
    """Recurrent inference state of one linear layer in bytes (constant in sequence length)."""
    if not spec.linear_attention_layers:
        return 0
    if spec.linear_state_bytes:
        return spec.linear_state_bytes
    return spec.linear_expand * spec.hidden * LINEAR_STATE_DIM * element_bytes


def _dense_mlp_parameters(spec: ModelSpec) -> int:
    factor = 3 if spec.gated else 2
    return factor * spec.hidden * spec.intermediate + (factor * spec.hidden if spec.mlp_bias else 0)


def _routed_expert_parameters(spec: ModelSpec) -> int:
    factor = 3 if spec.gated else 2
    return factor * spec.hidden * spec.expert_intermediate + (factor * spec.hidden if spec.mlp_bias else 0)


def breakdown(spec: ModelSpec) -> dict[str, int]:
    """Parameter counts, itemized. ``active`` is the main backbone count touched per token."""
    plan = layer_plan(spec)
    one_owner = softmax_attention_parameters(spec, kv_owner=True)
    one_shared = softmax_attention_parameters(spec, kv_owner=False)
    shared_layers = plan["shared_kv_layers"]
    owner_layers = plan["softmax_layers"] - shared_layers
    softmax_total = owner_layers * one_owner + shared_layers * one_shared
    one_linear = linear_layer_parameters(spec)
    attention_total = softmax_total + plan["linear_layers"] * one_linear
    if spec.is_moe:
        expert_each = _routed_expert_parameters(spec)
        routed_total = spec.experts * expert_each
        active_routed = spec.active_experts * expert_each
        router = spec.hidden * spec.experts
        factor = 3 if spec.gated else 2
        shared = (factor * spec.hidden * spec.shared_intermediate + (factor * spec.hidden if spec.mlp_bias and spec.shared_intermediate else 0)
                  if spec.shared_intermediate else 0)
        moe_block_total = routed_total + router + shared
        moe_block_active = active_routed + router + shared
    else:
        expert_each = routed_total = active_routed = router = shared = 0
        moe_block_total = moe_block_active = 0
    dense_mlp = _dense_mlp_parameters(spec)
    mlp_total = plan["dense_layers"] * dense_mlp + plan["moe_layers"] * moe_block_total
    mlp_active = plan["dense_layers"] * dense_mlp + plan["moe_layers"] * moe_block_active
    norms_per_layer = (4 if spec.sandwich_norm else 2) * spec.hidden
    norms = spec.layers * norms_per_layer + spec.hidden
    layer_total = attention_total + mlp_total + norms
    layer_active = attention_total + mlp_active + norms
    embedding = spec.vocab * spec.hidden
    lm_head = 0 if spec.tied else embedding
    final_norm = spec.hidden
    backbone_total = layer_total + embedding + lm_head + final_norm
    main_active = layer_active + embedding + lm_head + final_norm
    mtp_layer_total = (one_owner + (moe_block_total if spec.is_moe else dense_mlp)
                       + norms_per_layer + 2 * spec.hidden * spec.hidden)
    mtp_total = spec.mtp_modules * mtp_layer_total
    extras_total = spec.encoder_parameters + spec.engram_parameters
    total = backbone_total + mtp_total + extras_total
    routed_total_all = plan["moe_layers"] * routed_total
    return {
        "total": total,
        "active": main_active,
        "backbone_total": backbone_total,
        "embedding": embedding,
        "lm_head": lm_head,
        "per_layer_total": layer_total // spec.layers if spec.layers else 0,
        "per_layer_active": layer_active // spec.layers if spec.layers else 0,
        "attention_total": attention_total,
        "softmax_attention_total": softmax_total,
        "linear_attention_total": plan["linear_layers"] * one_linear,
        "softmax_attention_per_layer": one_owner,
        "softmax_attention_shared_layer": one_shared,
        "linear_attention_per_layer": one_linear,
        "mlp_total": mlp_total,
        "mlp_active": mlp_active,
        "moe_block_per_layer_total": moe_block_total,
        "moe_block_per_layer_active": moe_block_active,
        "routed_experts_total": routed_total_all,
        "routed_experts_per_token": plan["moe_layers"] * active_routed,
        "shared_experts_total": plan["moe_layers"] * shared,
        "router_total": plan["moe_layers"] * router,
        "norms_total": norms,
        "mtp_total": mtp_total,
        "encoder_total": spec.encoder_parameters,
        "engram_total": spec.engram_parameters,
        "extras_total": extras_total,
        "linear_layers": plan["linear_layers"],
        "local_attention_layers": plan["local_attention_layers"],
        "global_attention_layers": plan["global_attention_layers"],
        "shared_kv_layers": shared_layers,
        "moe_layers": plan["moe_layers"],
        "dense_layers": plan["dense_layers"],
        # Dense parameters are replicated or tensor-parallel; routed experts can be expert-parallel.
        "dense_total": total - routed_total_all,
        "routed_expert_parameters": routed_total_all,
        "non_embedding_total": total - embedding - lm_head,
    }


def flops_per_token(spec: ModelSpec, sequence_length: int) -> int:
    """Training FLOPs per token: 6N active parameters plus the quadratic attention term.

    Softmax attention adds ``6 * heads * (qk_head_dim + v_head_dim) * effective_sequence``
    per layer (3x the forward score/value work); sliding-window layers cap the effective
    sequence at ``sliding_window``. Linear-attention/SSM layers add no sequence-quadratic
    term here beyond their parameters in ``6N``.
    """
    _positive_int(sequence_length, "sequence_length", high=spec.context)
    active = breakdown(spec)["active"]
    plan = layer_plan(spec)
    window = min(sequence_length, spec.sliding_window) if spec.local_attention_layers else sequence_length
    effective = plan["global_attention_layers"] * sequence_length + plan["local_attention_layers"] * window
    if spec.attention == "mla":
        head_cost = 6 * spec.heads * (spec.mla_qk_nope_head_dim + spec.mla_qk_rope_head_dim + spec.mla_v_head_dim)
    else:
        head_cost = 12 * spec.q_width
    return 6 * active + head_cost * effective


def _softmax_layer_cache_bytes_per_token(spec: ModelSpec, element_bytes: int, *, layer: str = "global") -> int:
    if spec.attention == "mla":
        # NoPE MLA drops the decoupled RoPE key from the cache (mla_qk_rope_head_dim is 0).
        return (spec.mla_kv_lora_rank + spec.mla_qk_rope_head_dim) * element_bytes
    if layer == "shared":
        return 0  # borrows an earlier layer's KV
    return (1 if spec.k_eq_v else 2) * spec.kv_width * element_bytes


def kv_cache_bytes_per_token(spec: ModelSpec, element_bytes: int = 2) -> int:
    """Average KV/recurrent cache bytes per sequence token at ``spec.context``.

    Global softmax layers store every token; sliding-window layers store at most
    ``sliding_window`` tokens; KV-shared layers store nothing; linear layers keep a
    constant state amortized over the context. Use :func:`attention_kv_cache_bytes`
    for an exact sequence length.
    """
    if element_bytes not in (1, 2, 4):
        raise ValueError("element_bytes must be 1, 2 or 4.")
    plan = layer_plan(spec)
    one = _softmax_layer_cache_bytes_per_token(spec, element_bytes)
    window = min(spec.context, spec.sliding_window) if plan["local_cache_layers"] else 0
    softmax = plan["global_cache_layers"] * one + plan["local_cache_layers"] * one * window / spec.context
    linear = plan["linear_layers"] * linear_state_bytes_per_layer(spec, element_bytes) / spec.context
    return int(round(softmax + linear))


def attention_kv_cache_bytes(spec: ModelSpec, sequence_length: int, batch: int = 1, element_bytes: int = 2) -> int:
    """Exact KV/recurrent cache bytes for a sequence of ``sequence_length`` tokens over ``batch`` sequences."""
    _positive_int(sequence_length, "sequence_length", high=spec.context)
    _positive_int(batch, "batch", high=1_000_000)
    if element_bytes not in (1, 2, 4):
        raise ValueError("element_bytes must be 1, 2 or 4.")
    plan = layer_plan(spec)
    one = _softmax_layer_cache_bytes_per_token(spec, element_bytes)
    window = min(sequence_length, spec.sliding_window) if plan["local_cache_layers"] else 0
    softmax = plan["global_cache_layers"] * one * sequence_length + plan["local_cache_layers"] * one * window
    linear = plan["linear_layers"] * linear_state_bytes_per_layer(spec, element_bytes)
    return softmax * batch + linear * batch


def training_config(spec: ModelSpec) -> dict[str, Any]:
    """A neutral architecture document for the training image to translate to its model code."""
    spec = spec.validate()
    counts = breakdown(spec)
    plan = layer_plan(spec)
    config: dict[str, Any] = {
        "schema_version": "modelanvil.frontier-architecture.v1",
        "architecture": "decoder_only_transformer" if not spec.linear_attention_layers else "hybrid_decoder_only_transformer",
        "attention": spec.attention_kind,
        "num_hidden_layers": spec.layers,
        "hidden_size": spec.hidden,
        "num_attention_heads": spec.heads,
        "ffn_activation": "swiglu" if spec.gated else "gelu",
        "vocab_size": spec.vocab,
        "max_position_embeddings": spec.context,
        "tie_word_embeddings": spec.tied,
        "attention_bias": spec.attention_bias,
        "parameter_count_total": counts["total"],
        "parameter_count_active": counts["active"],
        "spec_digest": spec_digest(spec),
    }
    if spec.attention == "mla":
        config["mla"] = {
            "kv_lora_rank": spec.mla_kv_lora_rank, "q_lora_rank": spec.mla_q_lora_rank,
            "qk_nope_head_dim": spec.mla_qk_nope_head_dim, "qk_rope_head_dim": spec.mla_qk_rope_head_dim,
            "v_head_dim": spec.mla_v_head_dim,
        }
    else:
        config["num_key_value_heads"] = spec.kv_heads
        config["head_dim"] = spec.head_dim
    if spec.is_moe:
        config["moe"] = {
            "num_experts": spec.experts, "num_experts_per_token": spec.active_experts,
            "expert_intermediate_size": spec.expert_intermediate,
            "shared_expert_intermediate_size": spec.shared_intermediate,
            "first_dense_layers": spec.first_dense_layers, "moe_layer_frequency": spec.moe_layer_frequency,
            "dense_layers": plan["dense_layers"], "moe_layers": plan["moe_layers"],
        }
        if plan["dense_layers"]:
            config["intermediate_size"] = spec.intermediate
    else:
        config["intermediate_size"] = spec.intermediate
    if spec.local_attention_layers:
        config["sliding_window"] = spec.sliding_window
        config["local_attention_layers"] = spec.local_attention_layers
        config["global_attention_layers"] = plan["global_attention_layers"]
    if spec.linear_attention_layers:
        config["linear_attention"] = {
            "kind": spec.linear_kind, "layers": spec.linear_attention_layers, "expand": spec.linear_expand,
            "state_bytes_per_layer": linear_state_bytes_per_layer(spec),
        }
    if spec.attention_pattern:
        config["attention_pattern"] = spec.attention_pattern
    if spec.ffn_pattern:
        config["ffn_pattern"] = spec.ffn_pattern
    if spec.k_eq_v:
        config["k_eq_v"] = True
    if spec.kv_shared_layers:
        config["kv_shared_layers"] = spec.kv_shared_layers
    for flag in ("qk_norm", "attention_sinks", "sandwich_norm", "output_bias", "mlp_bias"):
        if getattr(spec, flag):
            config[flag] = True
    if spec.mtp_modules:
        config["mtp_modules"] = spec.mtp_modules
    if spec.encoder_parameters:
        config["encoder_parameters"] = spec.encoder_parameters
    if spec.engram_parameters:
        config["engram_parameters"] = spec.engram_parameters
    return config


def spec_from_dict(data: Any) -> ModelSpec:
    """Build a validated spec from JSON, refusing unknown keys and wrong types."""
    if not isinstance(data, dict):
        raise ValueError("model must be an object, or a preset id string.")
    allowed = {f.name for f in ModelSpec.__dataclass_fields__.values()}
    unknown = set(data) - allowed
    if unknown:
        raise ValueError(f"Unknown model fields: {', '.join(sorted(unknown))}.")
    try:
        spec = ModelSpec(**data)
    except TypeError as exc:
        raise ValueError(f"Model spec is incomplete: {exc}") from None
    return spec.validate()


def spec_digest(spec: ModelSpec) -> str:
    return hashlib.sha256(json.dumps(asdict(spec), sort_keys=True, separators=(",", ":")).encode()).hexdigest()


# Planning envelopes. ``target_tokens`` is a default training budget for that tier, not a law.
TIERS: dict[str, dict[str, Any]] = {
    "pilot": {
        "label": "Pilot dense 1.7B",
        "description": "A single-node from-scratch pretraining pilot. Small enough for one rented 8-GPU node, big enough to prove the whole recipe.",
        "target_tokens": 40_000_000_000, "sequence_length": 4_096,
        "spec": ModelSpec(name="pilot", layers=24, hidden=2_048, heads=16, kv_heads=4, head_dim=128,
                          intermediate=8_192, vocab=131_072, context=32_768, tied=True),
    },
    "lab": {
        "label": "Lab dense 70B",
        "description": "The open dense 70B class: a multi-node run that needs tensor or pipeline parallelism plus FSDP.",
        "target_tokens": 1_400_000_000_000, "sequence_length": 8_192,
        "spec": ModelSpec(name="lab-70b", layers=80, hidden=8_192, heads=64, kv_heads=8, head_dim=128,
                          intermediate=28_672, vocab=131_072, context=32_768),
    },
    "frontier-lite": {
        "label": "Frontier-lite MoE 317B (26B active)",
        "description": "A sparse mixture-of-experts tier for a serious multi-rack run without a whole data center.",
        "target_tokens": 5_000_000_000_000, "sequence_length": 8_192,
        "spec": ModelSpec(name="frontier-lite", layers=64, hidden=6_144, heads=48, kv_heads=8, head_dim=128,
                          intermediate=0, vocab=131_072, context=131_072, experts=128, active_experts=8,
                          expert_intermediate=2_048),
    },
    "frontier": {
        "label": "Frontier MoE 1.05T (46B active)",
        "description": "Claude-sized planning envelope: trillion-parameter sparse model, long context, tens of trillions of tokens.",
        "target_tokens": 15_000_000_000_000, "sequence_length": 8_192,
        "spec": ModelSpec(name="frontier", layers=80, hidden=8_192, heads=64, kv_heads=8, head_dim=128,
                          intermediate=0, vocab=131_072, context=131_072, experts=256, active_experts=8,
                          expert_intermediate=2_048),
    },
    "mla-moe": {
        "label": "MLA MoE 683B (38B active, DeepSeek-V3 style)",
        "description": "Compressed latent attention (MLA), fine-grained routed experts with shared experts, multi-token prediction. A planning approximation of the published DeepSeek-V3 shape, counted with this platform's formulas.",
        "target_tokens": 14_800_000_000_000, "sequence_length": 4_096,
        "spec": ModelSpec(name="mla-moe", layers=61, hidden=7_168, heads=128, kv_heads=0, head_dim=0, intermediate=18_432,
                          vocab=129_280, context=163_840, attention="mla", mla_kv_lora_rank=512, mla_q_lora_rank=1_536,
                          mla_qk_nope_head_dim=128, mla_qk_rope_head_dim=64, mla_v_head_dim=128, experts=256,
                          active_experts=8, expert_intermediate=2_048, shared_intermediate=2_048,
                          first_dense_layers=3, mtp_modules=1),
    },
    "hybrid-linear": {
        "label": "Hybrid linear-attention MoE 80B (3B active)",
        "description": "Mixture of experts where three of every four layers use linear attention and every fourth uses full grouped-query attention, in the spirit of Qwen3-Next style hybrids.",
        "target_tokens": 1_500_000_000_000, "sequence_length": 8_192,
        "spec": ModelSpec(name="hybrid-linear", layers=48, hidden=2_048, heads=16, kv_heads=2, head_dim=128,
                          intermediate=0, vocab=151_936, context=262_144, experts=512, active_experts=10,
                          expert_intermediate=512, shared_intermediate=512, first_dense_layers=0,
                          linear_attention_layers=36, linear_kind="gated_deltanet", linear_expand=2,
                          sliding_window=0, local_attention_layers=0),
    },
    "interleaved-moe": {
        "label": "Interleaved MoE 106B (34B active)",
        "description": "Alternating dense and mixture-of-experts layers with alternating local sliding-window and global attention and QK-norm, in the spirit of Llama 4 style interleaved layouts.",
        "target_tokens": 8_000_000_000_000, "sequence_length": 8_192,
        "spec": ModelSpec(name="interleaved-moe", layers=48, hidden=8_192, heads=64, kv_heads=8, head_dim=128,
                          intermediate=28_672, vocab=202_048, context=1_048_576, experts=16, active_experts=1,
                          expert_intermediate=8_192, shared_intermediate=2_048, first_dense_layers=0,
                          moe_layer_frequency=2, sliding_window=8_192, local_attention_layers=24,
                          qk_norm=True),
    },
}


def preset(tier_id: str) -> dict[str, Any]:
    if tier_id not in TIERS:
        raise ValueError(f"Unknown tier '{tier_id}'. Choose one of: {', '.join(TIERS)}.")
    row = TIERS[tier_id]
    spec = row["spec"].validate()
    counts = breakdown(spec)
    return {
        "tier": tier_id, "label": row["label"], "description": row["description"],
        "target_tokens": row["target_tokens"], "sequence_length": row["sequence_length"],
        "spec": asdict(spec), "breakdown": counts,
        "flops_per_token": flops_per_token(spec, row["sequence_length"]),
        "kv_cache_bytes_per_token": kv_cache_bytes_per_token(spec),
        "patterns": architecture_patterns(spec),
    }


def architecture_patterns(spec: ModelSpec) -> list[str]:
    """Short names of the architecture patterns this spec exercises."""
    plan = layer_plan(spec)
    patterns = ["dense" if not spec.is_moe else "moe"]
    if spec.attention == "mla":
        patterns.append("mla")
    else:
        patterns.append(spec.attention_kind)
    if spec.is_moe:
        if plan["dense_layers"] == 0:
            patterns.append("all-moe")
        elif spec.moe_layer_frequency > 1 or (spec.ffn_pattern and spec.ffn_pattern != "d" * plan["dense_layers"] + "m" * plan["moe_layers"]):
            patterns.append("interleaved-moe")
        else:
            patterns.append("first-dense-then-moe")
        if spec.shared_intermediate:
            patterns.append("shared-experts")
    if spec.local_attention_layers:
        patterns += ["sliding-window", "local-global-hybrid"]
    if spec.linear_attention_layers:
        patterns += ["linear-attention-hybrid", spec.linear_kind]
    if spec.attention_pattern:
        patterns.append("attention-inventory")
    if spec.ffn_pattern:
        patterns.append("ffn-inventory")
    if spec.k_eq_v:
        patterns.append("k-equals-v")
    if spec.kv_shared_layers:
        patterns.append("kv-sharing")
    if spec.sandwich_norm:
        patterns.append("sandwich-norm")
    if spec.qk_norm:
        patterns.append("qk-norm")
    if spec.attention_sinks:
        patterns.append("attention-sinks")
    if spec.mtp_modules:
        patterns.append("multi-token-prediction")
    if spec.encoder_parameters:
        patterns.append("multimodal-encoder")
    if spec.engram_parameters:
        patterns.append("conditional-memory")
    if spec.tied:
        patterns.append("tied-embeddings")
    return patterns


def resolve_model(value: Any, *, training: dict[str, Any] | None = None) -> tuple[ModelSpec, dict[str, Any]]:
    """Resolve a preset id, a tier reference, an explicit spec or a target size."""
    training = dict(training or {})
    if isinstance(value, str):
        row = TIERS.get(value)
        if row is None:
            raise ValueError(f"Unknown tier '{value}'. Choose one of: {', '.join(TIERS)}.")
        return replace(row["spec"]), {"tokens": row["target_tokens"], "sequence_length": row["sequence_length"]}
    if isinstance(value, dict) and (set(value) == {"tier"} or set(value) == {"preset"}):
        key = value.get("tier") or value.get("preset")
        return resolve_model(key, training=training)
    if isinstance(value, dict) and "target_parameters" in value:
        from modelanvil.runners.training.frontier.sizing import SIZING_INPUTS, size_model
        unknown = set(value) - set(SIZING_INPUTS)
        if unknown:
            raise ValueError(f"Unknown sizing fields: {', '.join(sorted(unknown))}.")
        sized = size_model(**value)
        return spec_from_dict(sized["spec"]), {"sequence_length": sized["sequence_length"]}
    if isinstance(value, dict) and isinstance(value.get("spec"), dict):
        return resolve_model(value["spec"], training=training)
    return spec_from_dict(value), training


__all__ = [
    "ATTENTION_KINDS", "LINEAR_KINDS", "ModelSpec", "TIERS", "architecture_patterns",
    "attention_kv_cache_bytes", "breakdown", "flops_per_token", "kv_cache_bytes_per_token",
    "layer_plan", "linear_layer_parameters", "linear_state_bytes_per_layer", "preset",
    "resolve_model", "softmax_attention_parameters", "spec_digest", "spec_from_dict", "training_config",
]
