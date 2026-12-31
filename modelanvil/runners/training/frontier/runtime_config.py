"""Common, torch-free model validation for plan downloads and training workers."""
from __future__ import annotations

from typing import Any

# Bound the unit gathered inside each MoE layer. Part of the FSDP2 checkpoint layout.
EXPERT_GROUP_SIZE = 8
UNSUPPORTED_CONFIG_KEYS = ("mla", "linear_attention", "linear_attention_layers", "attention_pattern", "ffn_pattern", "k_eq_v", "sliding_window",
                           "local_attention_layers", "attention_sinks", "kv_shared_layers",
                           "sandwich_norm", "mtp_modules", "encoder_parameters", "engram_parameters",
                           "output_bias", "mlp_bias")


def _whole(value: Any, name: str, low: int, high: int) -> int:
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} must be an integer from {low} to {high}.")
    return value


def normalize_model_config(raw: dict[str, Any]) -> dict[str, Any]:
    """Read a frontier architecture document (or ModelSpec dict) and refuse patterns this runtime does not implement."""
    if not isinstance(raw, dict):
        raise ValueError("model config must be an object.")
    for key in UNSUPPORTED_CONFIG_KEYS:
        if raw.get(key):
            raise ValueError(f"This distributed runtime does not implement the '{key}' pattern yet.")
    if raw.get("attention") == "mla":
        raise ValueError("This distributed runtime does not implement MLA attention yet.")
    data = dict(raw)
    if "num_hidden_layers" not in data and "layers" in data:
        data = {
            "num_hidden_layers": data.get("layers"), "hidden_size": data.get("hidden"),
            "num_attention_heads": data.get("heads"), "num_key_value_heads": data.get("kv_heads", data.get("heads")),
            "head_dim": data.get("head_dim"), "intermediate_size": data.get("intermediate"),
            "vocab_size": data.get("vocab"), "max_position_embeddings": data.get("context"),
            "tie_word_embeddings": data.get("tied", False),
            "ffn_activation": "swiglu" if data.get("gated", True) else "gelu",
            "qk_norm": data.get("qk_norm", False),
            "moe": ({"num_experts": data.get("experts"), "num_experts_per_token": data.get("active_experts"),
                     "expert_intermediate_size": data.get("expert_intermediate"),
                     "shared_expert_intermediate_size": data.get("shared_intermediate", 0),
                     "first_dense_layers": data.get("first_dense_layers", 0),
                     "moe_layer_frequency": data.get("moe_layer_frequency", 1)}
                    if data.get("experts", 1) > 1 else None),
            "attention_bias": data.get("attention_bias", False),
        }
    if data.get("attention_bias"):
        raise ValueError("attention_bias is not implemented in this distributed runtime.")
    layers = _whole(data.get("num_hidden_layers"), "num_hidden_layers", 1, 512)
    hidden = _whole(data.get("hidden_size"), "hidden_size", 16, 65_536)
    heads = _whole(data.get("num_attention_heads"), "num_attention_heads", 1, 256)
    kv_heads = _whole(data.get("num_key_value_heads", heads), "num_key_value_heads", 1, heads)
    head_dim = _whole(data.get("head_dim"), "head_dim", 2, 1024)
    if head_dim % 2:
        raise ValueError("head_dim must be even for RoPE.")
    if heads % kv_heads:
        raise ValueError("num_key_value_heads must divide num_attention_heads.")
    vocab = _whole(data.get("vocab_size"), "vocab_size", 16, 2_000_000)
    context = _whole(data.get("max_position_embeddings", 1024), "max_position_embeddings", 2, 10_000_000)
    tied = data.get("tie_word_embeddings", False)
    if type(tied) is not bool:
        raise ValueError("tie_word_embeddings must be true or false.")
    if data.get("ffn_activation", "swiglu") != "swiglu":
        raise ValueError("Only swiglu feed-forward networks are implemented in this distributed runtime.")
    qk_norm = data.get("qk_norm", False)
    if type(qk_norm) is not bool:
        raise ValueError("qk_norm must be true or false.")
    moe_raw = data.get("moe")
    moe = None
    if moe_raw:
        if not isinstance(moe_raw, dict):
            raise ValueError("moe must be an object.")
        experts = _whole(moe_raw.get("num_experts"), "moe.num_experts", 2, 4096)
        top_k = _whole(moe_raw.get("num_experts_per_token"), "moe.num_experts_per_token", 1, experts)
        expert_intermediate = _whole(moe_raw.get("expert_intermediate_size"), "moe.expert_intermediate_size", 16, 1 << 20)
        shared = _whole(moe_raw.get("shared_expert_intermediate_size", 0), "moe.shared_expert_intermediate_size", 0, 1 << 20)
        first_dense = _whole(moe_raw.get("first_dense_layers", 0), "moe.first_dense_layers", 0, layers)
        frequency = _whole(moe_raw.get("moe_layer_frequency", 1), "moe.moe_layer_frequency", 1, layers)
        moe_layer_count = sum(1 for index in range(first_dense, layers) if (index - first_dense) % frequency == 0)
        if moe_layer_count == 0:
            raise ValueError("The MoE layout produces no mixture-of-experts layers.")
        dense_layers = layers - moe_layer_count
        intermediate = _whole(data.get("intermediate_size", 0 if not dense_layers else -1), "intermediate_size", 0, 1 << 20)
        if dense_layers and intermediate <= 0:
            raise ValueError("A model with dense layers needs intermediate_size > 0.")
        moe = {"experts": experts, "top_k": top_k, "expert_intermediate": expert_intermediate,
               "shared_intermediate": shared, "first_dense_layers": first_dense, "frequency": frequency,
               "moe_layers": moe_layer_count, "dense_layers": dense_layers}
    else:
        intermediate = _whole(data.get("intermediate_size"), "intermediate_size", 16, 1 << 20)
    return {"layers": layers, "hidden": hidden, "heads": heads, "kv_heads": kv_heads, "head_dim": head_dim,
            "intermediate": intermediate, "vocab": vocab, "context": context, "tied": tied,
            "qk_norm": qk_norm, "moe": moe}
