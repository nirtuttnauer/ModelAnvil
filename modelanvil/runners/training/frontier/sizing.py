"""Size a decoder-only model to a parameter target, from a small SLM to a frontier MoE.

``size_model(target_parameters, ...)`` searches valid shapes (layers, hidden size,
attention heads, expert count and widths) and returns the closest one under the same
parameter definitions in :mod:`modelanvil.runners.training.frontier.spec`. Dense models
solve the MLP width directly for each (layers, hidden) pair; mixture-of-experts models
solve the expert width. Pattern options cover GQA or MLA attention, sliding-window layers,
linear-attention/SSM hybrid layers, interleaved or first-dense MoE placement, QK-norm,
attention sinks, shared experts and multi-token-prediction modules. The search is
deterministic. The result is a planning architecture; no trainer instantiates it yet.
"""
from __future__ import annotations

import math
from dataclasses import asdict
from typing import Any

from modelanvil.runners.training.frontier.spec import (
    LINEAR_KINDS,
    MAX_EXPERTS,
    ModelSpec,
    architecture_patterns,
    breakdown,
    flops_per_token,
    spec_digest,
    training_config,
)

MIN_TARGET = 10_000_000
MAX_TARGET = 5_000_000_000_000
KINDS = ("dense", "moe")
DEFAULT_ACTIVE_FRACTION = 0.06


def _multiple(value: float, step: int) -> int:
    return max(step, int(round(value / step)) * step)


def _short(target: int) -> str:
    if target >= 10 ** 12:
        return f"{target / 10 ** 12:.2f}".rstrip("0").rstrip(".") + "t"
    if target >= 10 ** 9:
        return f"{target / 10 ** 9:.2f}".rstrip("0").rstrip(".") + "b"
    return f"{target / 10 ** 6:.1f}".rstrip("0").rstrip(".") + "m"


def _default_vocab(target: int) -> int:
    if target < 50_000_000:
        return 8_192
    if target < 2_000_000_000:
        return 32_768
    return 131_072


def _default_experts(target: int) -> int:
    for limit, count in ((5 * 10 ** 9, 16), (30 * 10 ** 9, 32), (150 * 10 ** 9, 64),
                         (500 * 10 ** 9, 128), (2 * 10 ** 12, 256)):
        if target < limit:
            return count
    return 512


def _kv_heads(heads: int) -> int:
    target = 8 if heads >= 8 else heads
    return max(d for d in range(1, min(heads, target) + 1) if heads % d == 0)


def _hidden_step(target: int, head_dim: int) -> int:
    """Hidden sizes that give realistic head counts: GQA-friendly (heads multiple of 8) at scale."""
    if target >= 10 ** 9:
        return head_dim * 8
    if target >= 300_000_000:
        return head_dim * 2
    return head_dim


def _attention_fields(H: int, head_dim: int, attention: str, mla: dict[str, int | None]) -> dict[str, Any]:
    if attention == "mla":
        heads = max(8, int(round((H / 64) / 8)) * 8)
        kv_lora = mla.get("mla_kv_lora_rank") or max(64, _multiple(H / 14.0, 64))
        q_lora = mla.get("mla_q_lora_rank")
        if q_lora is None:
            q_lora = kv_lora * 3
        return {"attention": "mla", "heads": heads, "kv_heads": 0, "head_dim": 0,
                "mla_kv_lora_rank": kv_lora, "mla_q_lora_rank": q_lora,
                "mla_qk_nope_head_dim": head_dim, "mla_qk_rope_head_dim": max(16, head_dim // 2),
                "mla_v_head_dim": head_dim}
    heads = H // head_dim
    return {"attention": "gqa", "heads": heads, "kv_heads": _kv_heads(heads), "head_dim": head_dim}


def _search(target: int, cfg: dict[str, Any], *, kind: str) -> tuple[ModelSpec, dict[str, int]]:
    attention, head_dim = cfg["attention"], cfg["head_dim"]
    step = _hidden_step(target, head_dim)
    max_layers = (160 if target < 10 ** 11 else 256) if kind == "dense" else (96 if target < 10 ** 11 else 160)
    if cfg["first_dense_layers"]:
        max_layers = max(max_layers, cfg["first_dense_layers"] + 1)
    is_moe = kind == "moe"
    ratio = cfg["shared_expert_ratio"] if is_moe else 0.0
    best = None
    mla = {key: cfg.get(key) for key in ("mla_kv_lora_rank", "mla_q_lora_rank")}
    for L in range(4, max_layers + 1):
        if L <= cfg["first_dense_layers"]:
            continue
        linear_layers = int(round(L * cfg["linear_attention_fraction"]))
        local_layers = int(round((L - linear_layers) * cfg["local_attention_fraction"]))
        if local_layers > L - linear_layers:
            continue
        if is_moe:
            first, frequency = cfg["first_dense_layers"], cfg["moe_layer_frequency"]
            moe_layers = sum(1 for index in range(first, L) if (index - first) % frequency == 0)
            if moe_layers == 0:
                continue
            dense_layers = L - moe_layers
        else:
            moe_layers, dense_layers = 0, L
        if kind == "dense":
            h0 = math.sqrt(target / (L * 10.5))
        else:
            h0 = math.sqrt(target / (L * max(1.0, 0.75 * cfg["experts"] * (1 + ratio / cfg["experts"]))))
        low = max(step, int(h0 * (0.25 if kind == "dense" else 0.5)))
        high = min(65_536, int(h0 * (1.7 if kind == "dense" else 1.6)) + step)
        for H in range((low // step) * step or step, high + step, step):
            attn = _attention_fields(H, head_dim, attention, mla)
            dense_width = _multiple(3 * H, 128) if is_moe and dense_layers else 0

            def build(width: int, *, _L=L, _H=H, _attn=attn, _linear=linear_layers, _local=local_layers,
                      _moe_layers=moe_layers, _dense_width=dense_width) -> ModelSpec:
                if is_moe:
                    shared = _multiple(width * ratio, 128) if ratio else 0
                    experts, active_experts = cfg["experts"], cfg["active_experts"]
                    if active_experts is None:
                        active_experts = max(1, min(experts, int(round(experts * cfg["active_fraction"]))))
                    fields = {"experts": experts, "active_experts": active_experts,
                              "expert_intermediate": width, "shared_intermediate": shared,
                              "intermediate": _dense_width, "first_dense_layers": cfg["first_dense_layers"],
                              "moe_layer_frequency": cfg["moe_layer_frequency"]}
                else:
                    fields = {"intermediate": width}
                return ModelSpec(
                    layers=_L, hidden=_H, vocab=cfg["vocab"], context=cfg["context"], tied=cfg["tied"],
                    gated=cfg["gated"], qk_norm=cfg["qk_norm"], attention_sinks=cfg["attention_sinks"],
                    mtp_modules=cfg["mtp_modules"], linear_attention_layers=_linear,
                    linear_kind=cfg["linear_kind"] if _linear else "none", linear_expand=cfg["linear_expand"],
                    local_attention_layers=_local, sliding_window=cfg["sliding_window"] if _local else 0,
                    **_attn, **fields).validate()

            try:
                total_low = breakdown(build(128))["total"]
                total_high = breakdown(build(256))["total"]
            except ValueError:
                continue
            slope = (total_high - total_low) / 128.0
            if slope <= 0:
                continue
            base = total_low - slope * 128
            if target <= base:
                continue
            effective_slope = slope * (1 + ratio / cfg["experts"]) if is_moe else slope
            width = _multiple((target - base) / effective_slope, 128)
            minimum = max(128, H // 4) if not is_moe else max(128, H // 8)
            maximum = (16 if not is_moe else 8) * H
            width = max(minimum, min(maximum, width))
            # Shared-expert rounding can shift the exact total; nudge the width by the residual.
            for _ in range(3):
                try:
                    spec = build(width)
                except ValueError:
                    spec = None
                    break
                counts = breakdown(spec)
                residual = target - counts["total"]
                if abs(residual) / target < 0.0005:
                    break
                delta = int(round(residual / effective_slope / 128)) * 128
                if delta == 0:
                    break
                new_width = width + delta
                if new_width < minimum or new_width > maximum:
                    break
                width = new_width
            if spec is None:
                continue
            error = abs(counts["total"] - target) / target
            ideal_l = max(6.0, 0.0085 * H)
            depth_penalty = abs(L - ideal_l) / ideal_l
            score = error + 0.004 * depth_penalty
            key = (round(score, 6), error, depth_penalty)
            if best is None or key < best[0]:
                best = (key, spec, counts)
    if best is None or best[0][1] > 0.15:
        raise ValueError(f"Could not size a {kind} model near {target:,} parameters with these constraints.")
    return best[1], best[2]


def _clean_options(target_parameters: Any, *, kind: str, vocab: int | None, context: int | None,
                   tied: bool | None, gated: bool, head_dim: int | None, experts: int | None,
                   active_experts: int | None, active_fraction: float | None, attention: str,
                   mla_kv_lora_rank: int | None, mla_q_lora_rank: int | None,
                   moe_layer_frequency: int, first_dense_layers: int, linear_attention_fraction: float,
                   linear_kind: str, linear_expand: int, local_attention_fraction: float, sliding_window: int,
                   qk_norm: bool, attention_sinks: bool, mtp_modules: int, shared_expert_ratio: float) -> dict[str, Any]:
    if type(target_parameters) is not int or not MIN_TARGET <= target_parameters <= MAX_TARGET:
        raise ValueError(f"target_parameters must be an integer from {MIN_TARGET:,} to {MAX_TARGET:,}.")
    if kind not in KINDS:
        raise ValueError(f"kind must be one of: {', '.join(KINDS)}.")
    if attention not in ("gqa", "mla"):
        raise ValueError("attention must be 'gqa' or 'mla'.")
    default_head = 128 if attention == "mla" else (128 if target_parameters >= 300_000_000 else 64)
    head_dim = default_head if head_dim is None else head_dim
    if head_dim not in (64, 128, 256):
        raise ValueError("head_dim must be 64, 128 or 256.")
    vocab = _default_vocab(target_parameters) if vocab is None else vocab
    if type(vocab) is not int or not 256 <= vocab <= 2_000_000:
        raise ValueError("vocab must be an integer from 256 to 2,000,000.")
    context = (4096 if target_parameters < 10_000_000_000 else 8192) if context is None else context
    if type(context) is not int or not 512 <= context <= 10_000_000:
        raise ValueError("context must be an integer from 512 to 10,000,000.")
    if tied is None:
        tied = target_parameters < 2_000_000_000
    if type(tied) is not bool or type(gated) is not bool or type(qk_norm) is not bool or type(attention_sinks) is not bool:
        raise ValueError("tied, gated, qk_norm and attention_sinks must be true or false.")
    if attention == "mla":
        if kind == "dense" and (experts is not None or active_experts is not None or active_fraction is not None or shared_expert_ratio):
            raise ValueError("experts, active_experts, active_fraction and shared_expert_ratio apply to kind 'moe' only.")
        for name, value in (("mla_kv_lora_rank", mla_kv_lora_rank), ("mla_q_lora_rank", mla_q_lora_rank)):
            if value is not None and (type(value) is not int or not 16 <= value <= 65_536):
                raise ValueError(f"{name} must be an integer from 16 to 65,536.")
    elif mla_kv_lora_rank is not None or mla_q_lora_rank is not None:
        raise ValueError("mla_kv_lora_rank and mla_q_lora_rank apply only when attention is 'mla'.")
    if type(first_dense_layers) is not int or not 0 <= first_dense_layers <= 511:
        raise ValueError("first_dense_layers must be an integer from 0 to 511.")
    if type(moe_layer_frequency) is not int or not 1 <= moe_layer_frequency <= 512:
        raise ValueError("moe_layer_frequency must be an integer from 1 to 512.")
    if (isinstance(shared_expert_ratio, bool) or not isinstance(shared_expert_ratio, (int, float))
            or not math.isfinite(shared_expert_ratio) or not 0 <= shared_expert_ratio <= 4):
        raise ValueError("shared_expert_ratio must be a number from 0 to 4.")
    if kind == "dense":
        if experts is not None or active_experts is not None or active_fraction is not None:
            raise ValueError("experts, active_experts and active_fraction apply to kind 'moe' only.")
        if first_dense_layers or moe_layer_frequency != 1 or shared_expert_ratio:
            raise ValueError("first_dense_layers, moe_layer_frequency and shared_expert_ratio apply to kind 'moe' only.")
        experts_count, active = 1, None
    else:
        experts_count = _default_experts(target_parameters) if experts is None else experts
        if type(experts_count) is not int or not 2 <= experts_count <= MAX_EXPERTS:
            raise ValueError(f"experts must be an integer from 2 to {MAX_EXPERTS}.")
        if active_experts is not None and active_fraction is not None:
            raise ValueError("Give active_experts or active_fraction, not both.")
        if active_experts is not None and (type(active_experts) is not int or not 1 <= active_experts <= experts_count):
            raise ValueError("active_experts must be an integer from 1 to experts.")
        if active_fraction is not None and (isinstance(active_fraction, bool) or not isinstance(active_fraction, (int, float))
                                            or not math.isfinite(active_fraction) or not 0.005 <= active_fraction <= 1.0):
            raise ValueError("active_fraction must be a number from 0.005 to 1.")
        active = active_experts
    for name, value in (("linear_attention_fraction", linear_attention_fraction), ("local_attention_fraction", local_attention_fraction)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"{name} must be a number from 0 to 1.")
    if linear_attention_fraction + local_attention_fraction > 1:
        raise ValueError("linear_attention_fraction + local_attention_fraction cannot exceed 1.")
    if linear_kind not in LINEAR_KINDS:
        raise ValueError(f"linear_kind must be one of: {', '.join(LINEAR_KINDS)}.")
    if linear_attention_fraction == 0 and linear_kind != "none":
        raise ValueError("linear_kind must be 'none' when linear_attention_fraction is 0.")
    if linear_attention_fraction > 0 and linear_kind == "none":
        raise ValueError("Choose a linear_kind when linear_attention_fraction is greater than 0.")
    if type(linear_expand) is not int or not 1 <= linear_expand <= 16:
        raise ValueError("linear_expand must be an integer from 1 to 16.")
    if type(sliding_window) is not int or not 0 <= sliding_window <= 10_000_000:
        raise ValueError("sliding_window must be an integer from 0 to 10,000,000.")
    if local_attention_fraction > 0 and sliding_window < 16:
        raise ValueError("sliding_window must be at least 16 when local_attention_fraction is greater than 0.")
    if type(mtp_modules) is not int or not 0 <= mtp_modules <= 8:
        raise ValueError("mtp_modules must be an integer from 0 to 8.")
    return {
        "kind": kind, "vocab": vocab, "context": context, "tied": tied, "gated": gated, "head_dim": head_dim,
        "attention": attention, "mla_kv_lora_rank": mla_kv_lora_rank, "mla_q_lora_rank": mla_q_lora_rank,
        "experts": experts_count, "active_experts": active,
        "active_fraction": DEFAULT_ACTIVE_FRACTION if active_fraction is None else float(active_fraction),
        "moe_layer_frequency": moe_layer_frequency, "first_dense_layers": first_dense_layers,
        "shared_expert_ratio": float(shared_expert_ratio),
        "linear_attention_fraction": float(linear_attention_fraction), "linear_kind": linear_kind,
        "linear_expand": linear_expand, "local_attention_fraction": float(local_attention_fraction),
        "sliding_window": sliding_window, "qk_norm": qk_norm, "attention_sinks": attention_sinks,
        "mtp_modules": mtp_modules,
    }


def size_model(target_parameters: Any, *, kind: str = "dense", vocab: int | None = None, context: int | None = None,
               tied: bool | None = None, gated: bool = True, head_dim: int | None = None,
               experts: int | None = None, active_experts: int | None = None,
               active_fraction: float | None = None, attention: str = "gqa",
               mla_kv_lora_rank: int | None = None, mla_q_lora_rank: int | None = None,
               moe_layer_frequency: int = 1, first_dense_layers: int = 0, shared_expert_ratio: float = 0.0,
               linear_attention_fraction: float = 0.0, linear_kind: str = "none", linear_expand: int = 2,
               local_attention_fraction: float = 0.0, sliding_window: int = 0, qk_norm: bool = False,
               attention_sinks: bool = False, mtp_modules: int = 0) -> dict[str, Any]:
    """Find the closest valid architecture to ``target_parameters`` (total parameters)."""
    cfg = _clean_options(
        target_parameters, kind=kind, vocab=vocab, context=context, tied=tied, gated=gated, head_dim=head_dim,
        experts=experts, active_experts=active_experts, active_fraction=active_fraction, attention=attention,
        mla_kv_lora_rank=mla_kv_lora_rank, mla_q_lora_rank=mla_q_lora_rank, moe_layer_frequency=moe_layer_frequency,
        first_dense_layers=first_dense_layers, linear_attention_fraction=linear_attention_fraction,
        linear_kind=linear_kind, linear_expand=linear_expand, local_attention_fraction=local_attention_fraction,
        sliding_window=sliding_window, qk_norm=qk_norm, attention_sinks=attention_sinks, mtp_modules=mtp_modules,
        shared_expert_ratio=shared_expert_ratio)
    spec, counts = _search(target_parameters, cfg, kind=kind)
    spec = ModelSpec(**{**asdict(spec), "name": f"sized-{kind}-{_short(target_parameters)}"}).validate()
    counts = breakdown(spec)
    sequence = min(8192, spec.context)
    notes = [("Dense decoder-only transformer." if kind == "dense" else "Mixture-of-experts decoder-only transformer.")
             + " The variable width (intermediate or expert_intermediate) is solved for the target parameter count."]
    if spec.attention == "mla":
        notes.append("MLA attention uses compressed latent KV; kv_heads and head_dim are 0 in the spec.")
    if spec.linear_attention_layers:
        notes.append("Linear-attention layer parameters and state are planning approximations.")
    if spec.mtp_modules:
        notes.append("Multi-token-prediction modules count toward total parameters but not active parameters per token.")
    return {
        "schema_version": "modelanvil.frontier-sized-model.v1",
        "kind": kind,
        "target_parameters": target_parameters,
        "actual_parameters": counts["total"],
        "active_parameters": counts["active"],
        "relative_error": round(abs(counts["total"] - target_parameters) / target_parameters, 6),
        "spec": asdict(spec),
        "breakdown": counts,
        "digest": spec_digest(spec),
        "flops_per_token": flops_per_token(spec, sequence),
        "recommended_tokens": 20 * counts["active"],
        "sequence_length": sequence,
        "architecture_config": training_config(spec),
        "patterns": architecture_patterns(spec),
        "notes": notes + ["A planning architecture: no training runtime instantiates it yet."],
    }


SIZING_INPUTS = ("target_parameters", "kind", "vocab", "context", "tied", "gated", "head_dim",
                 "experts", "active_experts", "active_fraction", "attention", "mla_kv_lora_rank",
                 "mla_q_lora_rank", "moe_layer_frequency", "first_dense_layers", "shared_expert_ratio",
                 "linear_attention_fraction", "linear_kind", "linear_expand", "local_attention_fraction",
                 "sliding_window", "qk_norm", "attention_sinks", "mtp_modules")


__all__ = ["DEFAULT_ACTIVE_FRACTION", "KINDS", "MAX_TARGET", "MIN_TARGET", "SIZING_INPUTS", "size_model"]
