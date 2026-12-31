"""Distributed training plan for a frontier model on a rented or owned GPU cluster.

Pure arithmetic over a model spec, training settings and a cluster shape. The plan
finds a parallel layout (FSDP/ZeRO stage, tensor, pipeline, expert and context
parallelism), then estimates per-GPU memory, FLOPs, wall time, cost, data bandwidth
and checkpoint storage. Every number is an estimate for planning; nothing here
measures a GPU or provisions a machine. ``execution.status`` is always ``plan_only``
and ``execution.blocking_gaps`` lists what still has to be built before a run starts.
"""
from __future__ import annotations

import math
from typing import Any

from modelanvil.runners.training.frontier import catalog
from modelanvil.runners.training.frontier.readiness import blocking_gaps
from modelanvil.runners.training.frontier.runtime_config import EXPERT_GROUP_SIZE
from modelanvil.runners.training.frontier.spec import (
    ModelSpec,
    breakdown,
    flops_per_token,
    resolve_model,
    spec_digest,
    training_config,
)

SCHEMA_VERSION = "modelanvil.frontier-plan.v1"
GIB = 1024 ** 3
USABLE_FRACTION = 0.90
FRAGMENTATION = 1.06
WORKSPACE_BYTES = GIB
LOSS_CHUNK_TOKENS = 1024
PUE = 1.15
RECOMPUTE_FACTOR = 4 / 3  # full activation checkpointing adds one forward pass to the 3 training passes
PRECISIONS = ("bf16", "fp8")
OPTIMIZER_BYTES_PER_PARAM = 12  # FP32 master weight + two AdamW moments
GRAD_BYTES_PER_PARAM = 4  # FP32 gradient copy

TRAINING_KEYS = {
    "post_training", "tokens", "unique_tokens", "sequence_length", "micro_batch_size", "gradient_accumulation_steps",
    "precision", "zero_stage", "activation_checkpointing", "parallel", "mfu", "checkpoint_every_steps",
    "checkpoint_retention", "checkpoint_write_gbps", "checkpoint_every_minutes", "tokens_per_active_param",
}
CLUSTER_KEYS = {"accelerator", "nodes", "gpus_per_node", "runtime", "hourly_rate_per_gpu", "rack_nodes"}
PARALLEL_KEYS = ("tensor", "pipeline", "expert", "context")
MAX_WORLD = 65536


def _int(value: Any, name: str, low: int, high: int) -> int:
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} must be an integer from {low} to {high}.")
    return value


def _number(value: Any, name: str, low: float, high: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"{name} must be a number from {low} to {high}.")
    return float(value)


def _bool(value: Any, name: str) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{name} must be true or false.")
    return value


POST_DEFAULTS = {
    "sft_epochs": 2, "dpo_epochs": 1, "sft_learning_rate": 2e-5, "dpo_learning_rate": 1e-6,
    "beta": 0.1, "batch_size": 1,
}


def normalize_post_training(raw: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(raw, dict) or set(raw) - POST_DEFAULTS.keys():
        raise ValueError(f"post_training must be an object with only {', '.join(POST_DEFAULTS)}.")
    values = {**POST_DEFAULTS, **raw}
    return {
        "sft_epochs": _int(values["sft_epochs"], "sft_epochs", 1, 1000),
        "dpo_epochs": _int(values["dpo_epochs"], "dpo_epochs", 1, 1000),
        "sft_learning_rate": _number(values["sft_learning_rate"], "sft_learning_rate", 1e-10, 1),
        "dpo_learning_rate": _number(values["dpo_learning_rate"], "dpo_learning_rate", 1e-10, 1),
        "beta": _number(values["beta"], "beta", 1e-6, 100),
        "batch_size": _int(values["batch_size"], "batch_size", 1, 4096),
    }


def normalize_training(raw: dict[str, Any], spec: ModelSpec) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError("training must be an object.")
    unknown = set(raw) - TRAINING_KEYS
    if unknown:
        raise ValueError(f"Unknown training fields: {', '.join(sorted(unknown))}.")
    counts = breakdown(spec)
    ratio = _number(raw.get("tokens_per_active_param", 20), "tokens_per_active_param", 0.1, 10_000)
    if "tokens" in raw and raw["tokens"] is not None:
        tokens = _int(raw["tokens"], "tokens", 1, 10 ** 16)
    else:
        tokens = max(1, int(round(ratio * counts["active"])))
    unique = _int(raw.get("unique_tokens", tokens), "unique_tokens", 1, 10 ** 16)
    if unique > tokens:
        raise ValueError("unique_tokens cannot exceed tokens; a model cannot train on more unique tokens than it sees.")
    sequence = _int(raw.get("sequence_length", min(8192, spec.context)), "sequence_length", 128, spec.context)
    if spec.context < 128:
        raise ValueError("context must be at least 128 tokens.")
    micro = _int(raw.get("micro_batch_size", 1), "micro_batch_size", 1, 4096)
    accum = _int(raw.get("gradient_accumulation_steps", 1), "gradient_accumulation_steps", 1, 1_000_000)
    precision = raw.get("precision", "bf16")
    if precision not in PRECISIONS:
        raise ValueError(f"precision must be one of: {', '.join(PRECISIONS)}.")
    zero = _int(raw.get("zero_stage", 3), "zero_stage", 0, 3)
    checkpointing = _bool(raw.get("activation_checkpointing", True), "activation_checkpointing")
    mfu = _number(raw.get("mfu", 0.35), "mfu", 0.01, 0.95)
    every = _int(raw.get("checkpoint_every_steps", 0), "checkpoint_every_steps", 0, 10 ** 9)
    retention = _int(raw.get("checkpoint_retention", 3), "checkpoint_retention", 1, 20)
    write_gbps = _number(raw.get("checkpoint_write_gbps", 4.0), "checkpoint_write_gbps", 0.01, 100_000)
    every_minutes = _number(raw.get("checkpoint_every_minutes", 30.0), "checkpoint_every_minutes", 0.1, 10_080)
    parallel = raw.get("parallel", "auto")
    if parallel is None:
        parallel = "auto"
    if parallel != "auto":
        if not isinstance(parallel, dict):
            raise ValueError("parallel must be 'auto' or an object with tensor, pipeline, expert and context.")
        unknown = set(parallel) - set(PARALLEL_KEYS)
        if unknown:
            raise ValueError(f"Unknown parallel fields: {', '.join(sorted(unknown))}.")
        parallel = {key: _int(value, f"parallel.{key}", 1, 1024) for key, value in parallel.items()}
    return {
        "post_training": normalize_post_training(raw.get("post_training", {})),
        "tokens": tokens, "unique_tokens": unique, "sequence_length": sequence, "micro_batch_size": micro,
        "gradient_accumulation_steps": accum, "precision": precision, "zero_stage": zero,
        "activation_checkpointing": checkpointing, "parallel": parallel, "mfu": mfu,
        "checkpoint_every_steps": every, "checkpoint_retention": retention,
        "checkpoint_write_gbps": write_gbps, "checkpoint_every_minutes": every_minutes,
        "tokens_per_active_param": ratio,
    }


def normalize_cluster(raw: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError("cluster must be an object.")
    unknown = set(raw) - CLUSTER_KEYS
    if unknown:
        raise ValueError(f"Unknown cluster fields: {', '.join(sorted(unknown))}.")
    if "accelerator" not in raw:
        raise ValueError("cluster.accelerator is required.")
    accelerator = catalog.get_accelerator(raw["accelerator"])
    runtime = catalog.get_runtime(raw.get("runtime", "kubernetes"))
    if runtime["can_train"] and accelerator["id"] not in runtime["gpu_classes"]:
        raise ValueError(
            f"Runtime '{runtime['id']}' does not support accelerator '{accelerator['id']}'. "
            f"Supported accelerators: {', '.join(runtime['gpu_classes'])}.")
    nodes = _int(raw.get("nodes", 1), "cluster.nodes", 1, 4096)
    if runtime["can_train"] and not runtime["multi_node"] and nodes != 1:
        raise ValueError(
            f"Runtime '{runtime['id']}' is single-node only and does not support multi-node layouts; use cluster.nodes = 1.")
    if runtime["can_train"]:
        if "gpus_per_node" in raw:
            requested = raw["gpus_per_node"]
        elif accelerator.get("rack_nodes") and accelerator.get("gpus_per_node"):
            # GB200/GB300 NVL72 nodes are 4-GPU trays, not 8-GPU HGX nodes.
            requested = accelerator["gpus_per_node"]
        else:
            requested = runtime["default_gpus_per_node"]
        gpus = _int(requested, "cluster.gpus_per_node", 1, MAX_WORLD)
        if gpus > runtime["max_gpus_per_node"]:
            raise ValueError(
                f"Runtime '{runtime['id']}' allows at most {runtime['max_gpus_per_node']} GPU(s) per node; lower cluster.gpus_per_node.")
    else:
        gpus = 0
    if nodes * max(gpus, 1) > MAX_WORLD:
        raise ValueError(f"A plan is limited to {MAX_WORLD} GPUs; split larger runs into stages.")
    rack_nodes = None
    if raw.get("rack_nodes") is not None:
        rack_nodes = _int(raw["rack_nodes"], "cluster.rack_nodes", 1, 4096)
        if nodes % rack_nodes:
            raise ValueError(
                f"cluster.nodes ({nodes}) must be a multiple of cluster.rack_nodes ({rack_nodes}) when rack_nodes is requested; "
                "ask for full racks or omit rack_nodes for a partial-domain plan.")
    elif accelerator.get("rack_nodes"):
        rack_nodes = int(accelerator["rack_nodes"])
    if rack_nodes is not None and (rack_nodes < 1 or rack_nodes > 4096):
        raise ValueError("Accelerator rack_nodes must be an integer from 1 to 4096.")
    rate = _number(raw.get("hourly_rate_per_gpu", accelerator["reference_usd_per_gpu_hour"]), "cluster.hourly_rate_per_gpu", 0.0, 100_000)
    shaped = {"accelerator": accelerator, "runtime": runtime, "nodes": nodes, "gpus_per_node": gpus,
              "world_size": nodes * gpus, "hourly_rate_per_gpu": rate}
    if rack_nodes is not None:
        shaped["rack_nodes"] = rack_nodes
        shaped["nvlink_domains"] = nodes // rack_nodes
    return shaped


def _divisors(n: int, limit: int) -> list[int]:
    return [d for d in range(1, min(n, limit) + 1) if n % d == 0]


def _strategy_options(spec: ModelSpec, training: dict[str, Any], world: int, fixed: dict[str, int] | None):
    sequence = training["sequence_length"]
    fixed = fixed or {}
    max_tp = max((d for d in (1, 2, 4, 8) if d <= spec.heads and spec.heads % d == 0 and spec.kv_heads % d == 0), default=1)
    tp_values = [fixed["tensor"]] if "tensor" in fixed else [d for d in (1, 2, 4, 8) if d <= max_tp]
    pp_values = [fixed["pipeline"]] if "pipeline" in fixed else _divisors(spec.layers, 64)
    cp_values = [fixed["context"]] if "context" in fixed else [cp for cp in (1, 2, 4, 8) if sequence % cp == 0]
    if spec.is_moe:
        expert_values = [fixed["expert"]] if "expert" in fixed else [1] + [e for e in (2, 4, 8, 16, 32, 64) if spec.experts % e == 0]
    else:
        expert_values = [fixed["expert"]] if "expert" in fixed else [1]
    if "expert" in fixed and not spec.is_moe and fixed["expert"] != 1:
        raise ValueError("Expert parallelism needs a mixture-of-experts model.")
    return tp_values, sorted(set(pp_values)), sorted(set(cp_values)), sorted(set(expert_values))


def _valid_strategy(spec: ModelSpec, world: int, tp: int, pp: int, cp: int, ep: int, sequence_length: int) -> bool:
    if world % (tp * pp * cp):
        return False
    if sequence_length % cp:
        return False
    if pp < 1 or pp > spec.layers or spec.layers % pp:
        return False
    if spec.heads % tp or spec.kv_heads % tp:
        return False
    dp = world // (tp * pp * cp)
    if dp < 1:
        return False
    if spec.is_moe:
        if spec.experts % ep or ep > spec.experts or dp % ep:
            return False
    elif ep != 1:
        return False
    return True


def _activation_bytes_per_token_layer(spec: ModelSpec, tp: int) -> float:
    """Saved activations of one decoder layer for one token on one rank (bf16)."""
    elements = 5 * spec.hidden + 4 * spec.q_width + 3 * spec.kv_width + 4 * spec.active_mlp_width
    return 2.0 * max(1.0, elements / tp)


def memory_for(spec: ModelSpec, counts: dict[str, int], training: dict[str, Any], accelerator: dict[str, Any],
               world: int, strategy: dict[str, int]) -> dict[str, Any]:
    """Estimated peak bytes per GPU for one parallel strategy, itemized."""
    tp, pp, ep, cp = strategy["tensor"], strategy["pipeline"], strategy["expert"], strategy["context"]
    dp = world // (tp * pp * cp)
    z = training["zero_stage"]
    dense, routed = counts["dense_total"], counts["routed_expert_parameters"]
    weight_bytes = 1 if training["precision"] == "fp8" else 2
    w_dense = tp * pp * (dp if z == 3 else 1)
    w_expert = tp * pp * (dp if z == 3 else ep)
    g_dense = tp * pp * (dp if z >= 2 else 1)
    g_expert = tp * pp * (dp if z >= 2 else ep)
    o_dense = tp * pp * (dp if z >= 1 else 1)
    o_expert = tp * pp * (dp if z >= 1 else ep)
    weights = dense * weight_bytes / w_dense + routed * weight_bytes / w_expert
    grads = dense * GRAD_BYTES_PER_PARAM / g_dense + routed * GRAD_BYTES_PER_PARAM / g_expert
    optimizer = dense * OPTIMIZER_BYTES_PER_PARAM / o_dense + routed * OPTIMIZER_BYTES_PER_PARAM / o_expert
    layers_per_stage = spec.layers / pp
    tokens_per_rank = training["micro_batch_size"] * training["sequence_length"] / cp
    per_token_layer = _activation_bytes_per_token_layer(spec, tp)
    if training["activation_checkpointing"]:
        activations = tokens_per_rank * (per_token_layer + layers_per_stage * spec.hidden * 2)
    else:
        activations = tokens_per_rank * per_token_layer * layers_per_stage
    logits = min(tokens_per_rank, LOSS_CHUNK_TOKENS) * spec.vocab * 4 * 3
    workspace = WORKSPACE_BYTES
    # FSDP2 unshards the root (embeddings, head, final norm), decoder
    # blocks and bounded expert groups. Allow one adjacent block in flight
    # and matching gradient buffers. This is a working-set estimate.
    gather = 0
    if z == 3 and dp > 1 and tp == pp == cp == 1:
        root = counts["embedding"] + counts["lm_head"] + spec.hidden
        dense_ffn = 3 * spec.hidden * spec.intermediate if counts["dense_layers"] else 0
        moe_ffn = 0
        if spec.is_moe:
            width = spec.shared_intermediate + min(EXPERT_GROUP_SIZE, spec.experts) * spec.expert_intermediate
            moe_ffn = spec.hidden * (3 * width + spec.experts)
        block = counts["softmax_attention_per_layer"] + 2 * spec.hidden + max(dense_ffn, moe_ffn)
        gather = 2 * weight_bytes * (root + min(2, spec.layers) * block)
    tensors = weights + grads + optimizer + activations + logits + gather
    total = tensors * FRAGMENTATION + workspace
    capacity = accelerator["memory_gib"] * GIB
    usable = capacity * USABLE_FRACTION
    return {
        "strategy": {**strategy, "data": dp},
        "weights_bytes": int(round(weights)),
        "gradients_bytes": int(round(grads)),
        "optimizer_bytes": int(round(optimizer)),
        "activations_bytes": int(round(activations)),
        "logits_bytes": int(round(logits)),
        "gather_buffer_bytes": gather,
        "workspace_bytes": WORKSPACE_BYTES,
        "fragmentation_factor": FRAGMENTATION,
        "total_bytes": int(round(total)),
        "capacity_bytes": int(capacity),
        "usable_bytes": int(usable),
        "usable_fraction": USABLE_FRACTION,
        "utilization": round(total / usable, 4),
        "fits": total <= usable,
    }


def candidates(spec: ModelSpec, training: dict[str, Any], accelerator: dict[str, Any], world: int) -> list[dict[str, Any]]:
    """All valid parallel layouts for this world size, cheapest/most data-parallel first."""
    parallel = training["parallel"]
    fixed = None if parallel == "auto" else parallel
    tp_values, pp_values, cp_values, ep_values = _strategy_options(spec, training, world, fixed)
    counts = breakdown(spec)
    found = []
    for tp in tp_values:
        for pp in pp_values:
            for cp in cp_values:
                for ep in ep_values:
                    if not _valid_strategy(spec, world, tp, pp, cp, ep, training["sequence_length"]):
                        continue
                    memory = memory_for(spec, counts, training, accelerator, world,
                                        {"tensor": tp, "pipeline": pp, "expert": ep, "context": cp})
                    found.append(memory)
    if fixed:
        # Explicit values that cannot form any layout are a request error, not an infeasible plan.
        for key, value in fixed.items():
            if not any(m["strategy"][key] == value for m in found):
                raise ValueError(
                    f"parallel.{key}={value} cannot be formed on {world} devices for this model "
                    f"(check divisibility of layers, heads, experts and the sequence length).")
    found.sort(key=lambda m: (m["strategy"]["tensor"] * m["strategy"]["pipeline"] * m["strategy"]["context"] * m["strategy"]["expert"],
                              m["strategy"]["pipeline"], m["strategy"]["tensor"], m["strategy"]["context"], m["strategy"]["expert"]))
    return found


def _advice(memory: dict[str, Any], training: dict[str, Any], accelerator: dict[str, Any]) -> list[str]:
    tips = []
    if not training["activation_checkpointing"]:
        tips.append("Turn on activation_checkpointing to recompute layers instead of storing every activation.")
    if training["zero_stage"] < 3:
        tips.append("Use zero_stage 3 (FSDP) so weights, gradients and optimizer state are sharded across data-parallel ranks.")
    if training["precision"] == "bf16" and accelerator.get("fp8_tflops"):
        tips.append("A planning-only fp8 layout halves weight memory. The scratch trainer requires bf16.")
    if memory["strategy"]["pipeline"] == 1:
        tips.append("Increase cluster.nodes (more data-parallel shards) or set parallel.pipeline to divide layers across stages.")
    else:
        tips.append("Increase cluster.nodes, lower micro_batch_size or raise parallel.pipeline/tensor.")
    if memory["utilization"] > 1:
        tips.append(f"Estimated peak is {memory['utilization']:.2f}x the usable device memory; reduce per-device state or add devices.")
    return tips


def _blocked_runtime_plan(spec: ModelSpec, counts: dict[str, int], training: dict[str, Any], cluster: dict[str, Any]) -> dict[str, Any]:
    runtime = cluster["runtime"]
    warning = (f"Runtime '{runtime['id']}' is not a GPU training runtime. {runtime['note']}")
    return {
        "schema_version": SCHEMA_VERSION,
        "execution": {"status": "plan_only", "frontier_execution_ready": False, "blocking_gaps": blocking_gaps()},
        "model": {"name": spec.name, "spec": _spec_dict(spec), "breakdown": counts, "digest": spec_digest(spec),
                  "architecture_config": training_config(spec)},
        "training": training,
        "cluster": {**cluster, "total_gpus": 0},
        "parallel": None,
        "memory": None,
        "compute": None,
        "data": None,
        "checkpoints": None,
        "feasible": False,
        "warnings": [warning],
        "advice": [f"Use '{runtime['id']}' for the ModelAnvil control plane and pick a GPU runtime such as nebius, kubernetes, slurm, skypilot, runpod, colab or custom for training."]
                  if runtime["status"] == "control_plane" else [runtime["note"]],
    }


def _spec_dict(spec: ModelSpec) -> dict[str, Any]:
    from dataclasses import asdict
    return asdict(spec)


def plan_training(model: Any, training: dict[str, Any] | None = None,
                  cluster: dict[str, Any] | None = None) -> dict[str, Any]:
    """Compute the complete plan. Raises ValueError for an invalid request."""
    if training is not None and not isinstance(training, dict):
        raise ValueError("training must be an object.")
    if cluster is None or not isinstance(cluster, dict):
        raise ValueError("cluster must be an object with accelerator, nodes, gpus_per_node and runtime.")
    from modelanvil.runners.training.frontier.media import is_media_model, plan_media_training
    if is_media_model(model):
        return plan_media_training(model, training, cluster)
    raw_training = dict(training or {})
    spec, defaults = resolve_model(model, training=raw_training)
    if "tokens" not in raw_training and "tokens_per_active_param" in raw_training:
        defaults.pop("tokens", None)
    merged = {**defaults, **{key: value for key, value in raw_training.items() if value is not None}}
    normalized = normalize_training(merged, spec)
    shaped = normalize_cluster(cluster)
    accelerator, runtime, world = shaped["accelerator"], shaped["runtime"], shaped["world_size"]
    counts = breakdown(spec)

    if not runtime["can_train"]:
        return _blocked_runtime_plan(spec, counts, normalized, shaped)

    if normalized["precision"] == "fp8" and not accelerator.get("fp8_tflops"):
        raise ValueError(f"{accelerator['name']} has no FP8 compute; use precision 'bf16'.")
    if runtime["pilot_only"] and world > runtime["max_gpus_per_node"]:
        raise ValueError(f"Runtime '{runtime['id']}' allows at most {runtime['max_gpus_per_node']} GPU per node and no multi-node layout.")

    layouts = candidates(spec, normalized, accelerator, world)
    fitting = [m for m in layouts if m["fits"]]
    chosen = fitting[0] if fitting else min(layouts, key=lambda m: m["total_bytes"])
    strategy = chosen["strategy"]
    dp = strategy["data"]

    # Compute and time.
    sequence = normalized["sequence_length"]
    per_token = flops_per_token(spec, sequence)
    # Expert ranks route the same input tokens. Only distinct samples
    # contribute to the token budget, even with a replicated router.
    sample_replicas = dp // strategy["expert"]
    global_batch_tokens = normalized["micro_batch_size"] * normalized["gradient_accumulation_steps"] * sequence * sample_replicas
    steps = math.ceil(normalized["tokens"] / global_batch_tokens)
    processed_tokens = steps * global_batch_tokens
    model_flops = per_token * processed_tokens
    # Full activation checkpointing recomputes one forward pass per step: 3 passes become 4.
    recompute_factor = RECOMPUTE_FACTOR if normalized["activation_checkpointing"] else 1.0
    total_flops = int(round(model_flops * recompute_factor))
    peak_key = "fp8_tflops" if normalized["precision"] == "fp8" else "bf16_tflops"
    peak_flops = accelerator[peak_key] * 1e12
    effective_flops = world * peak_flops * normalized["mfu"]
    wall_seconds = total_flops / effective_flops if effective_flops > 0 else float("inf")
    wall_hours = wall_seconds / 3600.0
    gpu_hours = wall_hours * world
    cost = gpu_hours * shaped["hourly_rate_per_gpu"]
    energy_kwh = world * accelerator["power_watts"] / 1000.0 * wall_hours * PUE
    step_seconds = wall_seconds / steps

    # Data bandwidth and storage.
    token_bytes = 2 if spec.vocab <= 65_536 else 4
    tokens_per_second = processed_tokens / wall_seconds if wall_seconds > 0 else 0.0
    tokenized_bytes = normalized["tokens"] * token_bytes
    repeat = normalized["tokens"] / normalized["unique_tokens"]

    # Checkpoints.
    checkpoint_bytes = int(counts["total"] * ((1 if normalized["precision"] == "fp8" else 2) + OPTIMIZER_BYTES_PER_PARAM))
    write_seconds = checkpoint_bytes / (normalized["checkpoint_write_gbps"] * 1e9)
    if normalized["checkpoint_every_steps"] == 0:
        # Auto cadence: the requested interval, but never so often that synchronous saves
        # spend more than about 10% of wall time (a save should be at most 1/10 of the gap).
        target_seconds = max(normalized["checkpoint_every_minutes"] * 60.0, 10.0 * write_seconds)
        every_steps = max(1, min(steps, int(round(target_seconds / max(step_seconds, 1e-9)))))
    else:
        every_steps = min(steps, normalized["checkpoint_every_steps"])
    count = math.ceil(steps / every_steps)
    kept = min(count, normalized["checkpoint_retention"])
    overhead_seconds = count * write_seconds
    # Per-rank checkpoint bytes use the same dense/routed and ZeRO-stage shard
    # denominators as memory_for: weights plus optimizer state, no gradients.
    tp, pp, ep, z = strategy["tensor"], strategy["pipeline"], strategy["expert"], normalized["zero_stage"]
    weight_bytes = 1 if normalized["precision"] == "fp8" else 2
    dense_params, routed_params = counts["dense_total"], counts["routed_expert_parameters"]
    weight_dense_denom = max(1, tp * pp * (dp if z == 3 else 1))
    weight_expert_denom = max(1, tp * pp * (dp if z == 3 else ep))
    optimizer_dense_denom = max(1, tp * pp * (dp if z >= 1 else 1))
    optimizer_expert_denom = max(1, tp * pp * (dp if z >= 1 else ep))
    sharded_per_rank = (
        dense_params * weight_bytes / weight_dense_denom
        + routed_params * weight_bytes / weight_expert_denom
        + dense_params * OPTIMIZER_BYTES_PER_PARAM / optimizer_dense_denom
        + routed_params * OPTIMIZER_BYTES_PER_PARAM / optimizer_expert_denom
    )

    # Per-rank collective payload, distinct from network link utilization.
    # For FSDP2 (reshard after forward), even unrouted experts participate in
    # two bf16 all-gathers and one fp32 reduce-scatter per micro-batch.
    collective_bytes = None
    warnings: list[str] = []
    if z == 3 and tp == pp == ep == strategy["context"] == 1 and normalized["precision"] == "bf16":
        payload = counts["total"] * (2 * weight_bytes + GRAD_BYTES_PER_PARAM)
        collective_bytes = math.ceil(payload * normalized["gradient_accumulation_steps"] * (world - 1) / world)
        if world > 1:
            warnings.append(f"FSDP2 transfers about {collective_bytes / GIB:,.1f} GiB per GPU per step in collectives. "
                            "Time and cost use the requested compute utilization. Benchmark the interconnect before scaling.")
    rack_nodes = shaped.get("rack_nodes")
    if rack_nodes and shaped["nodes"] % rack_nodes:
        if rack_nodes == 18:
            warnings.append("Nodes form only a partial NVL72 domain (18 nodes per 72-GPU rack); expect degraded NVLink locality.")
        else:
            warnings.append(f"Nodes form only a partial rack domain ({rack_nodes} nodes per rack); expect degraded NVLink locality.")
    if runtime["pilot_only"]:
        warnings.append(f"'{runtime['id']}' is a single-node pilot runtime. {runtime['note']}")
    if strategy["expert"] > 1 and normalized["zero_stage"] == 3:
        warnings.append("With zero_stage 3, FSDP already shards routed expert weights across data-parallel ranks; expert parallelism adds routing cost without lowering the estimate.")
    if strategy["context"] > 1:
        warnings.append("Context parallelism keeps a full data-parallel shard group per sequence shard; it lowers activations per GPU, not weight state.")
    if count and overhead_seconds / wall_seconds > 0.05:
        warnings.append(f"Synchronous checkpoints take about {100 * overhead_seconds / wall_seconds:.1f}% of wall time; use asynchronous checkpointing or lower the cadence.")
    if normalized["mfu"] > 0.55:
        warnings.append("An MFU above 55% is optimistic; a frontier-scale run usually lands lower.")
    if repeat > 4:
        warnings.append(f"The plan repeats the unique corpus {repeat:.1f} times; expect diminishing returns and check for overfitting.")
    warnings.append("All numbers are planning estimates, not measurements. Speed, memory and cost must be verified on the rented hardware.")

    advice = [] if chosen["fits"] else _advice(chosen, normalized, accelerator)
    if chosen["fits"] and collective_bytes is not None:
        advice.append("The FSDP2 layout fits the memory estimate. Check measured peak memory, tokens per second and checkpoint writes on a trial run.")

    plan = {
        "schema_version": SCHEMA_VERSION,
        "execution": {"status": "plan_only", "frontier_execution_ready": False, "blocking_gaps": blocking_gaps()},
        "model": {"name": spec.name, "spec": _spec_dict(spec), "breakdown": counts, "digest": spec_digest(spec),
                  "architecture_config": training_config(spec)},
        "training": normalized,
        "cluster": {**shaped, "total_gpus": world},
        "parallel": {
            **strategy,
            "candidates_checked": len(layouts),
            "candidates_fitting": len(fitting),
            "layout": "auto" if normalized["parallel"] == "auto" else "explicit",
        },
        "memory": chosen,
        "compute": {
            "parameters_total": counts["total"],
            "parameters_active": counts["active"],
            "parameters_total_billion": round(counts["total"] / 1e9, 3),
            "parameters_active_billion": round(counts["active"] / 1e9, 3),
            "flops_per_token": per_token,
            "global_batch_tokens": global_batch_tokens,
            "sample_replicas": sample_replicas,
            "fsdp2_collective_bytes_per_rank_per_step": collective_bytes,
            "steps": steps,
            "tokens": normalized["tokens"],
            "tokens_processed": processed_tokens,
            "model_flops": model_flops,
            "recompute_factor": round(recompute_factor, 4),
            "total_flops": total_flops,
            "peak_flops_per_gpu": peak_flops,
            "effective_flops_per_second": round(effective_flops, 2),
            "mfu": normalized["mfu"],
            "wall_seconds": round(wall_seconds, 2),
            "wall_hours": round(wall_hours, 3),
            "wall_days": round(wall_hours / 24.0, 3),
            "gpu_hours": round(gpu_hours, 2),
            "cost_usd": round(cost, 2),
            "hourly_rate_per_gpu": shaped["hourly_rate_per_gpu"],
            "energy_kwh": round(energy_kwh, 2),
            "step_seconds": round(step_seconds, 4),
            "tokens_per_second": round(tokens_per_second, 2),
        },
        "data": {
            "tokens": normalized["tokens"],
            "unique_tokens": normalized["unique_tokens"],
            "repeat": round(repeat, 4),
            "token_bytes": token_bytes,
            "tokenized_bytes": tokenized_bytes,
            "tokenized_gib": round(tokenized_bytes / GIB, 2),
            "raw_text_gb_estimate": round(normalized["tokens"] * 4 / 1e9, 2),
            "required_tokens_per_second": round(tokens_per_second, 2),
            "required_read_gbps": round(tokens_per_second * token_bytes / 1e9, 3),
            "shards_1gib": math.ceil(tokenized_bytes / GIB),
            "note": "Raw text size assumes ~4 UTF-8 bytes per token; measure your tokenizer's fertility. Tokenized bytes assume uint16 tokens for vocab <= 65536 and uint32 above.",
        },
        "checkpoints": {
            "every_steps": every_steps,
            "every_minutes": round(every_steps * step_seconds / 60.0, 2),
            "count": count,
            "bytes_per_checkpoint": checkpoint_bytes,
            "gib_per_checkpoint": round(checkpoint_bytes / GIB, 2),
            "sharded_bytes_per_rank": int(round(sharded_per_rank)),
            "sharded_gib_per_rank": round(sharded_per_rank / GIB, 2),
            "write_seconds": round(write_seconds, 2),
            "retention": normalized["checkpoint_retention"],
            "storage_gib": round(kept * checkpoint_bytes / GIB, 2),
            "peak_storage_gib": round(min(count, kept + 1) * checkpoint_bytes / GIB, 2),
            "overhead_seconds": round(overhead_seconds, 2),
            "overhead_fraction": round(overhead_seconds / wall_seconds, 4),
            "max_lost_work_seconds": round(every_steps * step_seconds + write_seconds, 2),
            "includes": "weights plus FP32 master weights and AdamW moments; not gradients",
        },
        "feasible": bool(chosen["fits"]),
        "warnings": warnings,
        "advice": advice,
    }
    return plan


__all__ = [
    "SCHEMA_VERSION", "candidates", "memory_for", "normalize_cluster", "normalize_training", "plan_training",
]
