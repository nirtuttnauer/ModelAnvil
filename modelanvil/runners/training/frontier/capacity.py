"""Suggest the largest model a set of connected GPU runtimes can train.

For each cluster (runtime + accelerator + node count) the advisor binary-searches the
largest dense and mixture-of-experts architecture whose computed plan fits device
memory and, when given, stays inside a wall-time or cost ceiling. It uses the same
sizing and planning arithmetic as the rest of the frontier layer, so the suggestion
is a planning estimate and inherits every blocking gap before execution.
"""
from __future__ import annotations

import math
from typing import Any

from modelanvil.runners.training.frontier.planner import MAX_WORLD, normalize_cluster, plan_training
from modelanvil.runners.training.frontier.readiness import blocking_gaps
from modelanvil.runners.training.frontier.sizing import MAX_TARGET, MIN_TARGET, size_model

SCHEMA_VERSION = "modelanvil.frontier-capacity.v1"
CONSTRAINT_KEYS = {"precision", "sequence_length", "zero_stage", "activation_checkpointing", "mfu",
                   "max_wall_days", "max_cost_usd", "tokens_per_active_param", "context", "vocab", "active_fraction"}
TRAINING_CONSTRAINT_KEYS = ("precision", "sequence_length", "zero_stage", "activation_checkpointing", "mfu")
MAX_CLUSTERS = 12


def _clean_constraints(raw: Any) -> dict[str, Any]:
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError("constraints must be an object.")
    unknown = set(raw) - CONSTRAINT_KEYS
    if unknown:
        raise ValueError(f"Unknown capacity constraints: {', '.join(sorted(unknown))}.")
    clean: dict[str, Any] = {}
    for key in ("max_wall_days", "max_cost_usd", "tokens_per_active_param", "active_fraction"):
        value = raw.get(key)
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{key} must be a number.")
        if key == "max_wall_days" and not 0.001 <= value <= 36_500:
            raise ValueError("max_wall_days must be between 0.001 and 36,500.")
        if key == "max_cost_usd" and not 0 <= value <= 10 ** 12:
            raise ValueError("max_cost_usd must be between 0 and 1,000,000,000,000.")
        if key == "tokens_per_active_param" and not 0.1 <= value <= 10_000:
            raise ValueError("tokens_per_active_param must be between 0.1 and 10,000.")
        if key == "active_fraction" and not 0.005 <= value <= 1:
            raise ValueError("active_fraction must be between 0.005 and 1.")
        clean[key] = float(value) if key != "tokens_per_active_param" else float(value)
    for key in ("sequence_length", "zero_stage", "context", "vocab"):
        value = raw.get(key)
        if value is not None:
            if type(value) is not int:
                raise ValueError(f"{key} must be an integer.")
            clean[key] = value
    if "precision" in raw:
        if raw["precision"] not in ("bf16", "fp8"):
            raise ValueError("precision must be bf16 or fp8.")
        clean["precision"] = raw["precision"]
    if "activation_checkpointing" in raw:
        if type(raw["activation_checkpointing"]) is not bool:
            raise ValueError("activation_checkpointing must be true or false.")
        clean["activation_checkpointing"] = raw["activation_checkpointing"]
    if "zero_stage" in clean and not 0 <= clean["zero_stage"] <= 3:
        raise ValueError("zero_stage must be from 0 to 3.")
    if "sequence_length" in clean and not 128 <= clean["sequence_length"] <= 1_000_000:
        raise ValueError("sequence_length must be between 128 and 1,000,000.")
    if "context" in clean and not 512 <= clean["context"] <= 10_000_000:
        raise ValueError("context must be between 512 and 10,000,000.")
    if "vocab" in clean and not 256 <= clean["vocab"] <= 2_000_000:
        raise ValueError("vocab must be between 256 and 2,000,000.")
    if "context" in clean and "sequence_length" in clean and clean["sequence_length"] > clean["context"]:
        raise ValueError("sequence_length cannot exceed context.")
    return clean


def _evaluate(cluster: dict[str, Any], normalized: dict[str, Any], target: int, kind: str,
              constraints: dict[str, Any], context: int, cache: dict | None = None) -> dict[str, Any]:
    if cache is not None:
        key = (kind, target, context, tuple(sorted((k, str(v)) for k, v in constraints.items())))
        if key in cache:
            return cache[key]
        result = _evaluate_uncached(cluster, normalized, target, kind, constraints, context)
        cache[key] = result
        return result
    return _evaluate_uncached(cluster, normalized, target, kind, constraints, context)


def _evaluate_uncached(cluster: dict[str, Any], normalized: dict[str, Any], target: int, kind: str,
                       constraints: dict[str, Any], context: int) -> dict[str, Any]:
    sizing: dict[str, Any] = {"target_parameters": target, "kind": kind, "context": context}
    if "vocab" in constraints:
        sizing["vocab"] = constraints["vocab"]
    if kind == "moe" and "active_fraction" in constraints:
        sizing["active_fraction"] = constraints["active_fraction"]
    try:
        sized = size_model(**sizing)
    except ValueError as exc:
        return {"feasible": False, "reason": "sizing", "detail": str(exc)}
    training: dict[str, Any] = {key: constraints[key] for key in TRAINING_CONSTRAINT_KEYS if key in constraints}
    if "tokens_per_active_param" in constraints:
        training["tokens_per_active_param"] = constraints["tokens_per_active_param"]
    try:
        plan = plan_training(sized["spec"], training, cluster)
    except ValueError as exc:
        return {"feasible": False, "reason": "invalid", "detail": str(exc)}
    if not plan["feasible"]:
        return {"feasible": False, "reason": "memory", "sized": sized, "plan": plan, "training": training}
    if "max_wall_days" in constraints and plan["compute"]["wall_days"] > constraints["max_wall_days"]:
        return {"feasible": False, "reason": "wall_time", "sized": sized, "plan": plan, "training": training}
    if "max_cost_usd" in constraints and plan["compute"]["cost_usd"] > constraints["max_cost_usd"]:
        return {"feasible": False, "reason": "cost", "sized": sized, "plan": plan, "training": training}
    return {"feasible": True, "reason": None, "sized": sized, "plan": plan, "training": training}


def _describe(result: dict[str, Any], kind: str, target: int, limited_by: str) -> dict[str, Any]:
    sized, plan = result["sized"], result["plan"]
    # Tokens and rate are what the planner used; pass them back explicitly so the request reproduces the plan.
    training = {**result["training"], "tokens": plan["training"]["tokens"]}
    cluster = plan["cluster"]
    replay_cluster = {
        "accelerator": cluster["accelerator"]["id"], "runtime": cluster["runtime"]["id"],
        "nodes": cluster["nodes"], "gpus_per_node": cluster["gpus_per_node"],
        "hourly_rate_per_gpu": cluster["hourly_rate_per_gpu"],
    }
    if cluster.get("rack_nodes"):
        replay_cluster["rack_nodes"] = cluster["rack_nodes"]
    return {
        "kind": kind,
        "target_parameters": target,
        "actual_parameters": sized["actual_parameters"],
        "active_parameters": sized["active_parameters"],
        "limited_by": limited_by,
        "model": {
            "name": sized["spec"]["name"], "spec": sized["spec"], "breakdown": sized["breakdown"],
            "digest": sized["digest"], "actual_parameters": sized["actual_parameters"],
            "active_parameters": sized["active_parameters"], "relative_error": sized["relative_error"],
        },
        "plan_request": {"model": sized["spec"], "training": training, "cluster": replay_cluster},
        "summary": {
            "parallel": {key: plan["parallel"][key] for key in ("tensor", "pipeline", "expert", "context", "data")},
            "memory": {key: plan["memory"][key] for key in ("total_bytes", "usable_bytes", "utilization", "fits")},
            "compute": {key: plan["compute"][key] for key in (
                "parameters_total", "parameters_active", "tokens", "steps", "wall_days", "wall_hours",
                "gpu_hours", "cost_usd", "mfu", "tokens_per_second")},
            "checkpoints": {key: plan["checkpoints"][key] for key in (
                "every_steps", "count", "gib_per_checkpoint", "storage_gib", "overhead_fraction")},
        },
    }


def _largest(cluster: dict[str, Any], normalized: dict[str, Any], kind: str,
             constraints: dict[str, Any], context: int, cache: dict | None = None) -> tuple[dict[str, Any] | None, str]:
    """Binary-search the largest feasible target for one kind; returns (suggestion, limited_by)."""
    def evaluate(target: int) -> dict[str, Any]:
        return _evaluate(cluster, normalized, target, kind, constraints, context, cache)

    low = evaluate(MIN_TARGET)
    if not low["feasible"]:
        return None, low["reason"] or "infeasible"
    high = evaluate(MAX_TARGET)
    if high["feasible"]:
        return _describe(high, kind, MAX_TARGET, "ceiling"), "ceiling"
    best_target, best = MIN_TARGET, low
    lo, hi = MIN_TARGET, MAX_TARGET
    for _ in range(26):
        if hi / lo <= 1.01:
            break
        mid = int(round(math.sqrt(lo * hi)))
        result = evaluate(mid)
        if result["feasible"]:
            lo, best_target, best = mid, mid, result
        else:
            hi = mid
    # Sizing uses discrete widths, so probe a few points between the last fit and first miss.
    for step in range(1, 7):
        candidate = int(round(best_target * (hi / best_target) ** (step / 7)))
        if candidate <= best_target:
            continue
        result = evaluate(candidate)
        if result["feasible"]:
            best_target, best = candidate, result
        else:
            hi = candidate
    # Say what stops a slightly larger model.
    limited_by = "memory"
    for factor in (1.03, 1.1, 1.25, 1.5):
        candidate = min(MAX_TARGET, int(round(best_target * factor)))
        if candidate <= best_target:
            limited_by = "ceiling"
            break
        result = evaluate(candidate)
        if result["feasible"]:
            best_target, best = candidate, result
            limited_by = "ceiling" if candidate >= MAX_TARGET else "memory"
        else:
            limited_by = result["reason"] or "memory"
            break
    return _describe(best, kind, best_target, limited_by), limited_by


def suggest_capacity(clusters: list[dict[str, Any]], *, constraints: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return the largest dense and MoE model each cluster can train, and the best overall."""
    if not isinstance(clusters, list) or not clusters or len(clusters) > MAX_CLUSTERS:
        raise ValueError(f"Give 1-{MAX_CLUSTERS} connected clusters.")
    clean = _clean_constraints(constraints)
    sequence = clean.get("sequence_length")
    context = clean.get("context") or max(8192, sequence or 8192)
    if sequence and sequence > context:
        raise ValueError("sequence_length cannot exceed context.")
    rows = []
    for index, cluster in enumerate(clusters):
        if not isinstance(cluster, dict):
            raise ValueError(f"Cluster {index} must be an object.")
        label = cluster.get("label")
        definition = {key: value for key, value in cluster.items() if key != "label"}
        shaped = normalize_cluster(definition)
        if not shaped["runtime"]["can_train"]:
            raise ValueError(f"Cluster {index}: runtime '{shaped['runtime']['id']}' is not a GPU training runtime. {shaped['runtime']['note']}")
        if shaped["world_size"] > MAX_WORLD:
            raise ValueError(f"Cluster {index} exceeds {MAX_WORLD} GPUs.")
        cache: dict = {}
        dense, dense_by = _largest(definition, shaped, "dense", clean, context, cache)
        moe, moe_by = _largest(definition, shaped, "moe", clean, context, cache)
        largest = None
        for candidate in (dense, moe):
            if candidate is not None and (largest is None or candidate["target_parameters"] > largest["target_parameters"]):
                largest = candidate
        memory_max = None
        if clean.get("max_wall_days") is not None or clean.get("max_cost_usd") is not None:
            memory_max = _memory_max(definition, shaped, "dense", clean, context, cache)
        rows.append({
            "index": index,
            "label": label if isinstance(label, str) and label.strip() else f"{shaped['runtime']['name']} ({shaped['nodes']} x {shaped['gpus_per_node']} x {shaped['accelerator']['name']})",
            "runtime": shaped["runtime"]["id"],
            "accelerator": shaped["accelerator"]["id"],
            "nodes": shaped["nodes"],
            "gpus_per_node": shaped["gpus_per_node"],
            "world_size": shaped["world_size"],
            "hourly_rate_per_gpu": shaped["hourly_rate_per_gpu"],
            "largest_dense": dense,
            "largest_moe": moe,
            "memory_only_max_dense": _describe(*memory_max, "memory") if memory_max is not None else None,
            "limited_by": {"dense": dense_by, "moe": moe_by},
        })
    overall = None
    for row in rows:
        for kind in ("dense", "moe"):
            candidate = row[f"largest_{kind}"]
            if candidate is not None and (overall is None or candidate["target_parameters"] > overall["target_parameters"]):
                overall = {**candidate, "cluster_index": row["index"], "cluster_label": row["label"]}
    return {
        "schema_version": SCHEMA_VERSION,
        "constraints": clean,
        "clusters": rows,
        "recommendation": None if overall is None else {
            "cluster_index": overall["cluster_index"], "cluster_label": overall["cluster_label"],
            "kind": overall["kind"], "target_parameters": overall["target_parameters"],
            "model_name": overall["model"]["name"], "spec": overall["model"]["spec"],
            "active_parameters": overall["model"]["active_parameters"],
            "summary": overall["summary"], "limited_by": overall["limited_by"],
            "plan_request": overall["plan_request"],
        },
        "execution": {"status": "plan_only", "frontier_execution_ready": False, "blocking_gaps": blocking_gaps()},
        "notes": [
            "Sizes are planning estimates from the same memory and FLOPs model as saved plans, not benchmarks.",
            "Without max_wall_days or max_cost_usd the limit is device memory for a Chinchilla-style token budget (tokens_per_active_param).",
            "A frontier run needs the missing trainer, corpus, tokenizer and recovery stages listed in execution.blocking_gaps.",
        ],
    }


def _memory_max(cluster: dict[str, Any], normalized: dict[str, Any], kind: str, constraints: dict[str, Any],
                context: int, cache: dict | None = None):
    """Largest target ignoring wall-time and cost limits (pure memory ceiling), or None if even MIN_TARGET fails."""
    relaxed = {key: value for key, value in constraints.items() if key not in ("max_wall_days", "max_cost_usd")}
    low = _evaluate(cluster, normalized, MIN_TARGET, kind, relaxed, context, cache)
    if not low["feasible"]:
        return None
    lo, hi = MIN_TARGET, MAX_TARGET
    best = low
    for _ in range(26):
        if hi / lo <= 1.01:
            break
        mid = int(round(math.sqrt(lo * hi)))
        result = _evaluate(cluster, normalized, mid, kind, relaxed, context, cache)
        if result["feasible"]:
            lo, best = mid, result
        else:
            hi = mid
    return best, kind, lo


__all__ = ["CONSTRAINT_KEYS", "MAX_CLUSTERS", "SCHEMA_VERSION", "suggest_capacity"]
