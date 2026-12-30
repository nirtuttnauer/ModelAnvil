"""Reshard saved distributed checkpoints to a different world or tensor-parallel layout.

Supports three storage layouts whose state can be split/merged without changing model
semantics:

- ``fsdp``: flat parameter shards and flat optimizer moments are concatenated (padding
  stripped), then re-split and re-padded for the target world size; metadata, per-shard
  SHA-256 checksums and the metadata digest are rewritten.
- ``ddp``: the single replicated payload is unchanged; metadata world/dp sizes, shard
  hashes and digest are rewritten.
- ``tensor``: full weights and optimizer moments are reconstructed from the canonical
  source tensor-parallel shards using each module's column/row-parallel sharding rule,
  then sliced for the target tensor-parallel layout and duplicated across target
  data-parallel replicas.
- ``pipeline`` (TP=1): stage weights and optimizer moments are mapped to canonical global
  parameter names, then repartitioned across the target pipeline stages (including
  tied embedding/output names and MoE layers), with rebuilt target optimizer state and
  duplicated DP replicas.

Context/expert, combined TP+PP, or cross-strategy resharding and online elastic failure
recovery are not implemented here. This is an explicit offline checkpoint operation,
not online node-failure recovery.
"""
from __future__ import annotations

import copy
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

CHECKPOINT_FORMAT = "modelanvil.frontier-sharded-checkpoint.v1"
SUPPORTED_STRATEGIES = ("ddp", "fsdp", "tensor", "pipeline")
MAX_WORLD = 4096


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _metadata_digest(metadata: dict[str, Any]) -> str:
    body = {key: value for key, value in metadata.items() if key != "digest"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _load_metadata(folder: Path) -> dict[str, Any]:
    path = folder / "metadata.json"
    if not path.is_file():
        raise ValueError(f"Checkpoint metadata not found: {path}")
    try:
        metadata = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, UnicodeDecodeError):
        raise ValueError("Checkpoint metadata is not valid JSON.") from None
    if (not isinstance(metadata, dict) or metadata.get("format") != CHECKPOINT_FORMAT
            or metadata.get("digest") != _metadata_digest(metadata)):
        raise ValueError("Checkpoint metadata digest mismatch or wrong format.")
    shards = metadata.get("shards")
    world = metadata.get("world_size")
    if (not isinstance(shards, list) or not shards or type(world) is not int or world < 1
            or type(metadata.get("dp_size", world)) is not int):
        raise ValueError("Checkpoint metadata shard list does not match its world size.")
    seen_ranks = set()
    for entry in shards:
        if (not isinstance(entry, dict) or type(entry.get("rank")) is not int
                or entry["rank"] < 0 or entry["rank"] >= metadata["world_size"]
                or not isinstance(entry.get("file"), str) or "/" in entry["file"] or "\\" in entry["file"]
                or entry["file"].startswith(".") or entry["rank"] in seen_ranks):
            raise ValueError("Checkpoint metadata has an invalid shard entry.")
        seen_ranks.add(entry["rank"])
    return metadata


def _verify_source_shards(folder: Path, metadata: dict[str, Any]) -> None:
    for entry in metadata["shards"]:
        path = folder / entry["file"]
        if not path.is_file():
            raise ValueError(f"Checkpoint shard is missing: {entry['file']}")
        if path.stat().st_size != entry.get("bytes") or _sha256_file(path) != entry.get("sha256"):
            raise ValueError(f"Checkpoint shard checksum mismatch: {entry['file']}")


def _write_metadata(folder: Path, metadata: dict[str, Any]) -> dict[str, Any]:
    metadata["digest"] = _metadata_digest(metadata)
    temporary = folder / "metadata.json.tmp"
    temporary.write_text(json.dumps(metadata, sort_keys=True, indent=2))
    temporary.replace(folder / "metadata.json")
    return metadata


def _check_world_size(world_size: Any) -> int:
    if type(world_size) is not int or not 1 <= world_size <= MAX_WORLD:
        raise ValueError(f"world_size must be an integer from 1 to {MAX_WORLD}.")
    return world_size


def _reshard_ddp(source: Path, output: Path, metadata: dict[str, Any], target_world: int) -> dict[str, Any]:
    if len(metadata["shards"]) != 1:
        raise ValueError("A DDP checkpoint must have exactly one replica shard file.")
    source_entry = metadata["shards"][0]
    source_path = source / source_entry["file"]
    if not source_path.is_file():
        raise ValueError(f"Checkpoint shard is missing: {source_entry['file']}")
    if source_path.stat().st_size != source_entry.get("bytes") or _sha256_file(source_path) != source_entry.get("sha256"):
        raise ValueError(f"Checkpoint shard checksum mismatch: {source_entry['file']}")
    target_name = "rank-0.pt"
    temporary = output / (target_name + ".tmp")
    shutil.copyfile(source_path, temporary)
    temporary.replace(output / target_name)
    updated = copy.deepcopy(metadata)
    updated["world_size"] = target_world
    updated["dp_size"] = target_world
    updated["shards"] = [{"rank": 0, "file": target_name, "sha256": _sha256_file(output / target_name),
                          "bytes": (output / target_name).stat().st_size}]
    return _write_metadata(output, updated)


def _reshard_fsdp(source: Path, output: Path, metadata: dict[str, Any], target_world: int) -> dict[str, Any]:
    try:
        import torch
    except ImportError:
        raise ValueError("PyTorch is required to reshard FSDP checkpoints.") from None
    source_world = metadata["world_size"]
    shard_size = metadata.get("shard_size")
    total = metadata.get("total_numel")
    padded = shard_size * source_world if type(shard_size) is int else None
    if type(shard_size) is not int or type(total) is not int or shard_size <= 0 or total <= 0:
        raise ValueError("Checkpoint metadata has an invalid FSDP shard layout.")
    entries = {entry["rank"]: entry for entry in metadata["shards"]}
    if len(entries) != source_world:
        raise ValueError("Checkpoint metadata shard list does not match its FSDP world size.")
    shards, means, variances, steps, param_groups = [], [], [], [], None
    for rank in range(source_world):
        entry = entries.get(rank)
        if entry is None:
            raise ValueError("Checkpoint metadata is missing an FSDP rank shard entry.")
        path = source / entry["file"]
        if not path.is_file():
            raise ValueError(f"Checkpoint shard is missing: {entry['file']}")
        if path.stat().st_size != entry.get("bytes") or _sha256_file(path) != entry.get("sha256"):
            raise ValueError(f"Checkpoint shard checksum mismatch: {entry['file']}")
        try:
            payload = torch.load(path, map_location="cpu", weights_only=True)
        except Exception:
            raise ValueError(f"Checkpoint shard is unreadable: {entry['file']}") from None
        if (not isinstance(payload, dict) or payload.get("format") != CHECKPOINT_FORMAT
                or payload.get("strategy") != "fsdp" or payload.get("rank") != rank
                or payload.get("world_size") != source_world):
            raise ValueError("Checkpoint shard identity mismatch.")
        shard = payload.get("shard")
        if not torch.is_tensor(shard) or shard.ndim != 1 or shard.numel() != shard_size:
            raise ValueError("Checkpoint FSDP shard tensor does not match metadata shard size.")
        if payload.get("padded", padded) != padded or payload.get("total_numel", total) != total:
            raise ValueError("Checkpoint FSDP shard layout metadata mismatch.")
        optimizer = payload.get("optimizer")
        state = optimizer.get("state") if isinstance(optimizer, dict) else None
        groups = optimizer.get("param_groups") if isinstance(optimizer, dict) else None
        if not isinstance(state, dict) or set(state) != {0} or not isinstance(groups, list) or len(groups) != 1:
            raise ValueError("Checkpoint FSDP optimizer state is not a single flat parameter state.")
        first = state[0]
        mean, variance, step = first.get("exp_avg"), first.get("exp_avg_sq"), first.get("step")
        if (not torch.is_tensor(mean) or not torch.is_tensor(variance) or mean.shape != shard.shape
                or variance.shape != shard.shape or step is None):
            raise ValueError("Checkpoint FSDP optimizer moments do not match the shard shape.")
        shards.append(shard.double())
        means.append(mean.double())
        variances.append(variance.double())
        steps.append(step)
        if param_groups is None:
            param_groups = copy.deepcopy(groups)
    flat = torch.cat(shards)[:total]
    mean_flat = torch.cat(means)[:total]
    variance_flat = torch.cat(variances)[:total]
    target_shard = -(-total // target_world)
    target_padded = target_shard * target_world

    def pad(tensor):
        if target_padded > total:
            return torch.cat([tensor, torch.zeros(target_padded - total, dtype=tensor.dtype)])
        return tensor

    flat, mean_flat, variance_flat = pad(flat), pad(mean_flat), pad(variance_flat)
    group = copy.deepcopy(param_groups[0])
    group["params"] = [0]
    files = []
    for rank in range(target_world):
        start, stop = rank * target_shard, (rank + 1) * target_shard
        extra = {key: copy.deepcopy(value) for key, value in steps[0].items() if key not in ("exp_avg", "exp_avg_sq", "step")} if isinstance(steps[0], dict) else {}
        step_value = copy.deepcopy(steps[0])
        state = {"exp_avg": mean_flat[start:stop].to(dtype=torch.float32).clone(),
                 "exp_avg_sq": variance_flat[start:stop].to(dtype=torch.float32).clone(),
                 "step": step_value}
        payload = {"format": CHECKPOINT_FORMAT, "strategy": "fsdp", "rank": rank, "world_size": target_world,
                   "shard_size": target_shard, "total_numel": total, "padded": target_padded,
                   "shard": flat[start:stop].to(dtype=torch.float32).clone(),
                   "optimizer": {"state": {0: {**extra, **state}}, "param_groups": [group]}}
        filename = f"rank-{rank}.pt"
        temporary = output / (filename + ".tmp")
        torch.save(payload, temporary)
        temporary.replace(output / filename)
        files.append({"rank": rank, "file": filename, "sha256": _sha256_file(output / filename),
                      "bytes": (output / filename).stat().st_size})
    updated = copy.deepcopy(metadata)
    updated.update({"world_size": target_world, "dp_size": target_world, "shard_size": target_shard,
                    "total_numel": total, "padded": target_padded, "shards": files})
    return _write_metadata(output, updated)


def _tensor_merge(parts: list[Any], kind: str) -> Any:
    import torch
    if kind == "column":
        return torch.cat(parts, dim=0)
    if kind == "row":
        return torch.cat(parts, dim=1)
    return parts[0]


def _tensor_split(tensor: Any, kind: str, target_tp: int, target_rank: int) -> Any:
    if kind == "column":
        return tensor.chunk(target_tp, dim=0)[target_rank]
    if kind == "row":
        return tensor.chunk(target_tp, dim=1)[target_rank]
    return tensor


def _reshard_tensor(source: Path, output: Path, metadata: dict[str, Any], target_world: int,
                    target_tp: int | None) -> dict[str, Any]:
    try:
        import torch
    except ImportError:
        raise ValueError("PyTorch is required to reshard tensor-parallel checkpoints.") from None
    from modelanvil.runners.training.frontier.distributed import (
        ColumnParallelLinear,
        GPT,
        RowParallelLinear,
    )
    source_tp = metadata.get("tp_size")
    source_dp = metadata.get("dp_size")
    if (type(source_tp) is not int or source_tp < 2 or type(source_dp) is not int or source_dp < 1
            or metadata.get("world_size") != source_tp * source_dp):
        raise ValueError("Checkpoint metadata has an invalid tensor-parallel layout.")
    resolved_tp = source_tp if target_tp is None else target_tp
    if type(resolved_tp) is not int or not 2 <= resolved_tp <= MAX_WORLD:
        raise ValueError(f"tp_size must be an integer from 2 to {MAX_WORLD} for tensor checkpoint resharding.")
    if target_world % resolved_tp:
        raise ValueError("world_size must be divisible by tp_size for tensor checkpoint resharding.")
    target_dp = target_world // resolved_tp
    model_config = metadata.get("model_config")
    if not isinstance(model_config, dict):
        raise ValueError("Checkpoint metadata is missing model_config for tensor resharding.")
    entries = {entry["rank"]: entry for entry in metadata["shards"]}
    if len(entries) != metadata["world_size"]:
        raise ValueError("Checkpoint metadata shard list does not match its tensor-parallel world size.")
    payloads = []
    for tp_rank in range(source_tp):
        entry = entries.get(tp_rank)
        if entry is None:
            raise ValueError("Checkpoint metadata is missing a tensor-parallel rank shard entry.")
        path = source / entry["file"]
        if not path.is_file():
            raise ValueError(f"Checkpoint shard is missing: {entry['file']}")
        if path.stat().st_size != entry.get("bytes") or _sha256_file(path) != entry.get("sha256"):
            raise ValueError(f"Checkpoint shard checksum mismatch: {entry['file']}")
        try:
            payload = torch.load(path, map_location="cpu", weights_only=True)
        except Exception:
            raise ValueError(f"Checkpoint shard is unreadable: {entry['file']}") from None
        if (not isinstance(payload, dict) or payload.get("format") != CHECKPOINT_FORMAT
                or payload.get("strategy") != "tensor" or payload.get("rank") != tp_rank
                or payload.get("world_size") != metadata["world_size"]):
            raise ValueError("Checkpoint shard identity mismatch.")
        payloads.append(payload)
    source_model = GPT(model_config, tp_size=source_tp, tp_rank=0)
    source_keys = list(source_model.state_dict().keys())

    def kind_for(name: str) -> str:
        owner = source_model.get_submodule(name.rsplit(".", 1)[0])
        if isinstance(owner, ColumnParallelLinear):
            return "column"
        if isinstance(owner, RowParallelLinear):
            return "row"
        return "replicated"

    kinds = {name: kind_for(name) for name in source_keys}
    for payload in payloads:
        model_state = payload.get("model")
        if not isinstance(model_state, dict) or set(model_state) != set(source_keys):
            raise ValueError("Checkpoint tensor-parallel model state is incomplete.")
    full_weights = {name: _tensor_merge([payload["model"][name] for payload in payloads], kinds[name])
                    for name in source_keys}
    source_states = []
    for payload in payloads:
        optimizer = payload.get("optimizer")
        if (not isinstance(optimizer, dict) or not isinstance(optimizer.get("state"), dict)
                or not isinstance(optimizer.get("param_groups"), list) or not optimizer["param_groups"]):
            raise ValueError("Checkpoint optimizer state is malformed.")
        source_states.append(optimizer)
    if any(set(state["state"]) != set(source_states[0]["state"]) for state in source_states[1:]):
        raise ValueError("Checkpoint optimizer states differ across tensor-parallel ranks.")
    param_names = [name for name, _ in source_model.named_parameters()]
    full_moments: dict[int, dict[str, Any]] = {}
    for index in sorted(source_states[0]["state"]):
        if type(index) is not int or not 0 <= index < len(param_names):
            raise ValueError("Checkpoint optimizer state refers to an unknown parameter index.")
        name = param_names[index]
        kind = kinds[name]
        sample = source_states[0]["state"][index]
        if not isinstance(sample, dict):
            raise ValueError("Checkpoint optimizer state entry is malformed.")
        entry: dict[str, Any] = {}
        for key, value in sample.items():
            if torch.is_tensor(value):
                parts = [state["state"][index].get(key) for state in source_states]
                if any(not torch.is_tensor(part) or part.shape != parts[0].shape for part in parts):
                    raise ValueError("Checkpoint optimizer moment shapes differ across tensor-parallel ranks.")
                entry[key] = parts[0].clone() if value.ndim == 0 else _tensor_merge(parts, kind)
            else:
                entry[key] = copy.deepcopy(value)
        full_moments[index] = entry
    files = []
    for target_tp_rank in range(resolved_tp):
        target_model = GPT(model_config, tp_size=resolved_tp, tp_rank=target_tp_rank)
        target_state = target_model.state_dict()
        if set(target_state) != set(source_keys):
            raise ValueError("Target tensor-parallel model layout does not match the checkpoint architecture.")
        model_local = {}
        for name, expected in target_state.items():
            local = _tensor_split(full_weights[name], kinds[name], resolved_tp, target_tp_rank)
            if tuple(local.shape) != tuple(expected.shape):
                raise ValueError(f"Checkpoint tensor shape does not match target tensor-parallel layout for {name}.")
            model_local[name] = local.to(dtype=expected.dtype).clone()
        target_param_names = [name for name, _ in target_model.named_parameters()]
        if target_param_names != param_names:
            raise ValueError("Target tensor-parallel parameter order does not match the checkpoint.")
        state_local = {}
        for index, full_entry in full_moments.items():
            kind = kinds[param_names[index]]
            state_local[index] = {
                key: (value.clone() if value.ndim == 0
                      else _tensor_split(value, kind, resolved_tp, target_tp_rank).clone())
                      if torch.is_tensor(value) else copy.deepcopy(value)
                for key, value in full_entry.items()
            }
        for dp_rank in range(target_dp):
            target_rank = dp_rank * resolved_tp + target_tp_rank
            payload = {"format": CHECKPOINT_FORMAT, "strategy": "tensor", "rank": target_rank,
                       "world_size": target_world, "tp_size": resolved_tp, "dp_size": target_dp,
                       "optimizer": {"state": state_local, "param_groups": copy.deepcopy(source_states[0]["param_groups"])},
                       "model": {name: tensor.clone() for name, tensor in model_local.items()}}
            filename = f"rank-{target_rank}.pt"
            temporary = output / (filename + ".tmp")
            torch.save(payload, temporary)
            temporary.replace(output / filename)
            files.append({"rank": target_rank, "file": filename, "sha256": _sha256_file(output / filename),
                          "bytes": (output / filename).stat().st_size})
    files.sort(key=lambda item: item["rank"])
    updated = copy.deepcopy(metadata)
    updated.update({"world_size": target_world, "tp_size": resolved_tp, "dp_size": target_dp, "shards": files})
    return _write_metadata(output, updated)


def _pipeline_canonical_name(name: str, layer_indices: list[int]) -> str:
    if name.startswith("layers."):
        parts = name.split(".")
        return ".".join(["layers", str(layer_indices[int(parts[1])])] + parts[2:])
    return name


def _reshard_pipeline(source: Path, output: Path, metadata: dict[str, Any], target_world: int,
                      target_pp: int | None) -> dict[str, Any]:
    try:
        import torch
    except ImportError:
        raise ValueError("PyTorch is required to reshard pipeline checkpoints.") from None
    from modelanvil.runners.training.frontier.distributed import PipelineStage
    source_pp = metadata.get("pp_size")
    source_dp = metadata.get("dp_size")
    if (type(source_pp) is not int or source_pp < 2 or type(source_dp) is not int or source_dp < 1
            or metadata.get("world_size") != source_pp * source_dp):
        raise ValueError("Checkpoint metadata has an invalid pipeline-parallel layout.")
    resolved_pp = source_pp if target_pp is None else target_pp
    if type(resolved_pp) is not int or not 2 <= resolved_pp <= 512:
        raise ValueError("pp_size must be an integer from 2 to 512 for pipeline checkpoint resharding.")
    if target_world % resolved_pp:
        raise ValueError("world_size must be divisible by pp_size for pipeline checkpoint resharding.")
    target_dp = target_world // resolved_pp
    model_config = metadata.get("model_config")
    if not isinstance(model_config, dict) or type(model_config.get("layers")) is not int:
        raise ValueError("Checkpoint metadata is missing model_config for pipeline resharding.")
    if model_config["layers"] < resolved_pp:
        raise ValueError("Pipeline parallelism needs at least as many layers as stages.")
    entries = {entry["rank"]: entry for entry in metadata["shards"]}
    if len(entries) != metadata["world_size"]:
        raise ValueError("Checkpoint metadata shard list does not match its pipeline-parallel world size.")
    stage_data = []
    canonical_weights: dict[str, Any] = {}
    canonical_moments: dict[str, dict[str, Any]] = {}
    first_groups = None
    for stage in range(source_pp):
        entry = entries.get(stage)
        if entry is None:
            raise ValueError("Checkpoint metadata is missing a pipeline stage shard entry.")
        path = source / entry["file"]
        if not path.is_file():
            raise ValueError(f"Checkpoint shard is missing: {entry['file']}")
        if path.stat().st_size != entry.get("bytes") or _sha256_file(path) != entry.get("sha256"):
            raise ValueError(f"Checkpoint shard checksum mismatch: {entry['file']}")
        try:
            payload = torch.load(path, map_location="cpu", weights_only=True)
        except Exception:
            raise ValueError(f"Checkpoint shard is unreadable: {entry['file']}") from None
        if (not isinstance(payload, dict) or payload.get("format") != CHECKPOINT_FORMAT
                or payload.get("strategy") != "pipeline" or payload.get("rank") != stage
                or payload.get("world_size") != metadata["world_size"]
                or payload.get("pp_size", source_pp) != source_pp):
            raise ValueError("Checkpoint shard identity mismatch.")
        model = PipelineStage(model_config, stage, source_pp, seed=0)
        expected_model = model.state_dict()
        local_model = payload.get("model")
        if not isinstance(local_model, dict) or set(local_model) != set(expected_model):
            raise ValueError("Checkpoint pipeline stage model state is incomplete.")
        for local_name, tensor in local_model.items():
            if not torch.is_tensor(tensor) or tuple(tensor.shape) != tuple(expected_model[local_name].shape):
                raise ValueError("Checkpoint pipeline parameter shape mismatch.")
            canonical = _pipeline_canonical_name(local_name, model.layer_indices)
            if canonical in canonical_weights:
                raise ValueError("Checkpoint pipeline stages duplicate a parameter.")
            canonical_weights[canonical] = tensor
        optimizer = payload.get("optimizer")
        if (not isinstance(optimizer, dict) or not isinstance(optimizer.get("state"), dict)
                or not isinstance(optimizer.get("param_groups"), list) or len(optimizer["param_groups"]) != 1):
            raise ValueError("Checkpoint pipeline optimizer state is malformed.")
        if first_groups is None:
            first_groups = optimizer["param_groups"]
        parameter_names = [name for name, _ in model.named_parameters()]
        for index, entry_state in optimizer["state"].items():
            if type(index) is not int or not 0 <= index < len(parameter_names):
                raise ValueError("Checkpoint pipeline optimizer state refers to an unknown parameter index.")
            if not isinstance(entry_state, dict):
                raise ValueError("Checkpoint pipeline optimizer state entry is malformed.")
            canonical = _pipeline_canonical_name(parameter_names[index], model.layer_indices)
            if canonical in canonical_moments:
                raise ValueError("Checkpoint pipeline stages duplicate optimizer state for a parameter.")
            canonical_moments[canonical] = entry_state
        stage_data.append(payload)
    target_stages = []
    for stage in range(resolved_pp):
        target_model = PipelineStage(model_config, stage, resolved_pp, seed=0)
        expected_model = target_model.state_dict()
        local_model = {}
        for local_name, expected in expected_model.items():
            canonical = _pipeline_canonical_name(local_name, target_model.layer_indices)
            if canonical not in canonical_weights:
                raise ValueError(f"Checkpoint is missing pipeline parameter {canonical}.")
            tensor = canonical_weights[canonical]
            if tuple(tensor.shape) != tuple(expected.shape):
                raise ValueError(f"Checkpoint tensor shape does not match target pipeline layout for {local_name}.")
            local_model[local_name] = tensor.to(dtype=expected.dtype).clone()
        parameter_names = [name for name, _ in target_model.named_parameters()]
        group = copy.deepcopy(first_groups[0])
        group["params"] = list(range(len(parameter_names)))
        state_local = {}
        for index, local_name in enumerate(parameter_names):
            canonical = _pipeline_canonical_name(local_name, target_model.layer_indices)
            if canonical in canonical_moments:
                state_local[index] = {
                    key: (value.clone() if torch.is_tensor(value) else copy.deepcopy(value))
                    for key, value in canonical_moments[canonical].items()
                }
        target_stages.append({"model": local_model,
                              "optimizer": {"state": state_local, "param_groups": [group]}})
    files = []
    for dp_rank in range(target_dp):
        for stage in range(resolved_pp):
            rank = dp_rank * resolved_pp + stage
            payload = {"format": CHECKPOINT_FORMAT, "strategy": "pipeline", "rank": rank,
                       "world_size": target_world, "pp_size": resolved_pp, "dp_size": target_dp,
                       "optimizer": target_stages[stage]["optimizer"],
                       "model": {name: tensor.clone() for name, tensor in target_stages[stage]["model"].items()}}
            filename = f"rank-{rank}.pt"
            temporary = output / (filename + ".tmp")
            torch.save(payload, temporary)
            temporary.replace(output / filename)
            files.append({"rank": rank, "file": filename, "sha256": _sha256_file(output / filename),
                          "bytes": (output / filename).stat().st_size})
    files.sort(key=lambda item: item["rank"])
    updated = copy.deepcopy(metadata)
    updated.update({"world_size": target_world, "pp_size": resolved_pp, "dp_size": target_dp, "shards": files})
    return _write_metadata(output, updated)


def reshard_checkpoint(source_dir: str | Path, output_dir: str | Path, *, world_size: int,
                       tp_size: int | None = None, pp_size: int | None = None) -> dict[str, Any]:
    """Rewrite a DDP, FSDP, tensor or pipeline checkpoint for a new world/layout and return metadata summary."""
    target_world = _check_world_size(world_size)
    source = Path(source_dir)
    output = Path(output_dir)
    if not source.is_dir():
        raise ValueError("Source checkpoint directory not found.")
    if source.resolve() == output.resolve():
        raise ValueError("output_dir must differ from the source checkpoint directory.")
    metadata = _load_metadata(source)
    strategy = metadata.get("strategy")
    if strategy not in SUPPORTED_STRATEGIES:
        raise ValueError(
            f"Checkpoint resharding is implemented for {', '.join(SUPPORTED_STRATEGIES)} strategies; "
            f"strategy '{strategy}' is not supported yet.")
    if metadata.get("cp_size", 1) != 1 or metadata.get("ep_size", 1) != 1:
        raise ValueError("Checkpoint resharding does not support context or expert-parallel layouts yet.")
    output.mkdir(parents=True, exist_ok=True)
    if strategy == "pipeline":
        if metadata.get("tp_size", 1) != 1:
            raise ValueError("Checkpoint resharding does not support combined TP+pipeline layouts yet.")
        if tp_size not in (None, 1):
            raise ValueError("tp_size only applies to tensor checkpoints.")
        updated = _reshard_pipeline(source, output, metadata, target_world, pp_size)
    elif strategy == "tensor":
        if metadata.get("pp_size", 1) != 1:
            raise ValueError("Checkpoint resharding does not support combined TP+pipeline layouts yet.")
        if pp_size not in (None, 1):
            raise ValueError("pp_size only applies to pipeline checkpoints.")
        updated = _reshard_tensor(source, output, metadata, target_world, tp_size)
    else:
        if metadata.get("tp_size", 1) != 1 or metadata.get("pp_size", 1) != 1:
            raise ValueError("Checkpoint resharding does not support model-parallel layouts for this strategy yet.")
        if tp_size not in (None, 1):
            raise ValueError("tp_size only applies to tensor checkpoints.")
        if pp_size not in (None, 1):
            raise ValueError("pp_size only applies to pipeline checkpoints.")
        if strategy == "ddp":
            _verify_source_shards(source, metadata)
            updated = _reshard_ddp(source, output, metadata, target_world)
        else:
            updated = _reshard_fsdp(source, output, metadata, target_world)
    keep = {entry["file"] for entry in updated["shards"]}
    for stale in output.glob("rank-*.pt"):
        if stale.name not in keep:
            stale.unlink()
    return {
        "strategy": updated["strategy"], "source_world_size": metadata["world_size"],
        "target_world_size": updated["world_size"],
        "source_tp_size": metadata.get("tp_size"), "target_tp_size": updated.get("tp_size"),
        "source_pp_size": metadata.get("pp_size"), "target_pp_size": updated.get("pp_size"),
        "step": updated["step"], "samples_seen": updated["samples_seen"],
        "total_numel": updated.get("total_numel"), "shards": updated["shards"],
        "metadata_digest": updated["digest"], "source": str(source), "output": str(output),
        "scope": "offline checkpoint resharding for ddp/fsdp/tensor/pipeline checkpoints; not elastic failure recovery",
    }


__all__ = ["CHECKPOINT_FORMAT", "MAX_WORLD", "SUPPORTED_STRATEGIES", "reshard_checkpoint"]
