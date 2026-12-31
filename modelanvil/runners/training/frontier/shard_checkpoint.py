"""Rank-local FSDP2 weights and AdamW state in a shared checkpoint directory.

Only publish metadata once every rank has finished its own immutable files. A
stopped writer leaves the last committed generation usable. Readers never need
to gather full weights, import pickled objects, or read another worker's shard.
"""
from __future__ import annotations

import json
import re
import uuid
from pathlib import Path

import torch
import torch.distributed as dist
from safetensors import safe_open
from safetensors.torch import save_file

from modelanvil.runners.training.frontier.distributed import _metadata_digest, _sha256_file, model_config_digest
from modelanvil.runners.training.frontier.runtime_config import EXPERT_GROUP_SIZE

FORMAT = "modelanvil.frontier-fsdp2.v1"
_GENERATION = re.compile(r"step-[0-9]+-[0-9a-f]{32}")


def read_metadata(folder: Path) -> dict:
    meta = json.loads((folder / "metadata.json").read_text())
    if (not isinstance(meta, dict) or meta.get("format") != FORMAT or meta.get("digest") != _metadata_digest(meta)
            or meta.get("model_config_digest") != model_config_digest(meta.get("model_config"))
            or meta.get("expert_group_size") != EXPERT_GROUP_SIZE):
        raise ValueError("FSDP2 checkpoint metadata digest or format mismatch.")
    if not all(_GENERATION.fullmatch(name) for name in [meta["generation"], *meta["older"]]):
        raise ValueError("Invalid FSDP2 checkpoint generation.")
    return meta


def _write_shard(folder, model, optimizer):
    rank = dist.get_rank()
    artifacts = {}
    for kind in ("weights", "adam"):
        tensors = {}
        for name, parameter in model.named_parameters():
            if kind == "weights":
                tensors[name] = parameter.detach().to_local().cpu().contiguous()
            else:
                state = optimizer.state[parameter]
                for slot in ("exp_avg", "exp_avg_sq"):
                    tensors[f"{name}.{slot}"] = state[slot].to_local().cpu().contiguous()
                tensors[f"{name}.step"] = state["step"].cpu()
        path = folder / f"{kind}-{rank}.safetensors"
        save_file(tensors, path)
        artifacts[kind] = {"sha256": _sha256_file(path), "bytes": path.stat().st_size}
    return artifacts


def save_sharded(folder, model, optimizer, *, step, samples_seen, recipe, tokenizer_info, tokenizer, retention):
    rank, world = dist.get_rank(), dist.get_world_size()
    generation = [f"step-{step}-{uuid.uuid4().hex}" if rank == 0 else None]
    dist.broadcast_object_list(generation, src=0)
    target = folder / generation[0]
    target.mkdir(parents=True, exist_ok=True)
    local = _write_shard(target, model, optimizer)
    shards = [None] * world
    dist.all_gather_object(shards, local)
    older = []
    # One writer per run directory. No removal until the replacement pointer
    # has committed, even when retention is one.
    if rank == 0 and (folder / "metadata.json").exists():
        previous = read_metadata(folder)
        older = [previous["generation"], *previous["older"]]
    meta = {
        "format": FORMAT, "strategy": "fsdp2", "expert_group_size": EXPERT_GROUP_SIZE,
        "world_size": world, "model_config": model.config, "model_config_digest": model_config_digest(model.config),
        "generation": generation[0], "older": older[:retention - 1], "shards": shards,
        "recipe": recipe, "tokenizer": tokenizer_info, "step": step, "samples_seen": samples_seen,
    }
    if rank == 0:
        if tokenizer is not None:
            tokenizer.save(target / "tokenizer.json")
        meta["digest"] = _metadata_digest(meta)
        encoded = json.dumps(meta, sort_keys=True, indent=2, allow_nan=False)
        (target / "metadata.json").write_text(encoded)
        pointer = folder / f".{generation[0]}.tmp"
        pointer.write_text(encoded)
        pointer.replace(folder / "metadata.json")
        for name in older[retention - 1:]:
            expired = folder / name
            if expired.is_symlink() or not (expired / "metadata.json").is_file():
                continue
            old = read_metadata(expired)
            if old["generation"] != name:
                continue
            for index in range(old["world_size"]):
                for kind in ("weights", "adam"):
                    (expired / f"{kind}-{index}.safetensors").unlink(missing_ok=True)
            (expired / "tokenizer.json").unlink(missing_ok=True)
            (expired / "metadata.json").unlink()
            if not any(expired.iterdir()):
                expired.rmdir()
    dist.barrier()
    return meta if rank == 0 else None


@torch.no_grad()
def load_sharded(folder, model, meta, *, optimizer=None, recipe=None):
    if meta["world_size"] != dist.get_world_size() or meta["model_config"] != model.config:
        raise ValueError("FSDP2 checkpoint model or world size does not match this run.")
    if optimizer is not None and recipe != meta["recipe"]:
        raise ValueError("Checkpoint corpus, seed or training settings differ from this run.")
    rank = dist.get_rank()
    for kind in (("weights", "adam") if optimizer is not None else ("weights",)):
        path = folder / meta["generation"] / f"{kind}-{rank}.safetensors"
        entry = meta["shards"][rank][kind]
        if not path.is_file() or path.stat().st_size != entry["bytes"] or _sha256_file(path) != entry["sha256"]:
            raise ValueError(f"FSDP2 checkpoint shard checksum mismatch: {path.name}")
        with safe_open(path, framework="pt", device="cpu") as tensors:
            for name, parameter in model.named_parameters():
                if kind == "weights":
                    parameter.to_local().copy_(tensors.get_tensor(name))
                else:
                    state = optimizer.state[parameter]
                    for slot in ("exp_avg", "exp_avg_sq"):
                        state[slot] = torch.empty_like(parameter)
                        state[slot].to_local().copy_(tensors.get_tensor(f"{name}.{slot}"))
                    state["step"] = tensors.get_tensor(f"{name}.step").clone()
    dist.barrier()
