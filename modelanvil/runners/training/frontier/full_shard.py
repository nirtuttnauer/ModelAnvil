"""Fully sharded scratch models. No worker constructs a complete weight or optimizer replica."""
from __future__ import annotations

import hashlib
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

from modelanvil.runners.training.frontier.distributed import GPT, ExpertGroup
from modelanvil.runners.training.frontier.runtime_config import EXPERT_GROUP_SIZE


def model_skeleton(config: dict[str, Any]) -> GPT:
    """Construct the actual module graph on meta, including the sparse gather boundaries."""
    with torch.device("meta"):
        model = GPT(config)
        for layer in model.layers:
            if layer.moe is not None:
                moe = layer.moe
                moe.expert_groups = nn.ModuleList(
                    ExpertGroup(moe.expert[start:start + EXPERT_GROUP_SIZE])
                    for start in range(0, len(moe.expert), EXPERT_GROUP_SIZE)
                )
                del moe.expert
    return model


def build_sharded_model(config, device, *, seed, precision, activation_checkpointing, initialize=True):
    model = model_skeleton(config)
    model.activation_checkpointing = activation_checkpointing
    mesh = init_device_mesh(device.type, (dist.get_world_size(),))
    mixed = device.type == "cuda" and precision == "bf16"
    policy = (MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
              if mixed else MixedPrecisionPolicy())
    for layer in model.layers:
        if layer.moe is not None:
            for group in layer.moe.expert_groups:
                fully_shard(group, mesh=mesh, mp_policy=policy, reshard_after_forward=True)
        fully_shard(layer, mesh=mesh, mp_policy=policy, reshard_after_forward=True)
    # Keep tied embedding and head together in the root communication group.
    fully_shard(model, mesh=mesh, mp_policy=policy, reshard_after_forward=True)
    model.to_empty(device=device)
    if config["tied"]:
        model.lm_head.weight = model.wte.weight
    if initialize:
        # Independent deterministic streams per logical parameter and rank.
        # Generate directly into the local slice, including uneven/empty shards.
        generator = torch.Generator(device=device)
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                local = parameter.to_local()
                if parameter.ndim == 1:
                    local.fill_(1)
                else:
                    key = f"{seed}:{dist.get_rank()}:{name}".encode()
                    generator.manual_seed(int.from_bytes(hashlib.sha256(key).digest()[:8], "big"))
                    local.normal_(0, 0.02, generator=generator)
    return model
