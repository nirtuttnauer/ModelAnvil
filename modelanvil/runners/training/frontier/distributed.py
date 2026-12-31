"""Distributed from-scratch pretraining runtime (PyTorch, optional dependency).

Trains a decoder-only transformer from random initialization on tokenized corpus
shards across data-parallel processes or nodes:

- model shapes come from the frontier architecture document (dense GQA/MQA/MHA
  with RoPE, RMSNorm, SwiGLU, tied embeddings, optional QK-norm and optional
  mixture-of-experts layers with shared experts and first-dense/interleaved layout);
- every rank reads deterministic windows from :mod:`corpus_shards` by global
  sample index, so data-parallel ranks and resumed runs see the same tokens;
- ``ddp`` replicates the model and all-reduces gradients;
- ``fsdp`` shards flattened parameters, gradients and optimizer state across
  ranks (all-gather parameters before forward, reduce gradients after backward,
  update the local shard) and saves/loads sharded checkpoints with per-rank
  SHA-256 checksums and a digest-protected metadata file;
- ``fsdp2`` initializes only local shards and gathers layers or expert groups on demand;
- ``tensor`` splits attention heads, KV heads and MLP/expert weights across a
  contiguous group of ``tp_size`` ranks (column-parallel Q/K/V/gate/up and
  row-parallel O/down with an all-reduce in forward and the matching all-reduce
  in backward), keeps the remaining ``world_size // tp_size`` replicas
  data-parallel on their own process group, and saves/loads per-rank checkpoints;
- ``context`` splits the sequence dimension across a contiguous group of
  ``cp_size`` ranks: each rank embeds and projects its local token chunk, gathers
  the K/V chunks of the whole sequence, attends its local queries causally
  against all keys, and averages parameter gradients over the context group so
  every rank applies the same update; the remaining ``world_size // cp_size``
  replicas are data-parallel on their own group;
- ``pipeline`` splits the decoder layers across a contiguous group of ``pp_size``
  ranks (GPipe or non-interleaved 1F1B). Activations and gradients move
  between stages. The first stage owns the embeddings, the last the norm/head;
- ``expert`` splits routed experts across a contiguous group of ``ep_size`` ranks
  on MoE models (each rank owns a disjoint expert slice, expert outputs are
  all-reduced, router gradients are summed over the EP group, shared experts are
  tensor-sharded across EP, and gradients of replicated parameters are summed into
  the MoE input); the remaining ``world_size // ep_size`` replicas are data-parallel;
- resume continues from the checkpoint step and data position; validation loss is
  averaged across data-parallel ranks.

CPU/Gloo tests exercise distributed correctness. GPU throughput, hardware
requirements and recovery on a live multi-node cluster remain unqualified.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from modelanvil.runners.training.frontier.corpus_shards import BYTE_TOKENIZER, ShardedCorpus
from modelanvil.runners.training.frontier.planner import LOSS_CHUNK_TOKENS
from modelanvil.runners.training.frontier.runtime_config import _whole, normalize_model_config

RUNTIME_ID = "modelanvil.frontier-distributed-pretrain.v1"
CHECKPOINT_FORMAT = "modelanvil.frontier-sharded-checkpoint.v1"
SUPPORTED_STRATEGIES = ("ddp", "fsdp", "fsdp2", "tensor", "context", "pipeline", "expert")
TRAINING_DEFAULTS = {
    "steps": 20, "sequence_length": 32, "micro_batch_size": 2, "gradient_accumulation_steps": 1,
    "strategy": "ddp", "backend": None, "device": "auto", "learning_rate": 0.01,
    "weight_decay": 0.01, "max_grad_norm": 1.0, "eval_every": 5, "eval_batches": 4,
    "checkpoint_every": 0, "checkpoint_dir": None, "resume": None, "seed": 0,
    "log_every": 1, "verify_corpus": True, "output_dir": None, "moe_aux_coef": 0.01,
    "warmup_steps": None, "stop_after": None, "tp_size": 1, "cp_size": 1, "pp_size": 1, "ep_size": 1,
    "pipeline_schedule": "gpipe", "precision": "fp32", "activation_checkpointing": False, "checkpoint_retention": 3,
}


def _number(value: Any, name: str, low: float, high: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"{name} must be a number from {low} to {high}.")
    return float(value)


def model_config_digest(config: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _rope_cache(seq_len: int, head_dim: int, device: torch.device, dtype: torch.dtype):
    inverse = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    positions = torch.arange(seq_len, device=device, dtype=torch.float32)
    frequencies = torch.outer(positions, inverse)
    embedding = torch.cat([frequencies, frequencies], dim=-1)
    return embedding.cos().to(dtype), embedding.sin().to(dtype)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    rotated = torch.cat([-x2, x1], dim=-1)
    return x * cos[:x.shape[-2]] + rotated * sin[:x.shape[-2]]


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = torch.rsqrt(x.float().square().mean(-1, keepdim=True) + self.eps)
        return x * scale.to(x.dtype) * self.weight


class _ColumnLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, group):
        ctx.save_for_backward(x, weight)
        ctx.group = group
        return F.linear(x, weight)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x, weight = ctx.saved_tensors
        grad_input = grad_output.matmul(weight)
        if ctx.group is not None and dist.get_world_size(ctx.group) > 1:
            grad_input = grad_input.contiguous()
            dist.all_reduce(grad_input, op=dist.ReduceOp.SUM, group=ctx.group)
        grad_output_2d = grad_output.reshape(-1, grad_output.shape[-1])
        x_2d = x.reshape(-1, x.shape[-1])
        grad_weight = grad_output_2d.transpose(0, 1) @ x_2d
        return grad_input, grad_weight, None


class _RowLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, group):
        ctx.save_for_backward(x, weight)
        ctx.group = group
        output = F.linear(x, weight)
        if group is not None and dist.get_world_size(group) > 1:
            output = output.contiguous()
            dist.all_reduce(output, op=dist.ReduceOp.SUM, group=group)
        return output

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x, weight = ctx.saved_tensors
        grad_input = grad_output.matmul(weight)
        grad_output_2d = grad_output.reshape(-1, grad_output.shape[-1])
        x_2d = x.reshape(-1, x.shape[-1])
        grad_weight = grad_output_2d.transpose(0, 1) @ x_2d
        return grad_input, grad_weight, None


class ColumnParallelLinear(nn.Module):
    """Output features split across the tensor-parallel group; backward all-reduces the input gradient."""

    def __init__(self, in_features: int, out_features: int, tp_size: int, tp_rank: int, tp_group=None) -> None:
        super().__init__()
        if out_features % tp_size:
            raise ValueError("Output width must be divisible by the tensor-parallel size.")
        self.full_shape = (out_features, in_features)
        self.local_out = out_features // tp_size
        self.weight = nn.Parameter(torch.zeros(self.local_out, in_features))
        self.tp_rank, self.tp_size, self.group = tp_rank, tp_size, tp_group

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _ColumnLinearFn.apply(x, self.weight, self.group if self.tp_size > 1 else None)


class RowParallelLinear(nn.Module):
    """Input features split across the tensor-parallel group; forward all-reduces the output."""

    def __init__(self, in_features: int, out_features: int, tp_size: int, tp_rank: int, tp_group=None) -> None:
        super().__init__()
        if in_features % tp_size:
            raise ValueError("Input width must be divisible by the tensor-parallel size.")
        self.full_shape = (out_features, in_features)
        self.local_in = in_features // tp_size
        self.weight = nn.Parameter(torch.zeros(out_features, self.local_in))
        self.tp_rank, self.tp_size, self.group = tp_rank, tp_size, tp_group

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _RowLinearFn.apply(x, self.weight, self.group if self.tp_size > 1 else None)


class _AllGatherSeqFn(torch.autograd.Function):
    """Gather local sequence chunks into the full sequence; backward sums gradients across the context group."""

    @staticmethod
    def forward(ctx, local: torch.Tensor, group, world_size: int, rank: int, dim: int):
        ctx.group, ctx.world_size, ctx.rank, ctx.dim = group, world_size, rank, dim
        local = local.contiguous()
        pieces = [torch.empty_like(local) for _ in range(world_size)]
        dist.all_gather(pieces, local, group=group)
        return torch.cat(pieces, dim=dim)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        grad = grad_output.contiguous().clone()
        dist.all_reduce(grad, op=dist.ReduceOp.SUM, group=ctx.group)
        piece = grad.chunk(ctx.world_size, dim=ctx.dim)[ctx.rank].contiguous()
        return piece, None, None, None, None


class _GradSumFn(torch.autograd.Function):
    """Identity forward; backward sums gradients across the expert-parallel group once."""

    @staticmethod
    def forward(ctx, tensor: torch.Tensor, group):
        ctx.group = group
        return tensor.clone()

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        grad = grad_output.contiguous().clone()
        dist.all_reduce(grad, op=dist.ReduceOp.SUM, group=ctx.group)
        return grad, None


class _AllReduceSumFn(torch.autograd.Function):
    """All-reduce SUM in forward; backward passes each rank's local gradient straight through."""

    @staticmethod
    def forward(ctx, tensor: torch.Tensor, group):
        output = tensor.contiguous().clone()
        dist.all_reduce(output, op=dist.ReduceOp.SUM, group=group)
        return output

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return grad_output, None


class Attention(nn.Module):
    def __init__(self, config: dict[str, Any], tp_size: int = 1, tp_rank: int = 0, tp_group=None,
                 cp_size: int = 1, cp_rank: int = 0, cp_group=None) -> None:
        super().__init__()
        self.tp_size, self.tp_rank, self.group = tp_size, tp_rank, tp_group
        self.cp_size, self.cp_rank, self.cp_group = cp_size, cp_rank, cp_group
        self.heads, self.kv_heads, self.head_dim = config["heads"], config["kv_heads"], config["head_dim"]
        if tp_size > 1 and (self.heads % tp_size or self.kv_heads % tp_size):
            raise ValueError("Tensor parallelism needs tp_size to divide both attention heads and KV heads.")
        self.local_heads = self.heads // tp_size
        self.local_kv_heads = self.kv_heads // tp_size
        q_out, kv_out = self.heads * self.head_dim, self.kv_heads * self.head_dim
        if tp_size > 1:
            self.q_proj = ColumnParallelLinear(config["hidden"], q_out, tp_size, tp_rank, tp_group)
            self.k_proj = ColumnParallelLinear(config["hidden"], kv_out, tp_size, tp_rank, tp_group)
            self.v_proj = ColumnParallelLinear(config["hidden"], kv_out, tp_size, tp_rank, tp_group)
            self.o_proj = RowParallelLinear(q_out, config["hidden"], tp_size, tp_rank, tp_group)
        else:
            self.q_proj = nn.Linear(config["hidden"], q_out, bias=False)
            self.k_proj = nn.Linear(config["hidden"], kv_out, bias=False)
            self.v_proj = nn.Linear(config["hidden"], kv_out, bias=False)
            self.o_proj = nn.Linear(q_out, config["hidden"], bias=False)
        self.q_norm = RMSNorm(self.head_dim) if config["qk_norm"] else None
        self.k_norm = RMSNorm(self.head_dim) if config["qk_norm"] else None

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        batch, steps, _ = x.shape
        q = self.q_proj(x).view(batch, steps, self.local_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch, steps, self.local_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch, steps, self.local_kv_heads, self.head_dim).transpose(1, 2)
        if self.q_norm is not None:
            q, k = self.q_norm(q), self.k_norm(k)
        q, k = _apply_rope(q, cos, sin), _apply_rope(k, cos, sin)
        if self.cp_size > 1:
            k = _AllGatherSeqFn.apply(k, self.cp_group, self.cp_size, self.cp_rank, 2)
            v = _AllGatherSeqFn.apply(v, self.cp_group, self.cp_size, self.cp_rank, 2)
            if self.local_kv_heads != self.local_heads:
                repeat = self.local_heads // self.local_kv_heads
                k = k.repeat_interleave(repeat, dim=1)
                v = v.repeat_interleave(repeat, dim=1)
            scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            query_positions = torch.arange(self.cp_rank * steps, (self.cp_rank + 1) * steps,
                                           device=x.device).unsqueeze(1)
            key_positions = torch.arange(self.cp_size * steps, device=x.device).unsqueeze(0)
            mask = key_positions > query_positions
            scores = scores.masked_fill(mask, float("-inf"))
            weights = torch.softmax(scores, dim=-1)
            out = (weights @ v).transpose(1, 2).contiguous().view(batch, steps, self.local_heads * self.head_dim)
            return self.o_proj(out)
        if self.local_kv_heads != self.local_heads:
            repeat = self.local_heads // self.local_kv_heads
            k = k.repeat_interleave(repeat, dim=1)
            v = v.repeat_interleave(repeat, dim=1)
        # Let PyTorch select a fused causal kernel when the device supports one.
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(batch, steps, self.local_heads * self.head_dim)
        return self.o_proj(out)


class SwiGLU(nn.Module):
    def __init__(self, hidden: int, intermediate: int, tp_size: int = 1, tp_rank: int = 0, tp_group=None) -> None:
        super().__init__()
        if tp_size > 1:
            self.gate = ColumnParallelLinear(hidden, intermediate, tp_size, tp_rank, tp_group)
            self.up = ColumnParallelLinear(hidden, intermediate, tp_size, tp_rank, tp_group)
            self.down = RowParallelLinear(intermediate, hidden, tp_size, tp_rank, tp_group)
        else:
            self.gate = nn.Linear(hidden, intermediate, bias=False)
            self.up = nn.Linear(hidden, intermediate, bias=False)
            self.down = nn.Linear(intermediate, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class MoE(nn.Module):
    def __init__(self, hidden: int, moe: dict[str, int], tp_size: int = 1, tp_rank: int = 0, tp_group=None,
                 ep_size: int = 1, ep_rank: int = 0, ep_group=None) -> None:
        super().__init__()
        self.experts = moe["experts"]
        self.top_k = moe["top_k"]
        self.ep_size, self.ep_rank, self.ep_group = ep_size, ep_rank, ep_group
        if self.experts % ep_size:
            raise ValueError("The number of experts must be divisible by ep_size for expert parallelism.")
        self.local_experts = self.experts // ep_size
        self.expert_offset = ep_rank * self.local_experts
        self.router = nn.Linear(hidden, self.experts, bias=False)
        self.expert = nn.ModuleList([SwiGLU(hidden, moe["expert_intermediate"], tp_size, tp_rank, tp_group)
                                     for _ in range(self.local_experts)])
        self.shared = (SwiGLU(hidden, moe["shared_intermediate"], tp_size, tp_rank, tp_group)
                       if moe["shared_intermediate"] else None)

    def forward(self, x: torch.Tensor):
        batch, steps, hidden = x.shape
        flat = x.reshape(-1, hidden)
        if hasattr(self, "expert_groups"):
            return self._grouped_forward(flat, x.shape)
        if self.ep_size > 1:
            expert_input = _GradSumFn.apply(flat, self.ep_group)
            logits = self.router(expert_input)
            probabilities = torch.softmax(logits, dim=-1)
            top_values, top_indices = probabilities.topk(self.top_k, dim=-1)
            # Keep the expert input in the graph even when this rank owns no routed token.
            local_output = expert_input * 0.0
            for local_index in range(self.local_experts):
                global_index = self.expert_offset + local_index
                mask = top_indices == global_index
                if not bool(mask.any()):
                    continue
                token_index, slot = mask.nonzero(as_tuple=True)
                contribution = self.expert[local_index](expert_input[token_index]) * top_values[token_index, slot].unsqueeze(-1)
                local_output = local_output.index_add(0, token_index, contribution)
            output = _AllReduceSumFn.apply(local_output, self.ep_group)
            if self.shared is not None:
                output = output + self.shared(flat)
            counts = torch.bincount(top_indices.reshape(-1), minlength=self.experts).to(flat.dtype)
            fraction = counts / max(1, top_indices.numel())
            auxiliary = (fraction * probabilities.mean(dim=0)).sum() * self.experts
            return output.view(batch, steps, hidden), auxiliary
        logits = self.router(flat)
        probabilities = torch.softmax(logits, dim=-1)
        top_values, top_indices = probabilities.topk(self.top_k, dim=-1)
        output = torch.zeros_like(flat)
        for expert_index in range(self.experts):
            mask = top_indices == expert_index
            if not bool(mask.any()):
                continue
            token_index, slot = mask.nonzero(as_tuple=True)
            contribution = self.expert[expert_index](flat[token_index]) * top_values[token_index, slot].unsqueeze(-1)
            output = output.index_add(0, token_index, contribution)
        if self.shared is not None:
            output = output + self.shared(flat)
        counts = torch.bincount(top_indices.reshape(-1), minlength=self.experts).to(flat.dtype)
        fraction = counts / max(1, top_indices.numel())
        auxiliary = (fraction * probabilities.mean(dim=0)).sum() * self.experts
        return output.view(batch, steps, hidden), auxiliary

    def _grouped_forward(self, flat, shape):
        # Route once. Every rank must call every FSDP group in the same order,
        # including groups with no local tokens. Empty matmuls keep their graph.
        probabilities = self.router(flat).float().softmax(dim=-1)
        weights, indices = probabilities.topk(self.top_k, dim=-1)
        counts = torch.bincount(indices.flatten(), minlength=self.experts)
        sizes = counts.tolist()
        slots = indices.flatten().argsort(stable=True)
        tokens = slots // self.top_k
        scales = weights.flatten()[slots].to(flat.dtype).unsqueeze(-1)
        output = torch.zeros_like(flat)
        offset = start = 0
        for group in self.expert_groups:
            lengths = sizes[offset:offset + len(group)]
            end = start + sum(lengths)
            rows = tokens[start:end]
            contribution = group(flat.index_select(0, rows), lengths)
            output.index_add_(0, rows, contribution * scales[start:end])
            start, offset = end, offset + len(group)
        if self.shared is not None:
            output = output + self.shared(flat)
        fraction = counts.float() / indices.numel()
        auxiliary = (fraction * probabilities.mean(dim=0)).sum() * self.experts
        return output.view(shape), auxiliary


class ExpertGroup(nn.ModuleList):
    """A bounded FSDP gather unit inside a sparse layer."""

    def forward(self, rows, lengths):
        return torch.cat([expert(chunk) for expert, chunk in zip(self, rows.split(lengths), strict=True)])


class DecoderLayer(nn.Module):
    def __init__(self, config: dict[str, Any], index: int, tp_size: int = 1, tp_rank: int = 0, tp_group=None,
                 cp_size: int = 1, cp_rank: int = 0, cp_group=None, ep_size: int = 1, ep_rank: int = 0,
                 ep_group=None) -> None:
        super().__init__()
        self.attention_norm = RMSNorm(config["hidden"])
        self.attention = Attention(config, tp_size, tp_rank, tp_group, cp_size, cp_rank, cp_group)
        self.ffn_norm = RMSNorm(config["hidden"])
        moe = config.get("moe")
        use_moe = bool(moe) and index >= moe["first_dense_layers"] and (index - moe["first_dense_layers"]) % moe["frequency"] == 0
        if use_moe:
            self.moe = MoE(config["hidden"], moe, tp_size, tp_rank, tp_group, ep_size, ep_rank, ep_group)
            self.mlp = None
        else:
            self.moe = None
            self.mlp = SwiGLU(config["hidden"], config["intermediate"], tp_size, tp_rank, tp_group)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        x = x + self.attention(self.attention_norm(x), cos, sin)
        normed = self.ffn_norm(x)
        if self.moe is not None:
            output, auxiliary = self.moe(normed)
            return x + output, auxiliary
        return x + self.mlp(normed), None


class GPT(nn.Module):
    def __init__(self, config: dict[str, Any], tp_size: int = 1, tp_rank: int = 0, tp_group=None,
                 cp_size: int = 1, cp_rank: int = 0, cp_group=None, ep_size: int = 1, ep_rank: int = 0,
                 ep_group=None, seed: int = 0) -> None:
        super().__init__()
        self.config = config
        self.tp_size, self.tp_rank, self.tp_group = tp_size, tp_rank, tp_group
        self.cp_size, self.cp_rank, self.cp_group = cp_size, cp_rank, cp_group
        self.ep_size, self.ep_rank, self.ep_group = ep_size, ep_rank, ep_group
        self.wte = nn.Embedding(config["vocab"], config["hidden"])
        self.layers = nn.ModuleList([DecoderLayer(config, index, tp_size, tp_rank, tp_group, cp_size, cp_rank, cp_group,
                                                  ep_size, ep_rank, ep_group)
                                     for index in range(config["layers"])])
        self.norm = RMSNorm(config["hidden"])
        self.lm_head = nn.Linear(config["hidden"], config["vocab"], bias=False)
        if config["tied"]:
            self.lm_head.weight = self.wte.weight
        self.activation_checkpointing = False
        if not self.wte.weight.is_meta:
            self._initialize_weights(seed)

    def _initialize_weights(self, seed: int) -> None:
        """Deterministic logical-shape initialization so tensor-parallel shards equal slices of the same full weights."""
        with torch.no_grad():
            for name, parameter in self.named_parameters():
                if parameter.ndim == 1:
                    parameter.fill_(1.0)
                    continue
                owner_name = name.rsplit(".", 1)[0]
                owner = self.get_submodule(owner_name)
                canonical = name
                parts = name.split(".")
                if (len(parts) > 5 and parts[0] == "layers" and parts[1].isdigit() and parts[2] == "moe"
                        and parts[3] == "expert" and parts[4].isdigit()):
                    moe_module = self.get_submodule(".".join(parts[:3]))
                    offset = getattr(moe_module, "expert_offset", 0)
                    if offset:
                        canonical = ".".join(parts[:4] + [str(offset + int(parts[4]))] + parts[5:])
                module_seed = int.from_bytes(hashlib.sha256(f"{seed}:{canonical}".encode()).digest()[:8], "big") % (2 ** 31)
                generator = torch.Generator().manual_seed(module_seed)
                full_shape = owner.full_shape if isinstance(owner, (ColumnParallelLinear, RowParallelLinear)) else tuple(parameter.shape)
                full = torch.empty(full_shape, dtype=parameter.dtype, device="cpu").normal_(0.0, 0.02, generator=generator)
                if isinstance(owner, ColumnParallelLinear):
                    start = owner.tp_rank * owner.local_out
                    piece = full[start:start + owner.local_out]
                elif isinstance(owner, RowParallelLinear):
                    start = owner.tp_rank * owner.local_in
                    piece = full[:, start:start + owner.local_in]
                else:
                    piece = full
                parameter.copy_(piece)

    def tp_sharded_parameters(self) -> list[nn.Parameter]:
        seen, found = set(), []
        for module in self.modules():
            if isinstance(module, (ColumnParallelLinear, RowParallelLinear)) and id(module.weight) not in seen:
                seen.add(id(module.weight))
                found.append(module.weight)
        return found

    def _token_losses(self, hidden, targets):
        return F.cross_entropy(self.lm_head(hidden).float(), targets, reduction="none", ignore_index=-100)

    def forward(self, tokens: torch.Tensor, targets: torch.Tensor | None = None, *, last_only: bool = False,
                sequence_logps: bool = False, last_positions: torch.Tensor | None = None):
        _, steps = tokens.shape
        x = self.wte(tokens)
        if self.cp_size > 1:
            cos_full, sin_full = _rope_cache(steps * self.cp_size, self.config["head_dim"], tokens.device, x.dtype)
            offset = self.cp_rank * steps
            cos, sin = cos_full[offset:offset + steps], sin_full[offset:offset + steps]
        else:
            cos, sin = _rope_cache(steps, self.config["head_dim"], tokens.device, x.dtype)
        auxiliary = x.new_zeros(())
        for layer in self.layers:
            if self.activation_checkpointing and self.training:
                x, extra = checkpoint(layer, x, cos, sin, use_reentrant=False)
            else:
                x, extra = layer(x, cos, sin)
            if extra is not None:
                auxiliary = auxiliary + extra
        if last_positions is not None:
            # Right-padded prompts in a held-out batch end at different columns.
            x = x[torch.arange(x.shape[0], device=x.device), last_positions].unsqueeze(1)
        hidden = self.norm(x[:, -1:] if last_only else x)
        if targets is None:
            return self.lm_head(hidden), auxiliary
        # Recompute logits in backward so autograd never keeps a full
        # [micro-batch, sequence, vocabulary] activation across chunks.
        rows = hidden.flatten(0, 1)
        labels = targets.flatten()
        losses = []
        for start in range(0, labels.numel(), LOSS_CHUNK_TOKENS):
            part = slice(start, start + LOSS_CHUNK_TOKENS)
            if self.training and labels.numel() > LOSS_CHUNK_TOKENS:
                chunk = checkpoint(self._token_losses, rows[part], labels[part], use_reentrant=False)
            else:
                chunk = self._token_losses(rows[part], labels[part])
            losses.append(chunk)
        # The large vocabulary projection stays chunked for paired responses
        # too. Only one scalar per target survives until the final reduction.
        if sequence_logps:
            return -torch.cat(losses).view_as(targets).sum(dim=1), auxiliary
        return sum(chunk.sum() for chunk in losses) / labels.numel(), auxiliary

    def parameter_count(self) -> int:
        if self.tp_size == 1:
            return sum(parameter.numel() for parameter in self.parameters())
        sharded = {id(parameter) for parameter in self.tp_sharded_parameters()}
        total = sum(parameter.numel() * self.tp_size for parameter in self.tp_sharded_parameters())
        total += sum(parameter.numel() for parameter in self.parameters() if id(parameter) not in sharded)
        return total


class PipelineStage(nn.Module):
    """One pipeline stage: embedding on the first stage, a contiguous block of layers, norm/head on the last."""

    def __init__(self, config: dict[str, Any], stage: int, num_stages: int, seed: int = 0,
                 tp_size: int = 1, tp_rank: int = 0, tp_group=None) -> None:
        super().__init__()
        self.activation_checkpointing = False
        layers = config["layers"]
        if not 0 <= stage < num_stages or layers < num_stages:
            raise ValueError("Pipeline parallelism needs at least as many layers as stages.")
        base, extra = divmod(layers, num_stages)
        start = sum(base + (1 if index < extra else 0) for index in range(stage))
        count = base + (1 if stage < extra else 0)
        self.config = config
        self.stage, self.num_stages = stage, num_stages
        self.tp_size, self.tp_rank, self.tp_group = tp_size, tp_rank, tp_group
        self.tied = bool(config.get("tied", False))
        self.layer_indices = list(range(start, start + count))
        self.wte = nn.Embedding(config["vocab"], config["hidden"]) if stage == 0 else None
        self.layers = nn.ModuleList([DecoderLayer(config, index, tp_size, tp_rank, tp_group)
                                     for index in self.layer_indices])
        self.norm = RMSNorm(config["hidden"]) if stage == num_stages - 1 else None
        self.lm_head = nn.Linear(config["hidden"], config["vocab"], bias=False) if stage == num_stages - 1 else None
        self._initialize_weights(seed)

    def _initialize_weights(self, seed: int) -> None:
        """Deterministic logical-shape initialization so pipeline stages/TP shards match one full model."""
        with torch.no_grad():
            for name, parameter in self.named_parameters():
                if parameter.ndim == 1:
                    parameter.fill_(1.0)
                    continue
                owner_name = name.rsplit(".", 1)[0]
                owner = self.get_submodule(owner_name)
                canonical = name
                if name.startswith("layers."):
                    parts = name.split(".")
                    canonical = ".".join([parts[0], str(self.layer_indices[int(parts[1])])] + parts[2:])
                elif name == "lm_head.weight" and self.tied:
                    # The tied output head shares one embedding/head weight across first and last stages;
                    # both copies start from the same logical weight and gradients are exchanged per step.
                    canonical = "wte.weight"
                module_seed = int.from_bytes(hashlib.sha256(f"{seed}:{canonical}".encode()).digest()[:8], "big") % (2 ** 31)
                generator = torch.Generator().manual_seed(module_seed)
                full_shape = owner.full_shape if isinstance(owner, (ColumnParallelLinear, RowParallelLinear)) else tuple(parameter.shape)
                full = torch.empty(full_shape, dtype=parameter.dtype, device="cpu").normal_(0.0, 0.02, generator=generator)
                if isinstance(owner, ColumnParallelLinear):
                    start = owner.tp_rank * owner.local_out
                    piece = full[start:start + owner.local_out]
                elif isinstance(owner, RowParallelLinear):
                    start = owner.tp_rank * owner.local_in
                    piece = full[:, start:start + owner.local_in]
                else:
                    piece = full
                parameter.copy_(piece)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.wte is not None:
            x = self.wte(x)
        auxiliary = x.new_zeros(())
        for layer in self.layers:
            if self.activation_checkpointing and self.training:
                x, extra = checkpoint(layer, x, cos, sin, use_reentrant=False)
            else:
                x, extra = layer(x, cos, sin)
            if extra is not None:
                auxiliary = auxiliary + extra
        if self.lm_head is not None:
            x = self.lm_head(self.norm(x))
        return x, auxiliary


# --- distributed helpers ---------------------------------------------------------------
def init_process_group(*, backend: str, init_method: str | None, rank: int, world: int) -> None:
    if dist.is_initialized():
        return
    kwargs: dict[str, Any] = {"backend": backend, "rank": rank, "world_size": world}
    if init_method:
        kwargs["init_method"] = init_method
    dist.init_process_group(**kwargs)


class ShardedModel:
    """Flat full-shard data-parallel wrapper (FSDP-style): all-gather parameters, reduce gradients, shard optimizer state."""

    def __init__(self, model: nn.Module, world: int, rank: int) -> None:
        self.model, self.world, self.rank = model, world, rank
        self.params = list(model.parameters())
        self.shapes = [parameter.shape for parameter in self.params]
        self.numels = [parameter.numel() for parameter in self.params]
        self.total = sum(self.numels)
        self.shard_size = math.ceil(self.total / world)
        self.padded = self.shard_size * world
        flat = torch.cat([parameter.detach().reshape(-1) for parameter in self.params])
        if self.padded > self.total:
            flat = torch.cat([flat, flat.new_zeros(self.padded - self.total)])
        self.shard = nn.Parameter(flat[rank * self.shard_size:(rank + 1) * self.shard_size].clone())
        for parameter in self.params:
            parameter.requires_grad_(True)

    def sync(self) -> None:
        if self.world == 1:
            full = self.shard.detach()
        else:
            gathered = [torch.empty_like(self.shard) for _ in range(self.world)]
            dist.all_gather(gathered, self.shard.detach())
            full = torch.cat(gathered)
        offset = 0
        for parameter, shape, numel in zip(self.params, self.shapes, self.numels, strict=True):
            parameter.data.copy_(full[offset:offset + numel].view(shape))
            offset += numel

    def finish_gradients(self) -> None:
        pieces = [parameter.grad.detach().reshape(-1) if parameter.grad is not None
                  else parameter.new_zeros(parameter.numel()) for parameter in self.params]
        flat = torch.cat(pieces)
        if self.padded > self.total:
            flat = torch.cat([flat, flat.new_zeros(self.padded - self.total)])
        if self.world > 1:
            dist.all_reduce(flat, op=dist.ReduceOp.SUM)
            flat = flat / self.world  # average across data-parallel ranks, matching DDP
        self.shard.grad = flat[self.rank * self.shard_size:(self.rank + 1) * self.shard_size].clone()
        for parameter in self.params:
            parameter.grad = None

    def clip_grad_norm(self, max_norm: float) -> float:
        if self.shard.grad is None:
            return 0.0
        squared = self.shard.grad.detach().pow(2).sum()
        if self.world > 1:
            dist.all_reduce(squared, op=dist.ReduceOp.SUM)
        norm = float(torch.sqrt(squared))
        if norm > max_norm and norm > 0:
            self.shard.grad.mul_(max_norm / norm)
        return norm

    def synchronize_full(self) -> None:
        self.sync()


def _barrier() -> None:
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        dist.barrier()


def _atomic_torch_save(value: Any, target: Path) -> None:
    temporary = target.with_suffix(target.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(target)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _metadata_digest(metadata: dict[str, Any]) -> str:
    body = {key: value for key, value in metadata.items() if key != "digest"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def save_checkpoint(directory: str | Path, *, strategy: str, rank: int, world: int, model: nn.Module,
                    sharded: ShardedModel | None, optimizer: torch.optim.Optimizer, step: int, samples_seen: int,
                    config_digest: str, model_config: dict[str, Any], seed: int, learning_rate: float,
                    weight_decay: float, max_grad_norm: float, tp_size: int = 1, dp_size: int | None = None,
                    cp_size: int = 1, pp_size: int = 1, ep_size: int = 1) -> dict[str, Any]:
    """Write per-rank state (fsdp, tensor, pipeline, expert) or one replica (ddp, context) and digest-protected metadata.json."""
    folder = Path(directory)
    dp_size = world // tp_size if dp_size is None else dp_size
    if rank == 0:
        folder.mkdir(parents=True, exist_ok=True)
    _barrier()
    plain = model.module if hasattr(model, "module") else model
    if strategy == "fsdp":
        payload = {"format": CHECKPOINT_FORMAT, "strategy": strategy, "rank": rank, "world_size": world,
                   "shard_size": sharded.shard_size, "total_numel": sharded.total, "padded": sharded.padded,
                   "shard": sharded.shard.detach().cpu(), "optimizer": optimizer.state_dict()}
        files = [f"rank-{r}.pt" for r in range(world)]
        writers = range(world)
    elif strategy == "tensor":
        payload = {"format": CHECKPOINT_FORMAT, "strategy": strategy, "rank": rank, "world_size": world,
                   "tp_size": tp_size, "dp_size": dp_size, "optimizer": optimizer.state_dict(),
                   "model": {name: tensor.detach().cpu() for name, tensor in plain.state_dict().items()}}
        files = [f"rank-{r}.pt" for r in range(world)]
        writers = range(world)
    elif strategy == "pipeline":
        payload = {"format": CHECKPOINT_FORMAT, "strategy": strategy, "rank": rank, "world_size": world,
                   "pp_size": pp_size, "dp_size": dp_size, "optimizer": optimizer.state_dict(),
                   "model": {name: tensor.detach().cpu() for name, tensor in plain.state_dict().items()}}
        files = [f"rank-{r}.pt" for r in range(world)]
        writers = range(world)
    elif strategy == "expert":
        payload = {"format": CHECKPOINT_FORMAT, "strategy": strategy, "rank": rank, "world_size": world,
                   "ep_size": ep_size, "dp_size": dp_size, "optimizer": optimizer.state_dict(),
                   "model": {name: tensor.detach().cpu() for name, tensor in plain.state_dict().items()}}
        files = [f"rank-{r}.pt" for r in range(world)]
        writers = range(world)
    elif strategy == "context" and tp_size > 1:
        payload = {"format": CHECKPOINT_FORMAT, "strategy": strategy, "rank": rank, "world_size": world,
                   "tp_size": tp_size, "cp_size": cp_size, "dp_size": dp_size,
                   "optimizer": optimizer.state_dict(),
                   "model": {name: tensor.detach().cpu() for name, tensor in plain.state_dict().items()}}
        files = [f"rank-{r}.pt" for r in range(world)]
        writers = range(world)
    else:
        payload = {"format": CHECKPOINT_FORMAT, "strategy": strategy, "rank": 0, "world_size": world,
                   "optimizer": optimizer.state_dict(),
                   "model": {name: tensor.detach().cpu() for name, tensor in plain.state_dict().items()}}
        files = ["rank-0.pt"]
        writers = [0]
    if rank in writers:
        _atomic_torch_save(payload, folder / f"rank-{rank}.pt")
    _barrier()
    metadata: dict[str, Any] = {
        "format": CHECKPOINT_FORMAT, "runtime": RUNTIME_ID, "strategy": strategy, "world_size": world,
        "tp_size": tp_size, "dp_size": dp_size, "cp_size": cp_size, "pp_size": pp_size, "ep_size": ep_size,
        "step": step, "samples_seen": samples_seen, "model_config_digest": config_digest,
        "model_config": model_config, "seed": seed, "learning_rate": learning_rate,
        "weight_decay": weight_decay, "max_grad_norm": max_grad_norm,
        "shards": [{"rank": index, "file": name, "sha256": _sha256_file(folder / name),
                    "bytes": (folder / name).stat().st_size} for index, name in enumerate(files)],
    }
    if strategy == "fsdp":
        metadata.update({"shard_size": sharded.shard_size, "total_numel": sharded.total,
                         "shapes": [list(shape) for shape in sharded.shapes]})
    metadata["digest"] = _metadata_digest(metadata)
    if rank == 0:
        temporary = folder / "metadata.json.tmp"
        temporary.write_text(json.dumps(metadata, sort_keys=True, indent=2))
        temporary.replace(folder / "metadata.json")
    _barrier()
    return metadata


def load_checkpoint(directory: str | Path, *, rank: int, world: int, model: nn.Module,
                    sharded: ShardedModel | None, optimizer: torch.optim.Optimizer,
                    config_digest: str, strategy: str, tp_size: int = 1, cp_size: int = 1,
                    pp_size: int = 1, ep_size: int = 1) -> dict[str, Any]:
    folder = Path(directory)
    meta_path = folder / "metadata.json"
    if not meta_path.is_file():
        raise ValueError(f"Checkpoint metadata not found: {meta_path}")
    metadata = json.loads(meta_path.read_text())
    if not isinstance(metadata, dict) or metadata.get("format") != CHECKPOINT_FORMAT or metadata.get("digest") != _metadata_digest(metadata):
        raise ValueError("Checkpoint metadata digest mismatch or wrong format.")
    if metadata.get("model_config_digest") != config_digest:
        raise ValueError("Checkpoint model config does not match this run.")
    if metadata.get("strategy") != strategy:
        raise ValueError("Checkpoint strategy does not match this run.")
    if metadata.get("world_size") != world:
        raise ValueError("Checkpoint world size does not match this run.")
    if metadata.get("tp_size", 1) != tp_size:
        raise ValueError("Checkpoint tensor-parallel size does not match this run.")
    if metadata.get("cp_size", 1) != cp_size:
        raise ValueError("Checkpoint context-parallel size does not match this run.")
    if metadata.get("pp_size", 1) != pp_size:
        raise ValueError("Checkpoint pipeline-parallel size does not match this run.")
    if metadata.get("ep_size", 1) != ep_size:
        raise ValueError("Checkpoint expert-parallel size does not match this run.")
    if strategy == "fsdp":
        if metadata.get("shard_size") != sharded.shard_size or metadata.get("total_numel") != sharded.total:
            raise ValueError("Checkpoint shard layout does not match this model.")
        entry = next((item for item in metadata["shards"] if item["rank"] == rank), None)
    elif strategy in ("tensor", "pipeline", "expert") or (strategy == "context" and tp_size > 1):
        entry = next((item for item in metadata["shards"] if item["rank"] == rank), None)
    else:
        entry = metadata["shards"][0]
    if entry is None:
        raise ValueError("Checkpoint has no shard for this rank.")
    path = folder / entry["file"]
    if not path.is_file() or _sha256_file(path) != entry["sha256"]:
        raise ValueError(f"Checkpoint shard checksum mismatch: {entry['file']}")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    expected_rank = rank if strategy in ("fsdp", "tensor", "pipeline", "expert") or (strategy == "context" and tp_size > 1) else 0
    if payload.get("strategy") != strategy or payload.get("rank") != expected_rank:
        raise ValueError("Checkpoint shard identity mismatch.")
    plain = model.module if hasattr(model, "module") else model
    if strategy == "fsdp":
        if payload["shard"].shape != sharded.shard.shape:
            raise ValueError("Checkpoint shard shape mismatch.")
        with torch.no_grad():
            sharded.shard.copy_(payload["shard"].to(sharded.shard.device))
    else:
        plain.load_state_dict(payload["model"])
    optimizer.load_state_dict(payload["optimizer"])
    _barrier()
    return metadata


def _learning_rate(base: float, step: int, total: int, warmup: int) -> float:
    if warmup > 0 and step < warmup:
        return base * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return base * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))


def resolve_device(selector: str, *, rank: int = 0) -> torch.device:
    """Bind before NCCL initialization. torchrun global ranks span multiple hosts."""
    if selector == "auto":
        selector = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(selector)
    if device.type == "cuda":
        index = device.index if device.index is not None else int(os.environ.get("LOCAL_RANK", rank))
        if not 0 <= index < torch.cuda.device_count():
            raise ValueError(f"CUDA device {index} is unavailable. Check LOCAL_RANK and GPUs per node.")
        device = torch.device("cuda", index)
        torch.cuda.set_device(device)
    return device


def train_worker(rank: int, world: int, init_method: str | None, settings: dict[str, Any]) -> dict[str, Any] | None:
    """Entry point for one process. In spawn mode ranks return summaries through the launcher."""
    config = dict(TRAINING_DEFAULTS)
    config.update(settings or {})
    backend = config["backend"] or ("nccl" if torch.cuda.is_available() and config["device"] != "cpu" else "gloo")
    device = resolve_device(config["device"], rank=rank)
    if backend == "nccl" and device.type != "cuda":
        raise ValueError("The nccl backend needs a CUDA device.")
    init_process_group(backend=backend, init_method=init_method, rank=rank, world=world)
    try:
        if dist.get_world_size() != world:
            raise ValueError("The initialized process group size does not match world size.")
        model_config = normalize_model_config(config["model_config"])
        config_digest = model_config_digest(model_config)
        steps = _whole(config["steps"], "steps", 1, 10_000_000)
        if config["precision"] not in ("fp32", "bf16"):
            raise ValueError("precision must be fp32 or bf16.")
        if type(config["activation_checkpointing"]) is not bool:
            raise ValueError("activation_checkpointing must be a boolean.")
        sequence = _whole(config["sequence_length"], "sequence_length", 2, model_config["context"])
        micro = _whole(config["micro_batch_size"], "micro_batch_size", 1, 4096)
        accumulation = _whole(config["gradient_accumulation_steps"], "gradient_accumulation_steps", 1, 100_000)
        strategy = config["strategy"]
        if strategy not in SUPPORTED_STRATEGIES:
            raise ValueError(f"strategy must be one of: {', '.join(SUPPORTED_STRATEGIES)}.")
        tp_size = _whole(config["tp_size"], "tp_size", 1, world)
        cp_size = _whole(config["cp_size"], "cp_size", 1, world)
        pp_size = _whole(config["pp_size"], "pp_size", 1, world)
        ep_size = _whole(config["ep_size"], "ep_size", 1, world)
        if strategy == "tensor":
            if tp_size < 2:
                raise ValueError("The tensor strategy needs tp_size of at least 2.")
            if world % tp_size:
                raise ValueError("world size must be divisible by tp_size for tensor parallelism.")
        elif strategy not in ("pipeline", "context", "expert") and tp_size != 1:
            raise ValueError("tp_size is only supported with the tensor, context, expert or pipeline strategies.")
        if strategy == "context":
            if cp_size < 2:
                raise ValueError("The context strategy needs cp_size of at least 2.")
            if world % (cp_size * tp_size):
                raise ValueError("world size must be divisible by cp_size * tp_size for context parallelism.")
            if sequence % cp_size:
                raise ValueError("sequence_length must be divisible by cp_size for context parallelism.")
        elif cp_size != 1:
            raise ValueError("cp_size is only supported with the context strategy.")
        if strategy == "pipeline":
            if pp_size < 2:
                raise ValueError("The pipeline strategy needs pp_size of at least 2.")
            if world % (pp_size * tp_size):
                raise ValueError("world size must be divisible by pp_size * tp_size for pipeline parallelism.")
            if model_config["layers"] < pp_size:
                raise ValueError("Pipeline parallelism needs at least as many layers as stages.")
        elif pp_size != 1:
            raise ValueError("pp_size is only supported with the pipeline strategy.")
        pipeline_schedule = config["pipeline_schedule"]
        if pipeline_schedule not in ("gpipe", "1f1b"):
            raise ValueError("pipeline_schedule must be 'gpipe' or '1f1b'.")
        if pipeline_schedule != "gpipe" and strategy != "pipeline":
            raise ValueError("pipeline_schedule is only supported with the pipeline strategy.")
        if strategy == "expert":
            if ep_size < 2:
                raise ValueError("The expert strategy needs ep_size of at least 2.")
            if world % (ep_size * tp_size):
                raise ValueError("world size must be divisible by ep_size * tp_size for expert parallelism.")
            if not model_config["moe"]:
                raise ValueError("The expert strategy needs a MoE model.")
            if model_config["moe"]["experts"] % ep_size:
                raise ValueError("The number of experts must be divisible by ep_size for expert parallelism.")
        elif ep_size != 1:
            raise ValueError("ep_size is only supported with the expert strategy.")
        tp_rank = dp_rank = cp_rank = stage = ep_rank = 0
        pipeline_replica_size = 0
        context_replica_size = cp_size * tp_size
        expert_replica_size = ep_size * tp_size
        if strategy == "pipeline":
            pipeline_replica_size = pp_size * tp_size
            dp_size = world // pipeline_replica_size
            local_rank = rank % pipeline_replica_size
            stage, tp_rank = divmod(local_rank, tp_size)
            dp_rank = rank // pipeline_replica_size
            axis_size, axis_rank = 0, 0
        elif strategy == "context":
            dp_size = world // context_replica_size
            local_rank = rank % context_replica_size
            cp_rank, tp_rank = divmod(local_rank, tp_size)
            dp_rank = rank // context_replica_size
            axis_size, axis_rank = 0, 0
        elif strategy == "expert":
            dp_size = world // expert_replica_size
            local_rank = rank % expert_replica_size
            ep_rank, tp_rank = divmod(local_rank, tp_size)
            dp_rank = rank // expert_replica_size
            axis_size, axis_rank = 0, 0
        else:
            dp_size = world // (tp_size if strategy == "tensor" else 1)
            if strategy == "tensor":
                tp_rank, dp_rank = rank % tp_size, rank // tp_size
                axis_size, axis_rank = tp_size, tp_rank
            else:
                dp_rank, axis_size, axis_rank = rank, 1, 0
        tp_group = dp_group = cp_group = pp_group = ep_group = None
        if strategy == "pipeline":
            if tp_size > 1:
                for base in range(0, world, pipeline_replica_size):
                    for stage_index in range(pp_size):
                        ranks = [base + stage_index * tp_size + offset for offset in range(tp_size)]
                        group = dist.new_group(ranks=ranks)
                        if rank in ranks:
                            tp_group = group
            for base in range(0, world, pipeline_replica_size):
                for tp_offset in range(tp_size):
                    ranks = [base + stage_index * tp_size + tp_offset for stage_index in range(pp_size)]
                    group = dist.new_group(ranks=ranks)
                    if rank in ranks:
                        pp_group = group
            if dp_size > 1:
                for local in range(pipeline_replica_size):
                    ranks = [local + index * pipeline_replica_size for index in range(dp_size)]
                    group = dist.new_group(ranks=ranks)
                    if local == rank % pipeline_replica_size:
                        dp_group = group
        elif strategy in ("context", "expert"):
            axis_size = cp_size if strategy == "context" else ep_size
            axis_name = "context" if strategy == "context" else "expert"
            if tp_size > 1:
                for base in range(0, world, context_replica_size if axis_name == "context" else expert_replica_size):
                    for axis_index in range(axis_size):
                        ranks = [base + axis_index * tp_size + offset for offset in range(tp_size)]
                        group = dist.new_group(ranks=ranks)
                        if rank in ranks:
                            tp_group = group
            replica_size = context_replica_size if axis_name == "context" else expert_replica_size
            for base in range(0, world, replica_size):
                for tp_offset in range(tp_size):
                    ranks = [base + axis_index * tp_size + tp_offset for axis_index in range(axis_size)]
                    group = dist.new_group(ranks=ranks)
                    if rank in ranks:
                        if axis_name == "context":
                            cp_group = group
                        else:
                            ep_group = group
            if dp_size > 1:
                for local in range(replica_size):
                    ranks = [local + index * replica_size for index in range(dp_size)]
                    group = dist.new_group(ranks=ranks)
                    if local == rank % replica_size:
                        dp_group = group
        elif axis_size > 1:
            for start in range(0, world, axis_size):
                group = dist.new_group(ranks=list(range(start, start + axis_size)))
                if start <= rank < start + axis_size:
                    if strategy == "tensor":
                        tp_group = group
            if dp_size > 1:
                for offset in range(axis_size):
                    group = dist.new_group(ranks=[offset + index * axis_size for index in range(dp_size)])
                    if axis_rank == offset:
                        dp_group = group
        seed = _whole(config["seed"], "seed", 0, 2 ** 31 - 1)
        learning_rate = _number(config["learning_rate"], "learning_rate", 1e-6, 1.0)
        weight_decay = _number(config["weight_decay"], "weight_decay", 0.0, 1.0)
        max_grad_norm = _number(config["max_grad_norm"], "max_grad_norm", 0.01, 1e6)
        evaluation_every = _whole(config["eval_every"], "eval_every", 0, 10_000_000)
        evaluation_batches = _whole(config["eval_batches"], "eval_batches", 1, 4096)
        checkpoint_every = _whole(config["checkpoint_every"], "checkpoint_every", 0, 10 ** 9)
        retention = _whole(config["checkpoint_retention"], "checkpoint_retention", 1, 20)
        log_every = _whole(config["log_every"], "log_every", 0, 10_000_000)
        auxiliary_coefficient = _number(config["moe_aux_coef"], "moe_aux_coef", 0.0, 1.0)
        warmup = config["warmup_steps"]
        warmup = max(1, min(steps // 10, 20)) if warmup is None else _whole(warmup, "warmup_steps", 0, steps)
        stop_after = config.get("stop_after")
        stop_step = steps if stop_after is None else _whole(stop_after, "stop_after", 1, steps)
        checkpoint_folder = Path(config["checkpoint_dir"] or (Path(config["output_dir"] or ".") / "checkpoint"))
        if strategy == "fsdp2" and (checkpoint_folder / "metadata.json").exists():
            if not config["resume"] or Path(config["resume"]).resolve() != checkpoint_folder.resolve():
                raise ValueError("An existing checkpoint would be overwritten. Resume it or use a fresh checkpoint directory.")
        corpus = ShardedCorpus(config["corpus_manifest"], verify_shards=bool(config["verify_corpus"]),
                               rank=rank, world=world)
        if world > 1:
            digests = [None] * world
            dist.all_gather_object(digests, corpus.manifest["manifest_digest"])
            if len(set(digests)) != 1:
                raise ValueError("Workers must share the same corpus manifest.")
        if corpus.vocab_size != model_config["vocab"]:
            raise ValueError(f"Model vocabulary ({model_config['vocab']}) does not match corpus vocabulary ({corpus.vocab_size}).")
        if sequence + 1 > corpus.train_tokens or sequence + 1 > corpus.validation_tokens:
            raise ValueError("Sequence length exceeds the corpus split length.")

        tokenizer = None
        if strategy == "fsdp2" and corpus.manifest.get("tokenizer") != BYTE_TOKENIZER:
            from modelanvil.runners.training.frontier.tokenizer_fast import load_corpus_tokenizer
            info = corpus.manifest.get("tokenizer")
            if not isinstance(info, dict) or not info.get("digest"):
                raise ValueError("FSDP2 needs a tokenizer with a digest in the corpus manifest.")
            name = info.get("file")
            if not isinstance(name, str) or not name or name.startswith(".") or Path(name).name != name or "\\" in name:
                raise ValueError("The corpus needs its tokenizer artifact beside manifest.json.")
            tokenizer = load_corpus_tokenizer(corpus.manifest_path.parent / name, expected=info)
            if tokenizer.vocab_size != corpus.vocab_size:
                raise ValueError("Corpus and tokenizer vocabulary sizes differ.")
        if strategy == "fsdp2" and tokenizer is None and corpus.vocab_size != BYTE_TOKENIZER["vocab_size"]:
            raise ValueError("The byte tokenizer requires a 260-token vocabulary.")
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.manual_seed_all(seed)
        sharded = None
        cos_pipeline = sin_pipeline = None
        model_dtype = torch.float32
        pipeline_tp_sharded: set[int] = set()
        tp_sharded_ids: set[int] = set()
        if strategy == "pipeline":
            model = PipelineStage(model_config, stage, pp_size, seed=seed, tp_size=tp_size, tp_rank=tp_rank,
                                  tp_group=tp_group).to(device)
            model.activation_checkpointing = config["activation_checkpointing"]
            parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
            model_dtype = next(model.parameters()).dtype
            cos_pipeline, sin_pipeline = _rope_cache(sequence, model_config["head_dim"], device, model_dtype)
            for module in model.modules():
                if isinstance(module, (ColumnParallelLinear, RowParallelLinear)):
                    pipeline_tp_sharded.add(id(module.weight))
        elif strategy == "fsdp2":
            from modelanvil.runners.training.frontier.full_shard import build_sharded_model

            model = build_sharded_model(model_config, device, seed=seed, precision=config["precision"],
                                        activation_checkpointing=config["activation_checkpointing"],
                                        initialize=not config["resume"])
            parameters = list(model.parameters())
        else:
            model = GPT(model_config, tp_size=tp_size, tp_rank=tp_rank, tp_group=tp_group,
                        cp_size=cp_size, cp_rank=cp_rank, cp_group=cp_group, ep_size=ep_size, ep_rank=ep_rank,
                        ep_group=ep_group, seed=seed).to(device)
            model.activation_checkpointing = config["activation_checkpointing"]
            if strategy in ("tensor", "context", "expert") and tp_size > 1:
                for module in model.modules():
                    if isinstance(module, (ColumnParallelLinear, RowParallelLinear)):
                        tp_sharded_ids.add(id(module.weight))
            if strategy == "fsdp":
                sharded = ShardedModel(model, world, rank)
                sharded.shard.data = sharded.shard.data.to(device)
                parameters = [sharded.shard]
            else:
                if dp_size > 1:
                    model = torch.nn.parallel.DistributedDataParallel(
                        model, process_group=dp_group if strategy in ("tensor", "context", "expert") else None,
                        device_ids=[device.index] if device.type == "cuda" else None,
                        find_unused_parameters=bool(model_config.get("moe")))
                parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
        optimizer = torch.optim.AdamW(parameters, lr=learning_rate, weight_decay=weight_decay, betas=(0.9, 0.95))
        global_batch = micro * accumulation * dp_size
        start_step, samples_seen, resumed = 0, 0, False
        if strategy == "fsdp2":
            from modelanvil.runners.training.frontier.shard_checkpoint import load_sharded, read_metadata, save_sharded

            recipe = {key: config[key] for key in (
                "steps", "seed", "precision", "learning_rate", "weight_decay", "max_grad_norm", "moe_aux_coef",
                "sequence_length", "micro_batch_size", "gradient_accumulation_steps", "warmup_steps",
            )}
            recipe["manifest_digest"] = corpus.manifest["manifest_digest"]
            recipe["sampler"] = "packed-stride-v1"
        if config["resume"]:
            resume_dir = Path(config["resume"])
            if strategy == "fsdp2":
                metadata = read_metadata(resume_dir)
                load_sharded(resume_dir, model, metadata, optimizer=optimizer, recipe=recipe)
            else:
                metadata = load_checkpoint(resume_dir, rank=rank, world=world, model=model, sharded=sharded,
                                           optimizer=optimizer, config_digest=config_digest, strategy=strategy,
                                           tp_size=tp_size, cp_size=cp_size, pp_size=pp_size, ep_size=ep_size)
            start_step, samples_seen, resumed = metadata["step"], metadata["samples_seen"], True
        if start_step >= stop_step:
            raise ValueError("The target step (steps or stop_after) must be greater than the checkpoint step.")
        rank0 = rank == 0
        if rank0 and config["output_dir"]:
            Path(config["output_dir"]).mkdir(parents=True, exist_ok=True)

        def forward_loss(rows: torch.Tensor, targets: torch.Tensor):
            if strategy == "fsdp":
                sharded.sync()
            return model(rows, targets)

        def autocast_context():
            if device.type == "cuda" and config.get("precision") == "bf16":
                return torch.autocast("cuda", dtype=torch.bfloat16)
            return contextlib.nullcontext()

        loss_world = dp_size
        loss_group = dp_group if strategy in ("tensor", "context", "expert") else None

        def slice_window(window, *, context_chunks: bool = True):
            if not context_chunks or cp_size == 1:
                return window[:-1].tolist(), window[1:].tolist()
            chunk = sequence // cp_size
            start = cp_rank * chunk
            return window[start:start + chunk].tolist(), window[start + 1:start + chunk + 1].tolist()

        def batch_for(step_index: int, micro_index: int):
            rows, targets = [], []
            for item in range(micro):
                sample_id = step_index * global_batch + dp_rank * micro * accumulation + micro_index * micro + item
                window = (corpus.training_window(sample_id, sequence, seed) if strategy == "fsdp2"
                          else corpus.sample_window("train", sample_id, sequence + 1, seed))
                row, target = slice_window(window)
                rows.append(row)
                targets.append(target)
            return (torch.tensor(rows, dtype=torch.long, device=device),
                    torch.tensor(targets, dtype=torch.long, device=device))

        activation_shape = (micro, sequence, model_config["hidden"])

        def pipeline_send(tensor: torch.Tensor, dst: int) -> None:
            dist.send(tensor.detach().to(dtype=torch.float32).contiguous(), dst=dst)

        def pipeline_recv(shape: tuple[int, ...], src: int, *, grad: bool) -> torch.Tensor:
            buffer = torch.empty(shape, dtype=torch.float32, device=device)
            dist.recv(buffer, src=src)
            if buffer.dtype != model_dtype:
                buffer = buffer.to(dtype=model_dtype)
            if grad:
                buffer.requires_grad_(True)
            return buffer

        def evaluate_pipeline(split: str, batches: int, *, partition: bool) -> float:
            model.eval()
            total_loss, total_count, local_auxiliary = 0.0, 0, 0.0
            if split == "validation":
                starts = corpus.validation_starts(batches, sequence + 1)
                items = [("validation", start) for index, start in enumerate(starts)
                         if not partition or index % dp_size == dp_rank]
            else:
                items = [("train", index * global_batch + dp_rank * micro * accumulation) for index in range(batches)]
            with torch.no_grad():
                for kind, pointer in items:
                    if stage == 0:
                        window = (corpus.window("validation", pointer, sequence + 1) if kind == "validation"
                                  else corpus.sample_window("train", pointer, sequence + 1, seed))
                        rows = torch.tensor([window[:-1].tolist()], dtype=torch.long, device=device)
                        output, auxiliary = model(rows, cos_pipeline, sin_pipeline)
                        local_auxiliary += float(auxiliary)
                        pipeline_send(output, rank + tp_size)
                    else:
                        hidden = pipeline_recv((1, sequence, model_config["hidden"]), rank - tp_size, grad=False)
                        output, auxiliary = model(hidden, cos_pipeline, sin_pipeline)
                        local_auxiliary += float(auxiliary)
                        if stage == pp_size - 1:
                            window = (corpus.window("validation", pointer, sequence + 1) if kind == "validation"
                                      else corpus.sample_window("train", pointer, sequence + 1, seed))
                            targets = torch.tensor([window[1:].tolist()], dtype=torch.long, device=device)
                            loss = F.cross_entropy(output.reshape(-1, output.shape[-1]).float(), targets.reshape(-1))
                            total_loss += float(loss)
                            total_count += 1
                        else:
                            pipeline_send(output, rank + tp_size)
            packed = torch.tensor([total_loss + auxiliary_coefficient * local_auxiliary, float(total_count)],
                                  dtype=torch.float64, device=device)
            dist.all_reduce(packed, op=dist.ReduceOp.SUM)
            model.train()
            return float(packed[0]) / max(1.0, float(packed[1]))

        def evaluate(split: str, batches: int, *, partition: bool) -> float:
            if strategy == "pipeline":
                return evaluate_pipeline(split, batches, partition=partition)
            model.eval()
            total_loss, total_count = 0.0, 0
            with torch.no_grad():
                if split == "validation":
                    starts = corpus.validation_starts(batches, sequence + 1)
                    # Sharded forward involves collectives. Pad the last round
                    # so even ranks without a validation row participate.
                    width = loss_world if partition else 1
                    for base in range(0, len(starts), width):
                        index = base + (dp_rank if partition else 0)
                        if index >= len(starts) and strategy not in ("fsdp", "fsdp2"):
                            continue
                        window = corpus.window("validation", starts[index % len(starts)], sequence + 1)
                        row, target = slice_window(window)
                        rows = torch.tensor([row], dtype=torch.long, device=device)
                        targets = torch.tensor([target], dtype=torch.long, device=device)
                        with autocast_context():
                            cross_entropy, auxiliary = forward_loss(rows, targets)
                            loss = cross_entropy + auxiliary_coefficient * auxiliary.float()
                        if index < len(starts):
                            total_loss += float(loss) * rows.shape[0]
                            total_count += rows.shape[0]
                else:
                    for index in range(batches):
                        rows, targets = batch_for(index, 0)
                        with autocast_context():
                            cross_entropy, auxiliary = forward_loss(rows, targets)
                            loss = cross_entropy + auxiliary_coefficient * auxiliary.float()
                        total_loss += float(loss) * rows.shape[0]
                        total_count += rows.shape[0]
            if strategy == "context" and cp_size > 1:
                packed = torch.tensor([total_loss, float(total_count)], dtype=torch.float64, device=device)
                dist.all_reduce(packed, op=dist.ReduceOp.SUM, group=cp_group)
                total_loss, total_count = float(packed[0]), float(packed[1])
            if loss_world > 1:
                packed = torch.tensor([total_loss, float(total_count)], dtype=torch.float64, device=device)
                dist.all_reduce(packed, op=dist.ReduceOp.SUM, group=loss_group)
                total_loss, total_count = float(packed[0]), float(packed[1])
            model.train()
            return total_loss / max(1.0, total_count)

        initial_validation = evaluate("validation", evaluation_batches, partition=True) if not resumed else None
        initial_train = evaluate("train", 4, partition=False) if not resumed else None
        history: list[dict[str, Any]] = []
        checkpoint_metadata: dict[str, Any] | None = None
        last_train_loss: float | None = None
        started = time.monotonic()

        def finish_pipeline_step(local_loss: float, local_auxiliary: float) -> tuple[float, float]:
            loss_value = torch.tensor(local_loss + auxiliary_coefficient * local_auxiliary, device=device)
            dist.all_reduce(loss_value, op=dist.ReduceOp.SUM)
            mean_loss = float(loss_value) / (dp_size * tp_size)
            if model_config["tied"]:
                tied_offset = (pp_size - 1) * tp_size
                if stage == 0:
                    grad = model.wte.weight.grad
                    dist.send(grad.detach().contiguous(), dst=rank + tied_offset)
                    received = torch.empty_like(grad)
                    dist.recv(received, src=rank + tied_offset)
                    grad.copy_(received)
                elif stage == pp_size - 1:
                    grad = model.lm_head.weight.grad
                    sender = rank - tied_offset
                    received = torch.empty_like(grad)
                    dist.recv(received, src=sender)
                    total_grad = received + grad
                    grad.copy_(total_grad)
                    dist.send(total_grad.contiguous(), dst=sender)
                _barrier()
            for parameter in parameters:
                if parameter.grad is None:
                    parameter.grad = torch.zeros_like(parameter)
                if dp_size > 1:
                    dist.all_reduce(parameter.grad, op=dist.ReduceOp.SUM, group=dp_group)
                    parameter.grad.div_(dp_size)
            excluded_tied = id(model.lm_head.weight) if model_config["tied"] and stage == pp_size - 1 else None
            sharded_square = sum(float(parameter.grad.detach().pow(2).sum()) for parameter in parameters
                                 if id(parameter) in pipeline_tp_sharded)
            replicated_square = sum(float(parameter.grad.detach().pow(2).sum()) for parameter in parameters
                                    if id(parameter) not in pipeline_tp_sharded and id(parameter) != excluded_tied)
            if tp_size > 1:
                sharded_tensor = torch.tensor(sharded_square, dtype=torch.float64, device=device)
                dist.all_reduce(sharded_tensor, op=dist.ReduceOp.SUM, group=tp_group)
                replicated_tensor = torch.tensor(replicated_square, dtype=torch.float64, device=device)
                dist.all_reduce(replicated_tensor, op=dist.ReduceOp.SUM, group=tp_group)
                sharded_square = float(sharded_tensor)
                replicated_square = float(replicated_tensor) / tp_size
            packed_sharded = torch.tensor(sharded_square, dtype=torch.float64, device=device)
            dist.all_reduce(packed_sharded, op=dist.ReduceOp.SUM, group=pp_group)
            packed_replicated = torch.tensor(replicated_square, dtype=torch.float64, device=device)
            dist.all_reduce(packed_replicated, op=dist.ReduceOp.SUM, group=pp_group)
            gradient_norm = math.sqrt(max(0.0, float(packed_sharded) + float(packed_replicated)))
            coefficient = min(1.0, max_grad_norm / (gradient_norm + 1e-6))
            if coefficient < 1.0:
                for parameter in parameters:
                    parameter.grad.mul_(coefficient)
            optimizer.step()
            return mean_loss, gradient_norm

        def run_pipeline_1f1b_step(step: int) -> tuple[float, float]:
            aux_scale = auxiliary_coefficient / accumulation
            pending_sends: list[tuple[Any, torch.Tensor]] = []
            saved_1f1b: list[Any] = [None] * accumulation
            local_auxiliary = 0.0
            local_loss = 0.0

            def send_async(tensor: torch.Tensor, dst: int) -> None:
                payload = tensor.detach().to(dtype=torch.float32).contiguous()
                pending_sends.append((dist.isend(payload, dst=dst), payload))

            def recv_async(shape: tuple[int, ...], src: int, *, grad: bool) -> torch.Tensor:
                buffer = torch.empty(shape, dtype=torch.float32, device=device)
                request = dist.irecv(buffer, src=src)
                request.wait()
                if buffer.dtype != model_dtype:
                    buffer = buffer.to(dtype=model_dtype)
                if grad:
                    buffer.requires_grad_(True)
                return buffer

            def run_forward(micro_index: int) -> None:
                nonlocal local_auxiliary
                if stage == 0:
                    rows, _ = batch_for(step, micro_index)
                    output, auxiliary = model(rows, cos_pipeline, sin_pipeline)
                    local_auxiliary += float(auxiliary.detach()) / accumulation
                    send_async(output, rank + tp_size)
                    saved_1f1b[micro_index] = (output, auxiliary)
                else:
                    hidden = recv_async(activation_shape, rank - tp_size, grad=True)
                    output, auxiliary = model(hidden, cos_pipeline, sin_pipeline)
                    local_auxiliary += float(auxiliary.detach()) / accumulation
                    if stage == pp_size - 1:
                        _, targets = batch_for(step, micro_index)
                        loss = F.cross_entropy(output.reshape(-1, output.shape[-1]).float(),
                                               targets.reshape(-1)) / accumulation
                        saved_1f1b[micro_index] = (hidden, output, loss, auxiliary)
                    else:
                        send_async(output, rank + tp_size)
                        saved_1f1b[micro_index] = (hidden, output, auxiliary)

            def run_backward(micro_index: int) -> None:
                nonlocal local_loss
                if stage == pp_size - 1:
                    hidden, output, loss, auxiliary = saved_1f1b[micro_index]
                    tensors, grads = [loss], [torch.ones_like(loss)]
                    if auxiliary_coefficient and auxiliary.requires_grad:
                        tensors.append(auxiliary * aux_scale)
                        grads.append(torch.ones_like(auxiliary * aux_scale))
                    torch.autograd.backward(tensors, grads)
                    local_loss += float(loss.detach()) * accumulation
                    outgoing = hidden.grad.detach().to(dtype=torch.float32).contiguous()
                    pending_sends.append((dist.isend(outgoing, dst=rank - tp_size), outgoing))
                elif stage == 0:
                    incoming = recv_async(activation_shape, rank + tp_size, grad=False)
                    output, auxiliary = saved_1f1b[micro_index]
                    tensors, grads = [output], [incoming]
                    if auxiliary_coefficient and auxiliary.requires_grad:
                        tensors.append(auxiliary * aux_scale)
                        grads.append(torch.ones_like(auxiliary * aux_scale))
                    torch.autograd.backward(tensors, grads)
                else:
                    hidden, output, auxiliary = saved_1f1b[micro_index]
                    incoming = recv_async(activation_shape, rank + tp_size, grad=False)
                    tensors, grads = [output], [incoming]
                    if auxiliary_coefficient and auxiliary.requires_grad:
                        tensors.append(auxiliary * aux_scale)
                        grads.append(torch.ones_like(auxiliary * aux_scale))
                    torch.autograd.backward(tensors, grads)
                    outgoing = hidden.grad.detach().to(dtype=torch.float32).contiguous()
                    pending_sends.append((dist.isend(outgoing, dst=rank - tp_size), outgoing))
                saved_1f1b[micro_index] = None

            warmup_microbatches = min(accumulation, pp_size - stage)
            for micro_index in range(warmup_microbatches):
                run_forward(micro_index)
            for micro_index in range(accumulation - warmup_microbatches):
                run_backward(micro_index)
                run_forward(warmup_microbatches + micro_index)
            for micro_index in range(accumulation - warmup_microbatches, accumulation):
                run_backward(micro_index)
            for request, _payload in pending_sends:
                request.wait()
            local_loss /= accumulation
            return finish_pipeline_step(local_loss, local_auxiliary)

        for step in range(start_step, stop_step):
            optimizer.param_groups[0]["lr"] = _learning_rate(learning_rate, step, steps, warmup)
            optimizer.zero_grad(set_to_none=True)
            if strategy == "pipeline" and pipeline_schedule == "1f1b":
                mean_loss, gradient_norm = run_pipeline_1f1b_step(step)
            elif strategy == "pipeline":
                aux_scale = auxiliary_coefficient / accumulation
                saved: list[Any] = []
                local_auxiliary = 0.0
                if stage == 0:
                    for micro_index in range(accumulation):
                        rows, _ = batch_for(step, micro_index)
                        output, auxiliary = model(rows, cos_pipeline, sin_pipeline)
                        local_auxiliary += float(auxiliary.detach()) / accumulation
                        pipeline_send(output, rank + tp_size)
                        saved.append((output, auxiliary))
                else:
                    for micro_index in range(accumulation):
                        hidden = pipeline_recv(activation_shape, rank - tp_size, grad=True)
                        output, auxiliary = model(hidden, cos_pipeline, sin_pipeline)
                        local_auxiliary += float(auxiliary.detach()) / accumulation
                        if stage == pp_size - 1:
                            _, targets = batch_for(step, micro_index)
                            loss = F.cross_entropy(output.reshape(-1, output.shape[-1]).float(),
                                                   targets.reshape(-1)) / accumulation
                            saved.append((hidden, output, loss, auxiliary))
                        else:
                            pipeline_send(output, rank + tp_size)
                            saved.append((hidden, output, auxiliary))
                if stage == pp_size - 1:
                    local_loss = 0.0
                    for micro_index in range(accumulation):
                        hidden, output, loss, auxiliary = saved[micro_index]
                        tensors, grads = [loss], [torch.ones_like(loss)]
                        if auxiliary_coefficient and auxiliary.requires_grad:
                            tensors.append(auxiliary * aux_scale)
                            grads.append(torch.ones_like(auxiliary * aux_scale))
                        torch.autograd.backward(tensors, grads)
                        local_loss += float(loss.detach()) * accumulation
                        pipeline_send(hidden.grad, rank - tp_size)
                    local_loss /= accumulation
                else:
                    for micro_index in range(accumulation):
                        incoming = torch.empty(activation_shape, dtype=torch.float32, device=device)
                        dist.recv(incoming, src=rank + tp_size)
                        if incoming.dtype != model_dtype:
                            incoming = incoming.to(dtype=model_dtype)
                        if stage == 0:
                            output, auxiliary = saved[micro_index]
                            tensors, grads = [output], [incoming]
                            if auxiliary_coefficient and auxiliary.requires_grad:
                                tensors.append(auxiliary * aux_scale)
                                grads.append(torch.ones_like(auxiliary * aux_scale))
                            torch.autograd.backward(tensors, grads)
                        else:
                            hidden, output, auxiliary = saved[micro_index]
                            tensors, grads = [output], [incoming]
                            if auxiliary_coefficient and auxiliary.requires_grad:
                                tensors.append(auxiliary * aux_scale)
                                grads.append(torch.ones_like(auxiliary * aux_scale))
                            torch.autograd.backward(tensors, grads)
                            pipeline_send(hidden.grad, rank - tp_size)
                    local_loss = 0.0
                mean_loss, gradient_norm = finish_pipeline_step(local_loss, local_auxiliary)
            else:
                step_loss = 0.0
                for micro_index in range(accumulation):
                    rows, targets = batch_for(step, micro_index)
                    context = contextlib.nullcontext()
                    if strategy in ("ddp", "tensor", "context", "expert") and dp_size > 1 and accumulation > 1 and micro_index < accumulation - 1:
                        context = model.no_sync()
                    with context:
                        with autocast_context():
                            cross_entropy, auxiliary = forward_loss(rows, targets)
                            auxiliary_term = auxiliary_coefficient * auxiliary.float()
                            objective = cross_entropy + auxiliary_term
                            # Expert-parallel router gradients are summed across EP ranks; scale the shared
                            # auxiliary term so the summed router gradient matches the single-model objective.
                            backward_objective = cross_entropy + auxiliary_term / ep_size if strategy == "expert" else objective
                        (backward_objective / accumulation).backward()
                    step_loss += float(objective.detach()) / accumulation
                if strategy == "context" and cp_size > 1:
                    chunk_loss = torch.tensor(step_loss, device=device)
                    dist.all_reduce(chunk_loss, op=dist.ReduceOp.SUM, group=cp_group)
                    step_loss = float(chunk_loss) / cp_size
                if loss_world > 1:
                    mean_loss = torch.tensor(step_loss, device=device)
                    dist.all_reduce(mean_loss, op=dist.ReduceOp.SUM, group=loss_group)
                    mean_loss = float(mean_loss) / loss_world
                else:
                    mean_loss = step_loss
                if strategy == "fsdp":
                    sharded.finish_gradients()
                    gradient_norm = sharded.clip_grad_norm(max_grad_norm)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                elif strategy == "tensor":
                    sharded_square = sum(float(parameter.grad.detach().pow(2).sum()) for parameter in parameters
                                         if parameter.grad is not None and id(parameter) in tp_sharded_ids)
                    replicated_square = sum(float(parameter.grad.detach().pow(2).sum()) for parameter in parameters
                                            if parameter.grad is not None and id(parameter) not in tp_sharded_ids)
                    packed_sharded = torch.tensor(sharded_square, dtype=torch.float64, device=device)
                    packed_replicated = torch.tensor(replicated_square, dtype=torch.float64, device=device)
                    dist.all_reduce(packed_sharded, op=dist.ReduceOp.SUM, group=tp_group)
                    dist.all_reduce(packed_replicated, op=dist.ReduceOp.SUM, group=tp_group)
                    gradient_norm = math.sqrt(max(0.0, float(packed_sharded) + float(packed_replicated) / tp_size))
                    coefficient = min(1.0, max_grad_norm / (gradient_norm + 1e-6))
                    if coefficient < 1.0:
                        for parameter in parameters:
                            if parameter.grad is not None:
                                parameter.grad.mul_(coefficient)
                    optimizer.step()
                elif strategy == "context":
                    if cp_size > 1:
                        for parameter in parameters:
                            if parameter.grad is None:  # unused routed experts must still join the collective with a zero contribution
                                parameter.grad = torch.zeros_like(parameter)
                            dist.all_reduce(parameter.grad, op=dist.ReduceOp.SUM, group=cp_group)
                            parameter.grad.div_(cp_size)
                    if tp_size > 1:
                        sharded_square = sum(float(parameter.grad.detach().pow(2).sum()) for parameter in parameters
                                             if id(parameter) in tp_sharded_ids)
                        replicated_square = sum(float(parameter.grad.detach().pow(2).sum()) for parameter in parameters
                                                if id(parameter) not in tp_sharded_ids)
                        packed_sharded = torch.tensor(sharded_square, dtype=torch.float64, device=device)
                        packed_replicated = torch.tensor(replicated_square, dtype=torch.float64, device=device)
                        dist.all_reduce(packed_sharded, op=dist.ReduceOp.SUM, group=tp_group)
                        dist.all_reduce(packed_replicated, op=dist.ReduceOp.SUM, group=tp_group)
                        gradient_norm = math.sqrt(max(0.0, float(packed_sharded) + float(packed_replicated) / tp_size))
                        coefficient = min(1.0, max_grad_norm / (gradient_norm + 1e-6))
                        if coefficient < 1.0:
                            for parameter in parameters:
                                if parameter.grad is not None:
                                    parameter.grad.mul_(coefficient)
                    else:
                        gradient_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm))
                    optimizer.step()
                elif strategy == "expert":
                    plain_model = model.module if hasattr(model, "module") else model
                    expert_ids: set[int] = set()
                    for module in plain_model.modules():
                        if isinstance(module, MoE):
                            for parameter in module.router.parameters():
                                if parameter.grad is None:
                                    parameter.grad = torch.zeros_like(parameter)
                                dist.all_reduce(parameter.grad, op=dist.ReduceOp.SUM, group=ep_group)
                            for parameter in module.expert.parameters():
                                expert_ids.add(id(parameter))
                    local_expert = sum(float(parameter.grad.detach().pow(2).sum()) for parameter in parameters
                                       if parameter.grad is not None and id(parameter) in expert_ids)
                    fixed_sharded = sum(float(parameter.grad.detach().pow(2).sum()) for parameter in parameters
                                        if parameter.grad is not None and id(parameter) in tp_sharded_ids
                                        and id(parameter) not in expert_ids)
                    replicated = sum(float(parameter.grad.detach().pow(2).sum()) for parameter in parameters
                                     if parameter.grad is not None and id(parameter) not in tp_sharded_ids
                                     and id(parameter) not in expert_ids)
                    expert_tensor = torch.tensor(local_expert, dtype=torch.float64, device=device)
                    fixed_tensor = torch.tensor(fixed_sharded, dtype=torch.float64, device=device)
                    if tp_size > 1:
                        dist.all_reduce(expert_tensor, op=dist.ReduceOp.SUM, group=tp_group)
                        dist.all_reduce(fixed_tensor, op=dist.ReduceOp.SUM, group=tp_group)
                    dist.all_reduce(expert_tensor, op=dist.ReduceOp.SUM, group=ep_group)
                    gradient_norm = math.sqrt(max(0.0, float(expert_tensor) + float(fixed_tensor) + replicated))
                    coefficient = min(1.0, max_grad_norm / (gradient_norm + 1e-6))
                    if coefficient < 1.0:
                        for parameter in parameters:
                            if parameter.grad is not None:
                                parameter.grad.mul_(coefficient)
                    optimizer.step()
                else:
                    gradient_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm))
                    optimizer.step()
            last_train_loss = mean_loss
            samples_seen = (step + 1) * global_batch
            record: dict[str, Any] = {"step": step + 1, "train_loss": round(mean_loss, 6), "grad_norm": round(gradient_norm, 6),
                                      "learning_rate": round(optimizer.param_groups[0]["lr"], 8)}
            if evaluation_every and ((step + 1) % evaluation_every == 0 or step + 1 == stop_step):
                record["validation_loss"] = round(evaluate("validation", evaluation_batches, partition=True), 6)
            if not math.isfinite(mean_loss) or not math.isfinite(gradient_norm):
                raise FloatingPointError(f"Non-finite training loss or gradient at step {step + 1}.")
            if rank0 and log_every and ((step + 1) % log_every == 0 or step + 1 == stop_step):
                history.append(record)
                if strategy == "fsdp2" and config["output_dir"]:
                    with (Path(config["output_dir"]) / "history.jsonl").open("a") as stream:
                        stream.write(json.dumps(record, allow_nan=False) + "\n")
                    if len(history) > 1000:
                        del history[:500]
            due = checkpoint_every and (step + 1) % checkpoint_every == 0
            if due or (step + 1 == stop_step and (checkpoint_every or strategy == "fsdp2")):
                if strategy == "fsdp2":
                    checkpoint_metadata = save_sharded(
                        checkpoint_folder, model, optimizer, step=step + 1, samples_seen=samples_seen, recipe=recipe,
                        tokenizer_info=corpus.manifest["tokenizer"], tokenizer=tokenizer, retention=retention)
                else:
                    checkpoint_metadata = save_checkpoint(
                        checkpoint_folder, strategy=strategy, rank=rank, world=world, model=model, sharded=sharded,
                        optimizer=optimizer, step=step + 1, samples_seen=samples_seen, config_digest=config_digest,
                        model_config=model_config, seed=seed, learning_rate=learning_rate, weight_decay=weight_decay,
                        max_grad_norm=max_grad_norm, tp_size=tp_size, dp_size=dp_size, cp_size=cp_size,
                        pp_size=pp_size, ep_size=ep_size)
        final_validation = evaluate("validation", evaluation_batches, partition=True)
        final_train = last_train_loss
        if strategy == "fsdp":
            sharded.synchronize_full()
        plain = model.module if hasattr(model, "module") else model
        output_dir = Path(config["output_dir"]) if config["output_dir"] else None
        if output_dir is not None:
            if rank0:
                output_dir.mkdir(parents=True, exist_ok=True)
            _barrier()
            if strategy == "pipeline":
                _atomic_torch_save({name: tensor.detach().cpu() for name, tensor in plain.state_dict().items()},
                                   output_dir / f"model-rank-{rank}.pt")
            elif rank0 and strategy != "fsdp2":
                _atomic_torch_save({name: tensor.detach().cpu() for name, tensor in plain.state_dict().items()}, output_dir / "model.pt")
        _barrier()
        if strategy == "pipeline":
            local_sharded = sum(parameter.numel() for parameter in plain.parameters()
                                if id(parameter) in pipeline_tp_sharded)
            local_replicated = sum(parameter.numel() for parameter in plain.parameters()
                                   if id(parameter) not in pipeline_tp_sharded)
            sharded_count = torch.tensor(local_sharded, dtype=torch.float64, device=device)
            replicated_count = torch.tensor(local_replicated, dtype=torch.float64, device=device)
            if tp_size > 1:
                dist.all_reduce(sharded_count, op=dist.ReduceOp.SUM, group=tp_group)
                dist.all_reduce(replicated_count, op=dist.ReduceOp.SUM, group=tp_group)
                replicated_count = replicated_count / tp_size
            dist.all_reduce(sharded_count, op=dist.ReduceOp.SUM, group=pp_group)
            dist.all_reduce(replicated_count, op=dist.ReduceOp.SUM, group=pp_group)
            parameter_count = int(round(float(sharded_count) + float(replicated_count)))
            if model_config["tied"]:
                # The tied embedding/output weight is replicated on first and last stages; count it once.
                parameter_count -= model_config["vocab"] * model_config["hidden"]
        elif strategy == "expert":
            expert_ids = set()
            for module in plain.modules():
                if isinstance(module, MoE):
                    for parameter in module.expert.parameters():
                        expert_ids.add(id(parameter))
            local_expert = sum(parameter.numel() for parameter in plain.parameters() if id(parameter) in expert_ids)
            local_fixed = sum(parameter.numel() for parameter in plain.parameters()
                              if id(parameter) in tp_sharded_ids and id(parameter) not in expert_ids)
            replicated_count = sum(parameter.numel() for parameter in plain.parameters()
                                   if id(parameter) not in tp_sharded_ids and id(parameter) not in expert_ids)
            expert_count = torch.tensor(local_expert, dtype=torch.float64, device=device)
            fixed_count = torch.tensor(local_fixed, dtype=torch.float64, device=device)
            if tp_size > 1:
                dist.all_reduce(expert_count, op=dist.ReduceOp.SUM, group=tp_group)
                dist.all_reduce(fixed_count, op=dist.ReduceOp.SUM, group=tp_group)
            dist.all_reduce(expert_count, op=dist.ReduceOp.SUM, group=ep_group)
            parameter_count = int(round(float(expert_count) + float(fixed_count) + replicated_count))
        else:
            parameter_count = plain.parameter_count()
        # Measure the completed segment, including scheduled evaluation and
        # checkpoint writes. A resumed run should not count previous tokens.
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        measurements = torch.tensor([
            time.monotonic() - started,
            torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
            torch.cuda.max_memory_reserved(device) if device.type == "cuda" else 0,
        ], device=device, dtype=torch.float64)
        if world > 1:
            dist.all_reduce(measurements, op=dist.ReduceOp.MAX)
        duration, allocated, reserved = measurements.tolist()
        segment_tokens = (stop_step - start_step) * global_batch * sequence
        summary = {
            "runtime": RUNTIME_ID, "strategy": strategy, "world_size": world, "rank": rank, "device": str(device),
            "tp_size": tp_size, "dp_size": dp_size, "cp_size": cp_size, "pp_size": pp_size, "ep_size": ep_size,
            "pipeline_schedule": pipeline_schedule if strategy == "pipeline" else None,
            "backend": backend, "steps": steps, "stop_after": stop_step, "ran_to_step": stop_step,
            "complete": stop_step == steps, "start_step": start_step, "resumed": resumed,
            "sequence_length": sequence, "micro_batch_size": micro, "gradient_accumulation_steps": accumulation,
            "global_batch_samples": global_batch, "tokens_per_step": global_batch * sequence,
            "samples_seen": samples_seen, "tokens_processed": samples_seen * sequence,
            "model_config": model_config, "model_config_digest": config_digest,
            "parameter_count": parameter_count, "activation_checkpointing": config["activation_checkpointing"],
            "precision": config["precision"] if device.type == "cuda" else "fp32",
            "local_parameter_count": (sum(p.to_local().numel() for p in parameters) if strategy == "fsdp2"
                                      else sum(p.numel() for p in parameters)),
            "initial_train_loss": round(initial_train, 6) if initial_train is not None else None,
            "final_train_loss": round(final_train, 6) if final_train is not None else None,
            "initial_validation_loss": round(initial_validation, 6) if initial_validation is not None else None,
            "final_validation_loss": round(final_validation, 6),
            "history": history, "duration_seconds": round(duration, 6),
            "segment_tokens": segment_tokens, "tokens_per_second": round(segment_tokens / duration, 3),
            "peak_cuda_allocated_bytes": int(allocated) if device.type == "cuda" else None,
            "peak_cuda_reserved_bytes": int(reserved) if device.type == "cuda" else None,
            "checkpoint": None if checkpoint_metadata is None else {
                "dir": str(checkpoint_folder),
                "step": checkpoint_metadata["step"], "digest": checkpoint_metadata["digest"],
                "shards": len(checkpoint_metadata["shards"]), "strategy": checkpoint_metadata["strategy"]},
            "corpus": corpus.summary(),
            "execution": {"status": "executed_distributed_" + ("gpu" if device.type == "cuda" else "cpu"),
                          "scope": "Distributed scratch pretraining on tokenized shards. This run measures only the recorded model, hardware and layout."},
        }
        if output_dir is not None and rank0:
            (output_dir / "metrics.json").write_text(json.dumps(summary, allow_nan=False, indent=2))
        _barrier()
        return summary if rank == 0 else None
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


__all__ = [
    "CHECKPOINT_FORMAT", "GPT", "PipelineStage", "RUNTIME_ID", "ShardedModel", "SUPPORTED_STRATEGIES", "TRAINING_DEFAULTS",
    "load_checkpoint", "model_config_digest", "normalize_model_config", "resolve_device", "save_checkpoint", "train_worker",
]
