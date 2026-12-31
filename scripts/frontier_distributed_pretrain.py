#!/usr/bin/env python3
"""Distributed from-scratch pretraining entrypoint.

On a cluster, launch one process per GPU with torchrun and the environment launcher:

    torchrun --nnodes=$NODES --nproc_per_node=$GPUS --rdzv_backend=c10d \
        --rdzv_endpoint=$MASTER_ADDR:$MASTER_PORT \
        scripts/frontier_distributed_pretrain.py --model-config model-config.json \
        --corpus-manifest manifest.json --output-dir /shared/run --steps 1000 --strategy fsdp2 --precision bf16 --activation-checkpointing --stop-after 10

Locally (CPU, no torchrun needed) use the spawn launcher:

    python scripts/frontier_distributed_pretrain.py --launcher spawn --world-size 2 \
        --model-config model-config.json --corpus-manifest manifest.json --output-dir /tmp/run \
        --steps 12 --strategy fsdp --checkpoint-every 6

For FSDP2, resume the cluster example with the original total of 1000 steps.
Replace --stop-after 10 with --resume /shared/run/checkpoint.

Tensor model parallelism: pass ``--strategy tensor --tp-size 2`` (and a world size
divisible by ``--tp-size``). Each contiguous block of ``tp_size`` ranks shares one
replica and splits attention heads, KV heads, MLP/gate/up/down and expert weights;
the remaining ``world_size // tp_size`` replicas are data-parallel and synchronize
gradients over their own process group.

Context (sequence) parallelism: pass ``--strategy context --cp-size 2`` with a
``--sequence-length`` divisible by ``--cp-size``. Each contiguous block of
``cp_size`` ranks splits the sequence: every rank embeds and projects its local
token chunk, all-gathers the K/V chunks of the full sequence, attends its local
queries causally against all keys, and averages gradients over the context group;
the remaining ``world_size // cp_size`` replicas are data-parallel.

Pipeline parallelism: pass ``--strategy pipeline --pp-size 2`` on a dense or
MoE model with at least ``pp_size`` layers. The
first stage holds the embedding, each stage holds a contiguous block of layers,
and the last stage holds the final norm and output head. Micro-batches run in a
GPipe or non-interleaved 1F1B schedule with activations and gradients
sent between adjacent stages; the remaining ``world_size // pp_size`` replicas are
data-parallel.

Expert parallelism: pass ``--strategy expert --ep-size 2`` on a MoE model whose
expert count (and shared intermediate width, if any) is divisible by ``--ep-size``.
Each EP rank owns a disjoint slice of routed experts, computes expert outputs on the
replicated tokens, all-reduces the outputs and sums router parameter gradients over
the EP group; shared experts are tensor-sharded across the EP group. The remaining
``world_size // ep_size`` replicas are data-parallel.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def load_model_config(path: Path) -> dict:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and isinstance(raw.get("plan"), dict):
        raw = raw["plan"]
    if isinstance(raw, dict) and isinstance(raw.get("model"), dict) and isinstance(raw["model"].get("architecture_config"), dict):
        raw = raw["model"]["architecture_config"]
    if isinstance(raw, dict) and isinstance(raw.get("spec"), dict):
        raw = raw["spec"]
    if not isinstance(raw, dict):
        raise SystemExit("Model config must be a JSON object.")
    return raw


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Distributed from-scratch pretraining (PyTorch).")
    parser.add_argument("--model-config", "--config", dest="model_config", type=Path, required=True,
                        help="Frontier architecture document, model-config.json, or a full frontier plan JSON.")
    parser.add_argument("--inspect", action="store_true", help="Build only the shape graph without allocating weights.")
    parser.add_argument("--corpus-manifest", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--stop-after", type=int, default=None, help="Stop at this step (<= steps) and write a checkpoint; resume later.")
    parser.add_argument("--sequence-length", type=int, default=32)
    parser.add_argument("--micro-batch-size", type=int, default=2)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--strategy", choices=["ddp", "fsdp", "fsdp2", "tensor", "context", "pipeline", "expert"], default="ddp")
    parser.add_argument("--tp-size", type=int, default=1, help="Tensor-parallel size for --strategy tensor (>= 2).")
    parser.add_argument("--cp-size", type=int, default=1, help="Context-parallel size for --strategy context (>= 2).")
    parser.add_argument("--pp-size", type=int, default=1, help="Pipeline-parallel size for --strategy pipeline (>= 2).")
    parser.add_argument("--pipeline-schedule", choices=["gpipe", "1f1b"], default="gpipe",
                        help="Pipeline schedule: all-forwards-then-backwards gpipe (default) or 1F1B.")
    parser.add_argument("--ep-size", type=int, default=1, help="Expert-parallel size for --strategy expert (>= 2).")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--backend", choices=["gloo", "nccl"], default=None)
    parser.add_argument("--precision", choices=["fp32", "bf16"], default="fp32")
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--warmup-steps", type=int, default=None)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--eval-batches", type=int, default=4)
    parser.add_argument("--activation-checkpointing", action="store_true", help="Recompute decoder layers in backward.")
    parser.add_argument("--checkpoint-every", type=int, default=0)
    parser.add_argument("--checkpoint-retention", type=int, default=3, help="FSDP2 generations to keep (1-20).")
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=1)
    parser.add_argument("--moe-aux-coef", type=float, default=0.01)
    parser.add_argument("--no-verify-corpus", action="store_true")
    parser.add_argument("--world-size", type=int, default=1)
    parser.add_argument("--launcher", choices=["auto", "spawn", "env"], default="auto")
    args = parser.parse_args(argv)
    try:
        import torch  # noqa: F401
    except ImportError:
        print("PyTorch is not installed in this Python environment. Install requirements.gpu.txt to use the distributed runtime.", file=sys.stderr)
        return 2
    model_config = load_model_config(args.model_config)
    if args.world_size < 1:
        parser.error("--world-size must be at least 1.")
    if args.inspect:
        from modelanvil.runners.training.frontier.full_shard import model_skeleton
        from modelanvil.runners.training.frontier.runtime_config import normalize_model_config

        model = model_skeleton(normalize_model_config(model_config))
        parameters = model.parameter_count()
        print(json.dumps({
            "status": "shape_only", "parameters": parameters, "vocab_size": model.config["vocab"],
            "layers": len(model.layers), "world_size": args.world_size,
            "allocated_weight_bytes": sum(p.nbytes for p in model.parameters() if not p.is_meta),
            "planned_parameters": model_config.get("parameter_count_total"),
        }, indent=2))
        return 0
    if not args.corpus_manifest or not args.output_dir:
        parser.error("Training requires --corpus-manifest and --output-dir.")
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    settings = {
        "model_config": model_config, "corpus_manifest": str(args.corpus_manifest.resolve()),
        "steps": args.steps, "stop_after": args.stop_after, "sequence_length": args.sequence_length, "micro_batch_size": args.micro_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps, "strategy": args.strategy,
        "tp_size": args.tp_size, "cp_size": args.cp_size, "pp_size": args.pp_size, "ep_size": args.ep_size,
        "pipeline_schedule": args.pipeline_schedule,
        "device": args.device, "backend": args.backend, "precision": args.precision,
        "learning_rate": args.learning_rate, "weight_decay": args.weight_decay, "max_grad_norm": args.max_grad_norm,
        "warmup_steps": args.warmup_steps, "eval_every": args.eval_every, "eval_batches": args.eval_batches,
        "checkpoint_every": args.checkpoint_every, "checkpoint_retention": args.checkpoint_retention,
        "activation_checkpointing": args.activation_checkpointing,
        "checkpoint_dir": str(args.checkpoint_dir.resolve()) if args.checkpoint_dir else str(output_dir / "checkpoint"),
        "resume": str(args.resume.resolve()) if args.resume else None, "seed": args.seed,
        "log_every": args.log_every, "verify_corpus": not args.no_verify_corpus,
        "output_dir": str(output_dir), "moe_aux_coef": args.moe_aux_coef,
    }
    from modelanvil.runners.training.frontier.distributed import train_worker

    env_rank = os.environ.get("RANK")
    launcher = args.launcher
    if launcher == "auto":
        launcher = "env" if env_rank is not None else "spawn"
    if launcher == "env":
        if env_rank is None or "WORLD_SIZE" not in os.environ:
            parser.error("--launcher env needs RANK and WORLD_SIZE in the environment (use torchrun).")
        rank, world = int(env_rank), int(os.environ["WORLD_SIZE"])
        if args.world_size not in (1, world):
            parser.error(f"--world-size {args.world_size} does not match WORLD_SIZE {world}.")
        summary = train_worker(rank, world, None, settings)
        if summary:
            print(json.dumps({key: value for key, value in summary.items() if key != "history"}, indent=2))
        return 0
    import torch.multiprocessing as mp
    with tempfile.TemporaryDirectory(prefix="frontier-pretrain-init-") as work:
        address = (Path(work) / "store").as_uri()
        mp.spawn(train_worker, args=(args.world_size, address, settings), nprocs=args.world_size, join=True)
    metrics = json.loads((output_dir / "metrics.json").read_text(encoding="utf-8"))
    print(json.dumps({key: value for key, value in metrics.items() if key != "history"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
