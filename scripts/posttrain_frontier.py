#!/usr/bin/env python3
"""Tune a pretrained scratch model on assistant demonstrations and preference pairs."""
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


def main():
    from modelanvil.runners.training.frontier.planner import POST_DEFAULTS

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Completed FSDP2 pretraining checkpoint.")
    parser.add_argument("--data", type=Path, required=True, help="Directory containing sft, preferences and evaluation data files.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--until", choices=("sft", "dpo"), default="dpo")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-after", type=int, help="Absolute optimizer step across the two post-training stages.")
    parser.add_argument("--max-length", type=int, help="Reject longer inputs. Defaults to min(4096, context).")
    parser.add_argument("--eval-generate-tokens", type=int, default=0, help="Also compare greedy answers up to this limit.")
    parser.add_argument("--checkpoint-every", type=int, default=100)
    parser.add_argument("--checkpoint-retention", type=int, default=2)
    parser.add_argument("--activation-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    for name, value in POST_DEFAULTS.items():
        parser.add_argument("--" + name.replace("_", "-"), type=type(value), default=value)
    args = parser.parse_args()

    import torch.distributed as dist

    from modelanvil.runners.training.frontier.distributed import init_process_group, resolve_device
    from modelanvil.runners.training.frontier.post_training import run_post_training

    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    device = resolve_device(args.device, rank=rank)
    with tempfile.TemporaryDirectory() as work:
        init_process_group(backend="nccl" if device.type == "cuda" else "gloo", rank=rank, world=world,
                           init_method=None if "RANK" in os.environ else (Path(work) / "store").as_uri())
        try:
            report = run_post_training(
                args.checkpoint, args.data, args.output_dir, {k: getattr(args, k) for k in POST_DEFAULTS}, device,
                resume=args.resume, until=args.until, max_length=args.max_length, stop_after=args.stop_after,
                activation_checkpointing=args.activation_checkpointing, checkpoint_every=args.checkpoint_every,
                retention=args.checkpoint_retention, generate_tokens=args.eval_generate_tokens)
            if rank == 0:
                print(json.dumps(report, indent=2, allow_nan=False))
        finally:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
