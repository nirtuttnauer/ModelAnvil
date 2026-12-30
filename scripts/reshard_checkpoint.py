#!/usr/bin/env python3
"""Reshard a DDP, FSDP, tensor-parallel or pipeline checkpoint to a new world/layout size.

    python scripts/reshard_checkpoint.py --checkpoint /runs/ckpt --output /runs/ckpt-w4 --world-size 4
    python scripts/reshard_checkpoint.py --checkpoint /runs/tp2 --output /runs/tp4 --world-size 4 --tp-size 4
    python scripts/reshard_checkpoint.py --checkpoint /runs/pp2 --output /runs/pp3 --world-size 3 --pp-size 3

Writes a new checkpoint directory with rewritten per-rank shards, metadata and checksums.
This is an offline operation for ddp/fsdp/tensor/pipeline checkpoints; context/expert
resharding, combined TP+pipeline layouts and online elastic node-failure recovery are
not implemented yet.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main(argv: list[str] | None = None) -> int:
    from modelanvil.runners.training.frontier.checkpoint_reshard import reshard_checkpoint

    parser = argparse.ArgumentParser(description="Reshard a DDP/FSDP/tensor distributed checkpoint.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Source checkpoint directory.")
    parser.add_argument("--output", type=Path, required=True, help="Destination checkpoint directory.")
    parser.add_argument("--world-size", type=int, required=True, help="Target world size.")
    parser.add_argument("--tp-size", type=int, default=None,
                        help="Target tensor-parallel size for tensor checkpoints (defaults to source tp_size).")
    parser.add_argument("--pp-size", type=int, default=None,
                        help="Target pipeline-parallel size for pipeline checkpoints (defaults to source pp_size).")
    args = parser.parse_args(argv)
    try:
        summary = reshard_checkpoint(args.checkpoint, args.output, world_size=args.world_size,
                                     tp_size=args.tp_size, pp_size=args.pp_size)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
