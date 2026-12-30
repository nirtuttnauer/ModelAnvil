#!/usr/bin/env python3
"""Run the bounded from-scratch CPU pretraining pilot and write its artifacts.

Usage:
    python scripts/run_frontier_pilot.py --text-file corpus.txt --steps 40 \
        --layers 2 --heads 2 --hidden 16 --context 16 --output-dir /tmp/pilot

Writes metrics.json, checkpoint.json (resumable), model-bundle.json (a Safetensors
bundle that the general transformer runtime verifies and can generate from) and
optional checkpoint-step-<n>.json files. Prints a JSON summary without the weights.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "modelanvil.settings")


def main(argv: list[str] | None = None) -> int:
    import django
    django.setup()
    from modelanvil.runners.training.frontier.pretrain_pilot import LIMITS, train_pilot

    parser = argparse.ArgumentParser(description="Bounded from-scratch CPU pretraining pilot.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text-file", type=Path, help="UTF-8 plain text corpus (at most 2 MiB).")
    source.add_argument("--text", type=str, help="Plain text corpus given inline.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", type=Path, help="Checkpoint JSON to resume from.")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--heads", type=int, default=2)
    parser.add_argument("--hidden", type=int, default=16)
    parser.add_argument("--context", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=0.02)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--checkpoint-every", type=int, default=0)
    args = parser.parse_args(argv)

    if args.text_file is not None:
        if not args.text_file.is_file():
            parser.error(f"Text file not found: {args.text_file}")
        if args.text_file.stat().st_size > LIMITS["corpus_bytes"]:
            parser.error(f"Corpus exceeds the {LIMITS['corpus_bytes']} byte pilot limit.")
        text = args.text_file.read_text(encoding="utf-8")
    else:
        text = args.text
    resume = None
    if args.resume is not None:
        resume = json.loads(args.resume.read_text(encoding="utf-8"))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    def checkpoint_callback(step: int, state: dict) -> None:
        (args.output_dir / f"checkpoint-step-{step}.json").write_text(json.dumps(state, allow_nan=False))

    result = train_pilot(
        text, arch={"n_layer": args.layers, "n_head": args.heads, "n_embd": args.hidden, "context_window": args.context},
        steps=args.steps, learning_rate=args.learning_rate, weight_decay=args.weight_decay,
        max_grad_norm=args.max_grad_norm, seed=args.seed, validation_fraction=args.validation_fraction,
        eval_every=args.eval_every, checkpoint_every=args.checkpoint_every, resume=resume,
        checkpoint_path=args.output_dir / "checkpoint.json", checkpoint_callback=checkpoint_callback)
    (args.output_dir / "checkpoint.json").write_text(json.dumps(result["checkpoint"], allow_nan=False))
    (args.output_dir / "model-bundle.json").write_text(json.dumps(result["bundle"], allow_nan=False))
    summary = {key: value for key, value in result.items() if key not in ("model", "optimizer", "bundle", "checkpoint")}
    summary["artifacts"] = {
        "metrics": str(args.output_dir / "metrics.json"), "checkpoint": str(args.output_dir / "checkpoint.json"),
        "bundle": str(args.output_dir / "model-bundle.json"),
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(summary, allow_nan=False, indent=2))
    print(json.dumps(summary, allow_nan=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
