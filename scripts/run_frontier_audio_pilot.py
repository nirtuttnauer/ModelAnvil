#!/usr/bin/env python3
"""Run the bounded from-scratch CPU rectified-flow audio/music pilot and write its artifacts.

Usage:
    python scripts/run_frontier_audio_pilot.py --clips-dir tiny-wav-clips \
        --steps 40 --hidden 16 --depth 2 --output-dir /tmp/audio-pilot

Reads sorted ``*.wav`` (mono 16-bit PCM, 64-512 samples, 4-48 kHz), trains a small
flow-matching MLP velocity field from random initialization, writes ``metrics.json``,
a resumable ``checkpoint.json`` and Euler-sampled ``sample-<n>.wav`` clips, and prints
a JSON summary.
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main(argv: list[str] | None = None) -> int:
    from modelanvil.runners.training.frontier import audio_pilot

    parser = argparse.ArgumentParser(description="Bounded from-scratch CPU rectified-flow audio pilot.")
    parser.add_argument("--clips-dir", type=Path, required=True, help="Directory of mono 16-bit PCM .wav clips.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", type=Path, help="Checkpoint JSON to resume from.")
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--hidden", type=int, default=16)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--checkpoint-every", type=int, default=0)
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument("--sample-steps", type=int, default=8)
    args = parser.parse_args(argv)
    if not args.clips_dir.is_dir():
        parser.error(f"Clips directory not found: {args.clips_dir}")
    paths = sorted(args.clips_dir.glob("*.wav"))
    if not paths:
        parser.error(f"No .wav files in {args.clips_dir}")
    if len(paths) > audio_pilot.LIMITS["max_clips"]:
        parser.error(f"At most {audio_pilot.LIMITS['max_clips']} clips are supported by the pilot.")
    clips = []
    sample_rate = length = None
    for path in paths:
        try:
            pcm, rate = audio_pilot.parse_wav(path.read_bytes())
        except ValueError as exc:
            parser.error(f"{path.name}: {exc}")
        if sample_rate is None:
            sample_rate, length = rate, int(pcm.size)
        elif rate != sample_rate or int(pcm.size) != length:
            parser.error("All clips must have the same sample rate and sample count.")
        clips.append(pcm)
    resume = None
    if args.resume is not None:
        if not args.resume.is_file():
            parser.error(f"Checkpoint file not found: {args.resume}")
        try:
            resume = json.loads(args.resume.read_text(encoding="utf-8"))
        except ValueError:
            parser.error("Checkpoint is not valid JSON.")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    def checkpoint_callback(step: int, state: dict) -> None:
        (args.output_dir / f"checkpoint-step-{step}.json").write_text(json.dumps(state, allow_nan=False))

    try:
        result = audio_pilot.train_audio_pilot(
            clips, sample_rate, arch={"samples": length, "hidden": args.hidden, "depth": args.depth},
            steps=args.steps, learning_rate=args.learning_rate, weight_decay=args.weight_decay,
            max_grad_norm=args.max_grad_norm, seed=args.seed, batch_size=args.batch_size,
            validation_fraction=args.validation_fraction, eval_every=args.eval_every,
            checkpoint_every=args.checkpoint_every, resume=resume,
            checkpoint_path=args.output_dir / "checkpoint.json", checkpoint_callback=checkpoint_callback,
            sample_count=args.samples, sample_steps=args.sample_steps)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    (args.output_dir / "checkpoint.json").write_text(json.dumps(result["checkpoint"], allow_nan=False))
    summary = {key: value for key, value in result.items() if key not in ("model", "optimizer", "checkpoint")}
    summary["checkpoint"] = {"step": result["checkpoint"]["step"], "digest": result["checkpoint"]["digest"],
                             "samples_seen": result["checkpoint"]["samples_seen"]}
    samples = []
    for sample in result["samples"]:
        target = args.output_dir / f"sample-{sample['index']}.wav"
        target.write_bytes(base64.b64decode(sample["wav_base64"]))
        samples.append({key: value for key, value in sample.items() if key != "wav_base64"} | {"file": str(target)})
    summary["samples"] = samples
    summary["artifacts"] = {
        "metrics": str(args.output_dir / "metrics.json"), "checkpoint": str(args.output_dir / "checkpoint.json"),
        "samples": [sample["file"] for sample in samples],
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(summary, allow_nan=False, indent=2))
    print(json.dumps(summary, allow_nan=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
