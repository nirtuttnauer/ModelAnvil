#!/usr/bin/env python3
"""Run the bounded from-scratch CPU rectified-flow video pilot and write its artifacts.

Usage:
    python scripts/run_frontier_video_pilot.py --clips-dir tiny-video-clips \
        --steps 40 --hidden 16 --depth 2 --output-dir /tmp/video-pilot

Each direct subdirectory of ``--clips-dir`` is one clip containing sorted ``*.ppm``
(binary P6) frame files of the same 4-8 px square size. Trains a small flow-matching
MLP velocity field from random initialization, writes ``metrics.json``, a resumable
``checkpoint.json`` and Euler-sampled ``sample-<i>-frame-<j>.ppm`` files, and prints a
JSON summary.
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
    from modelanvil.runners.training.frontier import video_pilot
    from modelanvil.runners.training.frontier.media_pilot import parse_ppm

    parser = argparse.ArgumentParser(description="Bounded from-scratch CPU rectified-flow video pilot.")
    parser.add_argument("--clips-dir", type=Path, required=True,
                        help="Directory whose subdirectories each contain ordered *.ppm frames.")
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
    clip_dirs = sorted(path for path in args.clips_dir.iterdir() if path.is_dir())
    if not clip_dirs:
        parser.error(f"No clip subdirectories in {args.clips_dir}")
    if len(clip_dirs) > video_pilot.LIMITS["max_clips"]:
        parser.error(f"At most {video_pilot.LIMITS['max_clips']} clips are supported by the pilot.")
    clips = []
    frame_count = image_size = None
    for clip_dir in clip_dirs:
        paths = sorted(clip_dir.glob("*.ppm"))
        if not paths:
            parser.error(f"Clip {clip_dir.name} has no .ppm frames")
        frames = []
        for path in paths:
            try:
                frame = parse_ppm(path.read_bytes())
            except ValueError as exc:
                parser.error(f"{clip_dir.name}/{path.name}: {exc}")
            if frame_count is None:
                frame_count, image_size = len(paths), frame.shape[1]
            frames.append(frame)
        if len(frames) != frame_count or frames[0].shape[1] != image_size:
            parser.error("All clips must have the same frame count and frame size.")
        clips.append(frames)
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
        result = video_pilot.train_video_pilot(
            clips, arch={"frames": frame_count, "image_size": image_size, "hidden": args.hidden, "depth": args.depth},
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
    frame_files = []
    for sample in result["samples"]:
        frames = []
        for frame in sample["frames"]:
            target = args.output_dir / f"sample-{sample['index']}-frame-{frame['index']}.ppm"
            target.write_bytes(base64.b64decode(frame["ppm_base64"]))
            frame_files.append(str(target))
            frames.append({key: value for key, value in frame.items() if key != "ppm_base64"} | {"file": str(target)})
        samples.append({"index": sample["index"], "sha256": sample["sha256"], "frame_count": sample["frame_count"],
                        "frames": frames})
    summary["samples"] = samples
    summary["artifacts"] = {
        "metrics": str(args.output_dir / "metrics.json"), "checkpoint": str(args.output_dir / "checkpoint.json"),
        "frame_files": frame_files,
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(summary, allow_nan=False, indent=2))
    print(json.dumps(summary, allow_nan=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
