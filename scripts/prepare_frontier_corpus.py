#!/usr/bin/env python3
"""Prepare a streamed, deduplicated, quality-filtered, weighted corpus mixture.

Each source is a JSONL file whose lines are objects with a string ``text`` field.
Sources are given as ``--source NAME=WEIGHT=PATH`` (repeatable); weights schedule kept
documents deterministically in proportion to weight. Documents are normalized
(whitespace collapsed), quality-filtered, deduplicated exactly and (unless disabled)
by MinHash-LSH near-duplicate detection, tokenized (byte-v1 by default or a saved BPE
tokenizer via ``--tokenizer-file``), and streamed into checksummed train/validation
shards with a digest-protected manifest.

    python scripts/prepare_frontier_corpus.py \
        --source web=2=web.jsonl --source books=1=books.jsonl \
        --output-dir /tmp/corpus --shard-tokens 4096 --validation-fraction 0.05
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _parse_source(value: str) -> dict:
    parts = value.split("=", 2)
    if len(parts) != 3 or not parts[0] or not parts[2]:
        raise argparse.ArgumentTypeError("--source must be NAME=WEIGHT=PATH")
    try:
        weight = float(parts[1])
    except ValueError:
        raise argparse.ArgumentTypeError("--source weight must be a number") from None
    return {"name": parts[0], "weight": weight, "path": parts[2]}


def main(argv: list[str] | None = None) -> int:
    from modelanvil.runners.training.frontier.corpus_pipeline import DEFAULT_QUALITY, prepare_corpus_mixture
    from modelanvil.runners.training.frontier.tokenizer_bpe import load_tokenizer

    parser = argparse.ArgumentParser(description="Prepare a streamed weighted corpus mixture.")
    parser.add_argument("--source", action="append", type=_parse_source, required=True,
                        help="JSONL source as NAME=WEIGHT=PATH (repeatable).")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--name", default="corpus")
    parser.add_argument("--shard-tokens", type=int, default=65_536)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tokenizer-file", type=Path, default=None,
                        help="Optional saved BPE tokenizer.json (default byte-v1).")
    parser.add_argument("--near-dup-threshold", type=float, default=0.8,
                        help="Jaccard near-duplicate threshold (0 disables near-dup detection).")
    for key in DEFAULT_QUALITY:
        parser.add_argument(f"--{key.replace('_', '-')}", type=float if "ratio" in key else int, default=None)
    args = parser.parse_args(argv)
    quality = {key: getattr(args, key) for key in DEFAULT_QUALITY if getattr(args, key) is not None}
    tokenizer = None
    tokenizer_file = None
    if args.tokenizer_file is not None:
        if not args.tokenizer_file.is_file():
            parser.error(f"Tokenizer file not found: {args.tokenizer_file}")
        try:
            tokenizer = load_tokenizer(args.tokenizer_file)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        tokenizer_file = "tokenizer.json"
    try:
        manifest = prepare_corpus_mixture(
            args.source, args.output_dir, name=args.name, shard_tokens=args.shard_tokens,
            validation_fraction=args.validation_fraction, seed=args.seed, quality=quality or None,
            near_dup_threshold=args.near_dup_threshold, tokenizer=tokenizer,
            tokenizer_file=tokenizer_file)
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if tokenizer is not None:
        tokenizer.save(args.output_dir / "tokenizer.json")
    summary = {key: manifest[key] for key in (
        "name", "vocab_size", "dtype", "total_tokens", "train_tokens", "validation_tokens",
        "train_shards", "validation_shards", "manifest_digest")}
    summary["tokenizer"] = manifest["tokenizer"]
    summary["pipeline"] = manifest["pipeline"]
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
