#!/usr/bin/env python3
"""Build tokenized, checksummed corpus shards for from-scratch pretraining.

    python scripts/build_frontier_corpus.py --text-file corpus.txt --output-dir /tmp/corpus
    python scripts/build_frontier_corpus.py --text-file corpus.txt --output-dir /tmp/corpus \
        --tokenizer bpe --vocab-size 512

``--tokenizer byte`` uses byte-v1 (260 tokens). ``--tokenizer bpe`` trains a bounded
byte-level BPE tokenizer on the same text, saves ``tokenizer.json`` beside the shards
and records its digest in the manifest. For another tokenizer, call
``write_corpus_shards(token_ids, ...)`` directly with its token ids and vocabulary size.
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
    from modelanvil.runners.training.frontier.corpus_shards import BYTE_TOKENIZER, byte_token_ids, write_corpus_shards
    from modelanvil.runners.training.frontier.tokenizer_bpe import tokenizer_summary, train_bpe

    parser = argparse.ArgumentParser(description="Build tokenized corpus shards and a manifest.")
    parser.add_argument("--text-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--name", default="corpus")
    parser.add_argument("--tokenizer", choices=["byte", "bpe"], default="byte")
    parser.add_argument("--vocab-size", type=int, default=None, help="BPE vocabulary size (default 512).")
    parser.add_argument("--min-frequency", type=int, default=2)
    parser.add_argument("--shard-tokens", type=int, default=65_536)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    args = parser.parse_args(argv)
    if not args.text_file.is_file():
        parser.error(f"Text file not found: {args.text_file}")
    text = args.text_file.read_text(encoding="utf-8")
    if args.tokenizer == "byte":
        if args.vocab_size not in (None, BYTE_TOKENIZER["vocab_size"]):
            parser.error("byte tokenization uses a fixed vocabulary of 260 tokens.")
        token_ids = byte_token_ids(text)
        vocab_size, tokenizer = 260, BYTE_TOKENIZER
    else:
        tokenizer_bpe = train_bpe(text, vocab_size=args.vocab_size or 512, min_frequency=args.min_frequency)
        token_ids = tokenizer_bpe.encode(text)
        vocab_size = tokenizer_bpe.vocab_size
        tokenizer = tokenizer_summary(tokenizer_bpe)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        tokenizer_bpe.save(args.output_dir / "tokenizer.json")
        tokenizer["file"] = "tokenizer.json"
    manifest = write_corpus_shards(token_ids, args.output_dir, name=args.name, vocab_size=vocab_size,
                                   shard_tokens=args.shard_tokens, validation_fraction=args.validation_fraction,
                                   tokenizer=tokenizer)
    print(json.dumps({key: manifest[key] for key in ("name", "vocab_size", "dtype", "total_tokens", "train_tokens",
                                                     "validation_tokens", "train_shards", "validation_shards", "manifest_digest")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
