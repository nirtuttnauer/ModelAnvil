#!/usr/bin/env python3
"""Train a byte-level BPE tokenizer and optionally write tokenized corpus shards.

    python scripts/train_frontier_tokenizer.py --text-file corpus.txt \
        --output /tmp/tokenizer.json --vocab-size 512 --corpus-output /tmp/corpus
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
    from modelanvil.runners.training.frontier.corpus_shards import write_corpus_shards
    from modelanvil.runners.training.frontier.tokenizer_bpe import load_tokenizer, tokenizer_summary, train_bpe

    parser = argparse.ArgumentParser(description="Train a byte-level BPE tokenizer.")
    parser.add_argument("--backend", choices=("reference", "fast"), default="reference",
                        help="Use fast for native tokenizer.json and large exact vocabularies.")
    parser.add_argument("--text-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--vocab-size", type=int, default=512)
    parser.add_argument("--min-frequency", type=int, default=2)
    parser.add_argument("--corpus-output", type=Path, default=None, help="Also write tokenized shards for this text.")
    parser.add_argument("--shard-tokens", type=int, default=65_536)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    args = parser.parse_args(argv)
    if not args.text_file.is_file():
        parser.error(f"Text file not found: {args.text_file}")
    if args.backend == "fast":
        from modelanvil.runners.training.frontier.tokenizer_fast import train_fast_bpe
        try:
            tokenizer = train_fast_bpe(args.text_file, vocab_size=args.vocab_size, min_frequency=args.min_frequency)
        except ValueError as exc:
            parser.error(str(exc))
        saved = tokenizer.save(args.output)
        info = tokenizer.summary()
        if not args.corpus_output:
            print(json.dumps({"tokenizer": info, "output": str(saved)}, indent=2))
            return 0
        # The optional single-file corpus shortcut is in-memory. For larger
        # training sets use prepare_frontier_corpus.py with --tokenizer-file.
        text = args.text_file.read_text(encoding="utf-8")
    else:
        text = args.text_file.read_text(encoding="utf-8")
        tokenizer = train_bpe(text, vocab_size=args.vocab_size, min_frequency=args.min_frequency)
        saved = tokenizer.save(args.output)
        tokenizer = load_tokenizer(saved)
        info = tokenizer_summary(tokenizer)
    token_ids = tokenizer.encode(text)
    summary = {"tokenizer": info, "output": str(saved), "encoded_tokens": len(token_ids),
               "bytes_per_token": round(len(text.encode("utf-8")) / max(1, len(token_ids)), 4)}
    if args.corpus_output is not None:
        manifest = write_corpus_shards(
            token_ids, args.corpus_output, name="corpus", vocab_size=tokenizer.vocab_size,
            shard_tokens=args.shard_tokens, validation_fraction=args.validation_fraction,
            tokenizer={**info, "file": "tokenizer.json"})
        tokenizer.save(args.corpus_output / "tokenizer.json")
        summary["corpus"] = {key: manifest[key] for key in ("vocab_size", "dtype", "total_tokens", "train_tokens",
                                                            "validation_tokens", "manifest_digest")}
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
