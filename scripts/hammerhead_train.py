#!/usr/bin/env python3
"""Pretrain a Hammerhead model from scratch on this machine, then sample it.

The model is the one in :mod:`modelanvil.hammerhead`: random initialization, a
byte-level corpus of this repository, next-token cross entropy and AdamW. Nothing
is downloaded. ``--size 1b`` or ``5b`` is refused here with the hardware estimate
from the planner; that plan is what a bigger machine would run.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modelanvil import hammerhead  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--size', default='nano', choices=sorted(hammerhead.FAMILIES))
    parser.add_argument('--steps', type=int, default=600)
    parser.add_argument('--context', type=int, default=0, help='Sequence length (0: the family default)')
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--device', default=None, help='cpu, mps or cuda (default: the best local one)')
    parser.add_argument('--out', default=None, help='Checkpoint directory')
    parser.add_argument('--corpus', default=None, help='Corpus root (default: this repository)')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--tokenizer', default='byte', choices=['byte', 'bpe'])
    parser.add_argument('--vocab-size', type=int, default=8192)
    parser.add_argument('--focus', default='general', choices=['general', 'ui'])
    parser.add_argument('--uibank', action='store_true', help="Add UIBank's exported UI references to a ui run")
    parser.add_argument('--resume', default=None, help='Checkpoint to continue from')
    parser.add_argument('--checkpoint-every', type=int, default=0, help='Save a resumable checkpoint every N steps')
    parser.add_argument('--no-sample', action='store_true')
    args = parser.parse_args(argv)
    result = hammerhead.train(args.size, steps=args.steps, context=args.context or None, batch=args.batch,
                              device=args.device, out=args.out, seed=args.seed, corpus_root=args.corpus,
                              tokenizer=args.tokenizer, vocab_size=args.vocab_size, focus=args.focus,
                              use_uibank=args.uibank, resume=args.resume,
                              checkpoint_every=args.checkpoint_every, sample_after=not args.no_sample)
    print(json.dumps({key: value for key, value in result.items() if key != 'history'}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
