"""Head-to-head benchmark: a small trained specialist against a large prompted model.

Experimental and off by default. Set ``MODELANVIL_EXPERIMENTAL_HEAD_TO_HEAD=1`` to run it.
See docs/engineering/head-to-head-benchmark.md for the protocol and the latest results.

The harness is plain Python (no Django) so anyone can rerun it from a checkout:

    MODELANVIL_EXPERIMENTAL_HEAD_TO_HEAD=1 python -m modelanvil.head_to_head --help
"""
import os

FLAG = 'MODELANVIL_EXPERIMENTAL_HEAD_TO_HEAD'


def enabled():
    return os.environ.get(FLAG, '0') == '1'


def require_enabled():
    if not enabled():
        raise SystemExit(f'The head-to-head benchmark is experimental. Set {FLAG}=1 to run it.')
