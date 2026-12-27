"""Developer benchmark: a small trained specialist against a large prompted model.

This is a tool for people working on ModelAnvil. It is not part of the app: no screen, API route or agent
tool uses it. See docs/engineering/head-to-head-benchmark.md for the protocol and the latest results.

The harness is plain Python (no Django) so anyone can rerun it from a checkout:

    python -m modelanvil.head_to_head --help
"""
