#!/usr/bin/env python3
"""Generate the fixed labeling benchmark dataset or analyze recorded sessions (#291)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modelanvil import labeling_benchmark as benchmark  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fixtures = commands.add_parser("fixtures", help="Write the fixed 500+200 sample dataset.")
    fixtures.add_argument("directory")
    analyze = commands.add_parser("report", help="Summarize recorded tool sessions into a JSON report.")
    analyze.add_argument("runs", nargs="+", help="JSON session files recorded with the protocol.")
    analyze.add_argument("--output")
    args = parser.parse_args(argv)

    if args.command == "fixtures":
        paths = benchmark.write_dataset(args.directory)
        print(json.dumps({name: str(path) for name, path in paths.items()}, indent=2))
        return 0
    runs = [json.loads(Path(name).read_text()) for name in args.runs]
    result = benchmark.report(runs)
    text = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        Path(args.output).write_text(text)
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
