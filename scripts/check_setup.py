#!/usr/bin/env python3
"""Fail fast when a fresh checkout is using an unsupported local runtime."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def python_problem(version: str) -> str | None:
    text = version.strip()
    parts = text.removeprefix("Python ").split(".")
    try:
        major, minor = int(parts[0]), int(parts[1])
    except (IndexError, ValueError):
        return f"Could not determine the Python version from {text!r}."
    if (major, minor) != (3, 12):
        return (
            f"ModelAnvil local development requires Python 3.12; found {text}. "
            "Install Python 3.12, or run `uv python install 3.12` when uv is available, "
            "then run `make setup` again."
        )
    return None


def node_problem(version: str) -> str | None:
    text = version.strip()
    number = text.removeprefix("v")
    major = number.split(".", 1)[0]
    if not major.isdigit() or int(major) != 24:
        return (
            f"ModelAnvil local development requires Node.js 24; found {text or 'no version'}. "
            "Run `nvm use` from the repository root (it reads .nvmrc), or install Node.js 24, "
            "then run `make setup` again."
        )
    return None


def _version(command: list[str]) -> str:
    completed = subprocess.run(command, cwd=ROOT, check=False, capture_output=True, text=True)
    if completed.returncode:
        raise RuntimeError(f"Could not run {' '.join(command)}: {completed.stderr.strip()}")
    return completed.stdout.strip()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", default="python3.12", help="Python 3.12 interpreter used for setup.")
    parser.add_argument("--node", default="node", help="Node executable used for the web app.")
    args = parser.parse_args(argv)
    problems = []
    for command, problem in (
        ([args.python, "--version"], python_problem),
        ([args.node, "--version"], node_problem),
    ):
        try:
            message = problem(_version(command))
        except (OSError, RuntimeError) as error:
            message = f"{error} Install the required runtime and retry `make setup`."
        if message:
            problems.append(message)
    if problems:
        for message in problems:
            print(message, file=sys.stderr)
        return 1
    print("Local runtime check passed: Python 3.12 and Node.js 24.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
