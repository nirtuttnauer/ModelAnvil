"""Load KEY=VALUE pairs from a gitignored ``.env`` file into the process environment.

The file holds deployment secrets (control-plane keys and GPU-runtime credentials) and
never enters the database, API responses, plans or bundles. Real environment variables
win: a key already set is never overwritten. Parsing is deliberately small and inert:
no shell expansion, no command substitution, no interpolation. Missing or unreadable
files are ignored; only valid names and bounded sizes are accepted.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

KEY = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,127}$")
MAX_BYTES = 256 * 1024
MAX_KEYS = 500


def parse_env_text(text: str) -> dict[str, str]:
    """Parse simple .env lines. Invalid lines and oversized input are ignored."""
    if not isinstance(text, str) or len(text.encode("utf-8", errors="ignore")) > MAX_BYTES:
        return {}
    values: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        name, _, value = line.partition("=")
        name = name.strip()
        if not KEY.match(name):
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if "\x00" in value:
            continue
        values[name] = value
        if len(values) >= MAX_KEYS:
            break
    return values


def load_env_file(path: str | os.PathLike | None = None, environ: dict[str, str] | None = None) -> list[str]:
    """Read ``.env`` (or ``MODELANVIL_ENV_FILE``) and fill unset variables. Returns names loaded, never values."""
    env = os.environ if environ is None else environ
    if path is None:
        override = env.get("MODELANVIL_ENV_FILE") or os.environ.get("MODELANVIL_ENV_FILE")
        path = Path(override) if override else Path(__file__).resolve().parents[2] / ".env"
    target = Path(path)
    try:
        if not target.is_file() or target.stat().st_size > MAX_BYTES:
            return []
        text = target.read_text(encoding="utf-8")
    except OSError:
        return []
    loaded: list[str] = []
    for name, value in parse_env_text(text).items():
        if name not in env:
            env[name] = value
            loaded.append(name)
    return loaded


__all__ = ["KEY", "load_env_file", "parse_env_text"]
