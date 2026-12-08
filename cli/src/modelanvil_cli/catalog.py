"""The tool catalog the CLI builds its commands from.

A snapshot of the server's MCP tools ships in tools.json, so `--help` works
offline. `anvil tools --refresh` caches the connected server's own list, which
wins when present (newer servers can add tools without a CLI release).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

from modelanvil_cli import config

BUNDLED = Path(__file__).with_name("tools.json")


def cache_path() -> Path:
    return config.config_path().with_name("tools-cache.json")


def load() -> List[dict]:
    for path in (cache_path(), BUNDLED):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        tools = data.get("tools") if isinstance(data, dict) else None
        if isinstance(tools, list) and tools:
            return tools
    return []


def save_cache(tools: List[dict], server: str) -> None:
    path = cache_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"server": server, "tools": tools}, indent=1), encoding="utf-8")


def by_name(tools: Optional[List[dict]] = None) -> Dict[str, dict]:
    return {tool["name"]: tool for tool in (load() if tools is None else tools)}


def takes_project(tool: Optional[dict]) -> bool:
    if tool is None:
        return True
    return "project_id" in ((tool.get("inputSchema") or {}).get("properties") or {})
