"""The credentials ModelAnvil holds for remote MCP servers, home computers and its own keys, as sealed JSON objects.

The encryption itself, and which key is used, is in :mod:`modelanvil.core.sealing`.
"""
from __future__ import annotations

import json

from modelanvil.core import sealing


class SecretUnavailable(ValueError):
    pass


def seal(values: dict) -> str:
    """Return ciphertext for a JSON object of secrets (empty object gives an empty string)."""
    values = {k: v for k, v in values.items() if v}
    if not values:
        return ""
    return sealing.seal(sealing.TOOL_SERVER, json.dumps(values, separators=(",", ":")))


def unseal(token: str) -> dict:
    if not token:
        return {}
    text = sealing.unseal(sealing.TOOL_SERVER, token)
    try:
        return json.loads(text or "")
    except ValueError as exc:
        raise SecretUnavailable("Stored credentials can't be read with this installation's key. Sign in again.") from exc
