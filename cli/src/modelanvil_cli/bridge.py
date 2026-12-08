"""`anvil mcp`: a local stdio MCP server that forwards to ModelAnvil's HTTP /mcp endpoint.

Use it where an app can only start local MCP servers (for example Claude
desktop's config file), or to reach a ModelAnvil that is only on localhost.
It adds your saved credentials to each request; messages pass through as is.
"""
from __future__ import annotations

import json
import sys
from typing import IO

from modelanvil_cli import catalog
from modelanvil_cli.client import AuthRequired, CliError, McpClient


def _error(message_id, code: int, message: str) -> dict:
    return {"jsonrpc": "2.0", "id": message_id, "error": {"code": code, "message": message}}


def forward(client: McpClient, message: dict):
    """Return the reply for one JSON-RPC message, or None for notifications."""
    message_id = message.get("id")
    try:
        status, _, data = client.post(message)
        if status == 401 and client.credentials.refresh():
            status, _, data = client.post(message)
    except AuthRequired as exc:
        return None if "id" not in message else _error(message_id, -32001, exc.message)
    except CliError as exc:
        return None if "id" not in message else _error(message_id, -32603, exc.message)
    if "id" not in message:
        return None
    if status == 401:
        return _error(message_id, -32001, "ModelAnvil did not accept the saved sign-in. Run `anvil login` again.")
    if not isinstance(data, dict):
        return _error(message_id, -32603, f"Unexpected answer from ModelAnvil (HTTP {status}).")
    return data


def serve(client: McpClient, stdin: IO[str] = sys.stdin, stdout: IO[str] = sys.stdout) -> int:
    tools = catalog.by_name()
    for line in stdin:
        line = line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except ValueError:
            reply = _error(None, -32700, "Parse error.")
        else:
            if not isinstance(message, dict):
                reply = _error(None, -32600, "Batched requests are not supported.")
            elif client.project and message.get("method") == "tools/call":
                params = message.setdefault("params", {})
                arguments = params.setdefault("arguments", {})
                if isinstance(arguments, dict) and catalog.takes_project(tools.get(params.get("name"))):
                    arguments.setdefault("project_id", client.project)
                reply = forward(client, message)
            else:
                reply = forward(client, message)
        if reply is not None:
            stdout.write(json.dumps(reply) + "\n")
            stdout.flush()
    return 0
