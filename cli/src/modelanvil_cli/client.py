"""Talk to a ModelAnvil server's MCP endpoint (/mcp) over HTTP.

The CLI runs the same tools an agent gets over MCP, so both stay in step: each
command is one ``tools/call``. Requests are stateless JSON-RPC posts.
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional

from modelanvil_cli import __version__, config

PROTOCOL = "2025-11-25"
USER_AGENT = f"modelanvil-cli/{__version__}"


class CliError(Exception):
    """A failure to show the person; ``code`` becomes the exit status."""

    def __init__(self, message: str, code: int = 1, data: Any = None):
        super().__init__(message)
        self.message, self.code, self.data = message, code, data


class AuthRequired(CliError):
    def __init__(self, message: str = "Not signed in. Run `anvil login` (or set MODELANVIL_API_KEY)."):
        super().__init__(message, code=3)


class ToolFailed(CliError):
    pass


def http(method: str, url: str, *, body: Any = None, form: Optional[Dict[str, str]] = None,
         headers: Optional[Dict[str, str]] = None, timeout: float = 120.0):
    """Return (status, headers, parsed body). Network failures raise CliError with exit code 4."""
    data = None
    sent = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    if form is not None:
        data = urllib.parse.urlencode(form).encode()
        sent["Content-Type"] = "application/x-www-form-urlencoded"
    elif body is not None:
        data = json.dumps(body).encode()
        sent["Content-Type"] = "application/json"
    sent.update(headers or {})
    request = urllib.request.Request(url, data=data, method=method, headers=sent)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 - user-chosen server
            status, raw, response_headers = response.status, response.read(), dict(response.headers)
    except urllib.error.HTTPError as exc:
        status, raw, response_headers = exc.code, exc.read(), dict(exc.headers or {})
    except (urllib.error.URLError, OSError) as exc:
        reason = getattr(exc, "reason", exc)
        raise CliError(f"Cannot reach ModelAnvil at {url.split('/mcp')[0]}: {reason}. Is the server running?", code=4) from None
    try:
        parsed = json.loads(raw) if raw else None
    except ValueError:
        parsed = {"text": raw.decode("utf-8", "replace")[:2000]}
    return status, response_headers, parsed


class Credentials:
    """An API key, or an OAuth access token that refreshes itself."""

    def __init__(self, base_url: str, api_key: Optional[str] = None):
        self.base_url = base_url
        self.api_key = api_key or config.env_api_key()
        stored = config.load()
        same_server = (stored.get("url") or config.DEFAULT_URL).rstrip("/") == base_url
        self.stored = (stored.get("auth") or {}) if same_server and not self.api_key else {}

    @property
    def kind(self) -> Optional[str]:
        return "api_key" if self.api_key else self.stored.get("type")

    def bearer(self) -> str:
        if self.api_key:
            return self.api_key
        if self.stored.get("type") == "api_key" and self.stored.get("key"):
            return self.stored["key"]
        if self.stored.get("type") == "oauth":
            if self.stored.get("expires_at", 0) - 30 < time.time():
                self.refresh()
            return self.stored["access_token"]
        raise AuthRequired()

    def refresh(self) -> bool:
        if self.stored.get("type") != "oauth" or not self.stored.get("refresh_token"):
            return False
        status, _, data = http("POST", self.stored.get("token_endpoint") or self.base_url + "/oauth/token", form={
            "grant_type": "refresh_token", "refresh_token": self.stored["refresh_token"],
            "client_id": self.stored["client_id"], "resource": self.base_url + "/mcp"})
        if status != 200 or not isinstance(data, dict) or "access_token" not in data:
            raise AuthRequired("Your sign-in has ended. Run `anvil login` again.")
        self.stored.update(access_token=data["access_token"], refresh_token=data.get("refresh_token", self.stored["refresh_token"]),
                           expires_at=int(time.time()) + int(data.get("expires_in") or 3600))
        config.update(auth=self.stored)
        return True


class McpClient:
    def __init__(self, base_url: str, credentials: Credentials, project: Optional[str] = None, timeout: float = 120.0):
        self.base_url, self.credentials, self.project, self.timeout = base_url, credentials, project, timeout
        self._ids = 0

    def rpc(self, method: str, params: Optional[dict] = None, *, retry_auth: bool = True) -> Any:
        self._ids += 1
        message = {"jsonrpc": "2.0", "id": self._ids, "method": method, "params": params or {}}
        status, _, data = self.post(message)
        if status == 401:
            if retry_auth and self.credentials.refresh():
                return self.rpc(method, params, retry_auth=False)
            raise AuthRequired("ModelAnvil did not accept these credentials. Run `anvil login` again.")
        if not isinstance(data, dict):
            raise CliError(f"Unexpected answer from {self.base_url}/mcp (HTTP {status}).")
        if "error" in data:
            error = data["error"] or {}
            code = 3 if status == 403 else 2 if error.get("code") == -32602 else 1
            raise CliError(error.get("message") or "Request refused.", code=code, data=error.get("data"))
        return data.get("result")

    def post(self, message: dict):
        headers = {"Authorization": "Bearer " + self.credentials.bearer(), "MCP-Protocol-Version": PROTOCOL,
                   "Accept": "application/json, text/event-stream"}
        return http("POST", self.base_url + "/mcp", body=message, headers=headers, timeout=self.timeout)

    def list_tools(self) -> List[dict]:
        return (self.rpc("tools/list") or {}).get("tools", [])

    def call(self, name: str, arguments: Optional[dict] = None, *, takes_project: bool = True) -> Any:
        arguments = dict(arguments or {})
        if self.project and takes_project and "project_id" not in arguments:
            arguments["project_id"] = self.project
        result = self.rpc("tools/call", {"name": name, "arguments": arguments}) or {}
        if result.get("isError"):
            text = "".join(part.get("text", "") for part in result.get("content") or [] if isinstance(part, dict))
            first, _, rest = text.partition("\n")
            try:
                details = json.loads(rest) if rest else None
            except ValueError:
                details = rest
            raise ToolFailed(first or f"{name} failed.", data=details)
        if "structuredContent" in result:
            return result["structuredContent"]
        text = "".join(part.get("text", "") for part in result.get("content") or [] if isinstance(part, dict))
        try:
            return json.loads(text)
        except ValueError:
            return {"text": text}
