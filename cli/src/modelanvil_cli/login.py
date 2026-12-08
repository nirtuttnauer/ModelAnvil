"""Sign in through the browser with OAuth 2.1 + PKCE and a loopback redirect (RFC 8252).

The CLI registers itself as a public client, opens ModelAnvil's consent screen,
and receives the code on http://127.0.0.1:<random port>/callback.
"""
from __future__ import annotations

import base64
import hashlib
import http.server as httpserver
import secrets
import threading
import time
import urllib.parse
import webbrowser
from typing import Callable, Optional

from modelanvil_cli.client import CliError, http

DONE_PAGE = (b"<!doctype html><meta charset=utf-8><title>ModelAnvil CLI</title>"
             b"<body style='font-family:system-ui;padding:3rem;max-width:32rem'>"
             b"<h1>You're signed in</h1><p>The ModelAnvil CLI is connected. You can close this tab.</p>")
FAIL_PAGE = (b"<!doctype html><meta charset=utf-8><title>ModelAnvil CLI</title>"
             b"<body style='font-family:system-ui;padding:3rem;max-width:32rem'>"
             b"<h1>Not connected</h1><p>The sign-in did not finish. Return to your terminal for details.</p>")


def pkce_pair():
    verifier = secrets.token_urlsafe(48)
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
    return verifier, challenge


def discover(base_url: str) -> dict:
    status, _, data = http("GET", base_url + "/.well-known/oauth-authorization-server")
    if status == 200 and isinstance(data, dict) and data.get("token_endpoint"):
        return data
    return {"authorization_endpoint": base_url + "/oauth/authorize", "token_endpoint": base_url + "/oauth/token",
            "registration_endpoint": base_url + "/oauth/register", "revocation_endpoint": base_url + "/oauth/revoke"}


class _Callback(httpserver.BaseHTTPRequestHandler):
    result: dict = {}

    def do_GET(self):  # noqa: N802 - http.server API
        parts = urllib.parse.urlsplit(self.path)
        if parts.path != "/callback":
            self.send_response(404)
            self.end_headers()
            return
        query = dict(urllib.parse.parse_qsl(parts.query))
        self.server.result = query  # type: ignore[attr-defined]
        ok = "code" in query
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(DONE_PAGE if ok else FAIL_PAGE)

    def log_message(self, *args):  # keep the terminal quiet
        pass


def browser_login(base_url: str, *, scope: str = "", open_browser: bool = True, timeout: float = 300.0,
                  announce: Callable[[str], None] = print, opener: Optional[Callable[[str], object]] = None) -> dict:
    """Run the whole sign-in and return the auth record to store."""
    meta = discover(base_url)
    server = httpserver.HTTPServer(("127.0.0.1", 0), _Callback)
    server.result = None  # type: ignore[attr-defined]
    redirect = f"http://127.0.0.1:{server.server_port}/callback"
    try:
        status, _, client = http("POST", meta["registration_endpoint"], body={
            "client_name": "ModelAnvil CLI", "redirect_uris": [redirect], "application_type": "native",
            "token_endpoint_auth_method": "none", "grant_types": ["authorization_code", "refresh_token"]})
        if status not in (200, 201) or not isinstance(client, dict) or "client_id" not in client:
            raise CliError(f"This server did not accept the CLI as a client (HTTP {status}): {client}")
        verifier, challenge = pkce_pair()
        state = secrets.token_urlsafe(16)
        params = {"response_type": "code", "client_id": client["client_id"], "redirect_uri": redirect, "state": state,
                  "code_challenge": challenge, "code_challenge_method": "S256", "resource": base_url + "/mcp"}
        if scope:
            params["scope"] = scope
        url = meta["authorization_endpoint"] + "?" + urllib.parse.urlencode(params)
        announce(f"Approve the CLI in your browser. If it does not open, visit:\n  {url}")
        if open_browser:
            (opener or webbrowser.open)(url)
        thread = threading.Thread(target=_serve_until_answer, args=(server, timeout), daemon=True)
        thread.start()
        thread.join(timeout + 1)
        result = server.result  # type: ignore[attr-defined]
    finally:
        server.server_close()
    if not result:
        raise CliError("Sign-in timed out. Run `anvil login` to try again, or use `anvil login --api-key`.", code=3)
    if result.get("state") != state:
        raise CliError("Sign-in answer did not match this request; nothing was saved.", code=3)
    if "code" not in result:
        raise CliError("Sign-in was declined: " + (result.get("error_description") or result.get("error") or "unknown reason"), code=3)
    status, _, tokens = http("POST", meta["token_endpoint"], form={
        "grant_type": "authorization_code", "code": result["code"], "client_id": client["client_id"],
        "redirect_uri": redirect, "code_verifier": verifier, "resource": base_url + "/mcp"})
    if status != 200 or not isinstance(tokens, dict) or "access_token" not in tokens:
        raise CliError(f"Could not finish sign-in (HTTP {status}): {tokens}", code=3)
    return {"type": "oauth", "client_id": client["client_id"], "access_token": tokens["access_token"],
            "refresh_token": tokens.get("refresh_token"), "expires_at": int(time.time()) + int(tokens.get("expires_in") or 3600),
            "scope": tokens.get("scope"), "token_endpoint": meta["token_endpoint"],
            "revocation_endpoint": meta.get("revocation_endpoint")}


def _serve_until_answer(server, timeout: float):
    deadline = time.monotonic() + timeout
    server.timeout = 0.5
    while server.result is None and time.monotonic() < deadline:
        server.handle_request()


def revoke(auth: dict) -> None:
    endpoint = auth.get("revocation_endpoint")
    if auth.get("type") != "oauth" or not endpoint:
        return
    for token in (auth.get("refresh_token"), auth.get("access_token")):
        if token:
            try:
                http("POST", endpoint, form={"token": token, "client_id": auth.get("client_id", "")}, timeout=10)
            except CliError:
                pass
