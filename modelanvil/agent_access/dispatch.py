"""Run an API request in-process on behalf of an agent.

Tools are thin plans over the public REST API: each step is dispatched to the
same view the web app calls, so authentication, tenancy, project restriction,
roles, validation and audit all apply unchanged.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlencode

from django.core.files.uploadedfile import SimpleUploadedFile
from django.test.client import RequestFactory
from django.urls import Resolver404, resolve

from modelanvil.core.tenancy import get_active_actor, set_active_actor

log = logging.getLogger(__name__)
API = "/api/v1/"


@dataclass
class Result:
    status: int
    data: Any

    @property
    def ok(self) -> bool:
        return 200 <= self.status < 300


class Dispatcher:
    def __init__(self, outer, *, agent_key_id=None, authorization: str | None = None, project_id=None):
        self._outer = outer
        self._agent_key_id = agent_key_id
        self._authorization = authorization
        self.project_id = str(project_id) if project_id else None
        self._factory = RequestFactory()

    def call(self, method: str, path: str, *, body=None, query=None, project=None, headers=None,
             upload: tuple[str, bytes, str] | None = None) -> Result:
        if not path.startswith(API) or ".." in path:
            raise ValueError("Tools may only call the ModelAnvil API.")
        extra = {"HTTP_HOST": self._outer.get_host(), "wsgi.url_scheme": self._outer.scheme,
                 "REMOTE_ADDR": self._outer.META.get("REMOTE_ADDR", "127.0.0.1"),
                 "HTTP_USER_AGENT": "ModelAnvil MCP"}
        chosen = project or self.project_id
        if chosen:
            extra["HTTP_X_PROJECT_ID"] = str(chosen)
        for name, value in (headers or {}).items():
            extra["HTTP_" + name.upper().replace("-", "_")] = value
        if self._authorization:
            extra["HTTP_AUTHORIZATION"] = self._authorization
        target = path + (("?" + urlencode(query, doseq=True)) if query else "")
        if upload is not None:
            name, content, media_type = upload
            request = self._factory.post(target, data={"file": SimpleUploadedFile(name, content, media_type)}, **extra)
        elif method.upper() in ("GET", "HEAD", "DELETE"):
            request = self._factory.generic(method.upper(), target, **extra)
        else:
            request = self._factory.generic(method.upper(), target, data=json.dumps(body if body is not None else {}),
                                            content_type="application/json", **extra)
        if self._agent_key_id is not None:
            request.modelanvil_agent_key_id = self._agent_key_id
        request._dont_enforce_csrf_checks = True
        try:
            match = resolve(path)
        except Resolver404:
            return Result(404, {"detail": "Not found."})
        # The call signs in as the agent; whoever was acting before it acts again afterwards.
        before = get_active_actor()
        try:
            response = match.func(request, *match.args, **match.kwargs)
            if hasattr(response, "render") and not getattr(response, "is_rendered", True):
                response.render()
        except Exception:  # noqa: BLE001 - a tool must report, not crash the MCP request
            log.exception("agent tool dispatch failed: %s %s", method, path)
            return Result(500, {"detail": "ModelAnvil hit an internal error running this step."})
        finally:
            set_active_actor(before)
        content_type = response.get("Content-Type", "")
        if response.status_code == 204 or not getattr(response, "content", b""):
            return Result(response.status_code, None)
        if "json" in content_type:
            try:
                return Result(response.status_code, json.loads(response.content))
            except ValueError:
                pass
        return Result(response.status_code, {"content_type": content_type, "bytes": len(response.content)})
