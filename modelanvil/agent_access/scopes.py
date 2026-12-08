"""Permission scopes an agent can be granted, and the role each one needs.

A grant's role is the lowest role that covers every granted scope, capped by
the role of the person who approved it. Scopes then decide which MCP tools the
agent can see and call; the role decides what the underlying API allows.
"""
from __future__ import annotations

from dataclasses import dataclass

from modelanvil.identity.models import ROLE_RANK, Role


@dataclass(frozen=True)
class Scope:
    name: str
    label: str
    description: str
    role: str


SCOPES: tuple[Scope, ...] = (
    Scope("modelanvil:read", "Read your workspace",
          "See projects, models, datasets, training runs, evaluations and deployments.", Role.VIEWER),
    Scope("models:write", "Download models",
          "Search the model hub and download or import models into a project.", Role.ENGINEER),
    Scope("datasets:write", "Create datasets",
          "Upload examples and publish dataset revisions.", Role.ENGINEER),
    Scope("training:write", "Train models",
          "Start fine-tunes and training runs, and cancel them.", Role.ENGINEER),
    Scope("evals:write", "Evaluate and chat",
          "Run evaluations and comparisons, and chat with models.", Role.ENGINEER),
    Scope("deploy:write", "Export and deploy",
          "Export trained models, create release candidates, deploy models and publish them to the model hub.", Role.MANAGER),
)

BY_NAME = {scope.name: scope for scope in SCOPES}
ALL = tuple(scope.name for scope in SCOPES)
READ = "modelanvil:read"


def parse(value: str | None) -> list[str]:
    """Return known scopes from a space-separated string, in catalog order.

    An empty request asks for everything; the person narrows it on the consent
    screen. Unknown names are dropped rather than refused, as OAuth allows.
    """
    if not value or not value.strip():
        return list(ALL)
    requested = set(value.split())
    return [name for name in ALL if name in requested]


def normalize(names) -> list[str]:
    chosen = {name for name in names or () if name in BY_NAME}
    if chosen:
        chosen.add(READ)  # every write tool needs to read what it changes
    return [name for name in ALL if name in chosen]


def required_role(names) -> str:
    roles = [BY_NAME[name].role for name in names if name in BY_NAME] or [Role.VIEWER]
    return max(roles, key=lambda role: ROLE_RANK[role])


def cap_role(role: str, ceiling: str | None) -> str:
    if ceiling is None:
        return role
    return role if ROLE_RANK.get(role, 0) <= ROLE_RANK.get(ceiling, 0) else ceiling


def allowed_by_role(names, role: str) -> list[str]:
    """Drop scopes whose minimum role is above ``role``."""
    return [name for name in names if ROLE_RANK.get(role, 0) >= ROLE_RANK[BY_NAME[name].role]]
