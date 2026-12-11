"""Who someone is on the live channel, and the signed ticket that proves it.

Browsers cannot set an Authorization header on a WebSocket, and the session
cookie is not available in API-key mode, so the web app first asks the normal
API for a ticket (an ordinary authenticated request, so every role rule and the
CSRF check apply) and then opens the socket with it. A ticket is signed with
the instance secret, names one workspace and project, lives for a minute and is
accepted once.
"""

from __future__ import annotations

import secrets
import uuid
from dataclasses import dataclass
from typing import Optional

from django.core import signing

SALT = "modelanvil.live.ticket.v1"
TICKET_MAX_AGE = 60


@dataclass(frozen=True)
class Person:
    key_id: str
    user_id: str
    name: str
    role: str
    tenant_id: str
    project_id: Optional[str]
    nonce: str = ""

    def public(self) -> dict:
        return {"user": self.user_id, "name": self.name, "role": self.role}


def display_name(key) -> str:
    user = getattr(key, "created_by", None)
    if user is not None:
        name = (getattr(user, "name", "") or "").strip()
        if name:
            return name[:60]
        email = getattr(user, "email", "") or ""
        return (email.split("@", 1)[0] or "Teammate")[:60]
    return (getattr(key, "name", "") or "API key")[:60]


def person_for(key, role: str, project_id) -> Person:
    user_id = str(key.created_by_id) if getattr(key, "created_by_id", None) else f"key:{key.id}"
    return Person(key_id=str(key.id), user_id=user_id, name=display_name(key), role=role or "viewer",
                  tenant_id=str(key.tenant_id), project_id=str(project_id) if project_id else None)


def issue_ticket(person: Person) -> str:
    payload = {"k": person.key_id, "u": person.user_id, "n": person.name, "r": person.role,
               "t": person.tenant_id, "p": person.project_id, "x": secrets.token_urlsafe(12)}
    return signing.dumps(payload, salt=SALT, compress=True)


def read_ticket(ticket: str, max_age: int = TICKET_MAX_AGE) -> Optional[Person]:
    if not ticket or len(ticket) > 2048:
        return None
    try:
        data = signing.loads(ticket, salt=SALT, max_age=max_age)
        uuid.UUID(data["t"])
        uuid.UUID(data["k"])
        if data.get("p"):
            uuid.UUID(data["p"])
        return Person(key_id=data["k"], user_id=str(data["u"])[:64], name=str(data["n"])[:60],
                      role=str(data["r"])[:16], tenant_id=data["t"], project_id=data.get("p") or None,
                      nonce=str(data.get("x") or ""))
    except (signing.BadSignature, KeyError, TypeError, ValueError):
        return None
