"""Who asks for an action, in the few facts a service needs. Services take a ``Caller``, never a web request."""
from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any

from rest_framework.exceptions import PermissionDenied

from modelanvil.identity.models import role_at_least


@dataclass(frozen=True)
class Caller:
    kind: str | None
    id: uuid.UUID | None
    role: str | None
    user_id: Any = None
    agent: bool = False  # a connected agent acting for a person

    @classmethod
    def of(cls, request) -> Caller:
        """The caller that signing in put on a request."""
        return cls(kind=request.modelanvil_actor_kind, id=request.modelanvil_actor_id,
                   role=getattr(request, 'modelanvil_role', None), user_id=request.user.pk,
                   agent=getattr(request.auth, 'agent_grant', None) is not None)

    def require(self, role: str) -> None:
        if not role_at_least(self.role, role):
            raise PermissionDenied('Insufficient role for this action.')
