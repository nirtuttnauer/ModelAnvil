"""Identity signal registrations.

Kept minimal for increment A: no cross-app signals yet. The module exists
so ``ready()`` has a stable import target and so later increments can hook
membership/tenant lifecycle events here.
"""

from __future__ import annotations

import logging

logger = logging.getLogger("modelanvil.identity")


def _on_membership_created(sender: type, instance: object, created: bool, **_kwargs: object) -> None:
    if created:
        logger.debug("membership created: %s", instance)


from django.db import models as _models
from modelanvil.identity.models import Membership as _Membership

_models.signals.post_save.connect(
    _on_membership_created, sender=_Membership, dispatch_uid="identity.membership_created"
)


def _guard_granted_resource(sender: type, instance: object, **_kwargs: object) -> None:
    """Refuse API changes to another project's resource beyond the grant's role.

    Views built on ``get_object`` are already checked by ``TenantRBAC``. This
    catches custom views that look a resource up another way. It only acts
    inside an API request that changes something, for a row that already
    exists in a different project and is shared through a grant.
    """
    if getattr(getattr(instance, "_state", None), "adding", True) and _kwargs.get("signal") is _models.signals.pre_save:
        return
    if not hasattr(instance, "project_id") or getattr(instance, "project_id", None) is None:
        return
    if getattr(getattr(instance, "_meta", None), "app_label", "") == "identity":
        # Grants, projects and memberships have their own role rules.
        return
    from modelanvil.core.tenancy import get_active_project, get_active_request
    request = get_active_request()
    if request is None or request.method in ("GET", "HEAD", "OPTIONS"):
        return
    required = getattr(request, "modelanvil_required_role", None)
    if not required or get_active_project() is None:
        return
    from modelanvil.identity.models import grant_role_for, role_at_least
    grant_role = grant_role_for(instance)
    if grant_role and not role_at_least(grant_role, required):
        from modelanvil.identity.models import grant_denied
        raise grant_denied(grant_role, required)


_models.signals.pre_save.connect(_guard_granted_resource, dispatch_uid="identity.granted_resource_save")
_models.signals.pre_delete.connect(_guard_granted_resource, dispatch_uid="identity.granted_resource_delete")
