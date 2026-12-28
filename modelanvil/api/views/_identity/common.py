"""Shared RBAC base viewset and role-guard helpers for identity views."""
from __future__ import annotations

from typing import Optional
import uuid

from django.db import transaction
from rest_framework import serializers, status, viewsets
from rest_framework.permissions import IsAuthenticated
from rest_framework.response import Response

from modelanvil.core.models import record_audit
from modelanvil.core.tenancy import get_active_tenant
from modelanvil.identity.auth import TenantRBAC
from modelanvil.identity.models import (
    ApiKey,
    Membership,
    Role,
    Tenant,
    User,
    key_project_restriction,
    role_at_least,
)


def record_access(decision, kind, row, **facts):
    """One event for a change to who may do what. Roles and ids only: a person's address never lands in the history."""
    return record_audit(f'{kind}.{decision}', kind, row.pk, input_snapshot=facts)


def record_role(kind, row, before, **facts):
    """The same for a role that was given (``before`` is None) or changed. Asking for the role someone has changes nothing."""
    if before != row.role:
        record_access('role_change' if before else 'create', kind, row, **({'from': before, 'to': row.role} if before else {'role': row.role}), **facts)


def person(membership):
    return {'person': str(membership.user_id)}


def remove_membership(membership):
    with transaction.atomic():
        Tenant.objects.select_for_update().get(pk=membership.tenant_id)
        if membership.role == Role.OWNER:
            raise serializers.ValidationError('Owner access cannot be removed here.')
        keys = ApiKey.objects.filter(tenant_id=membership.tenant_id, created_by_id=membership.user_id, is_active=True).update(is_active=False)
        record_access('delete', 'membership', membership, role=membership.role, api_keys_stopped=keys, **person(membership))
        membership.delete()


def _role_change_refusal(caller_role, requested_role, current_role=None):
    """Return a 403 response when the caller may not make this role change.

    A caller can only grant roles up to their own, and can only change an
    existing assignment that is not above their own role (an admin can neither
    promote someone to owner nor demote an owner).
    """
    if not role_at_least(caller_role, requested_role):
        message = "Cannot grant a role above your own."
    elif current_role is not None and not role_at_least(caller_role, current_role):
        message = "Cannot change the role of someone above your own role."
    else:
        return None
    return Response({"error": {"code": "forbidden", "message": message}}, status=status.HTTP_403_FORBIDDEN)


def _last_owner_refusal(membership, requested_role):
    """Return a 409 response when this change would leave the tenant without an owner."""
    if membership.role != Role.OWNER or requested_role == Role.OWNER:
        return None
    other_owners = Membership.objects.filter(tenant_id=membership.tenant_id, role=Role.OWNER).exclude(pk=membership.pk)
    if other_owners.exists():
        return None
    return Response(
        {"error": {"code": "conflict", "message": "A workspace needs at least one owner."}},
        status=status.HTTP_409_CONFLICT,
    )


def _assign_tenant_role(request, tenant, validated):
    """Create or update a tenant membership from validated user-create data.

    Returns ``(membership, None)`` on success or ``(None, response)`` when the
    change is refused.
    """
    # Sign-up, sign-in and password reset all use lowercase emails.
    email = validated["email"].lower()
    role = validated["role"]
    caller_role = getattr(request, "modelanvil_role", None)
    refusal = _role_change_refusal(caller_role, role)
    if refusal is not None:
        return None, refusal
    with transaction.atomic():
        Tenant.objects.select_for_update().get(pk=tenant)
        user, _ = User.objects.get_or_create(
            email=email,
            defaults={"name": validated.get("name") or email.split("@")[0]},
        )
        membership, created = Membership.objects.get_or_create(
            tenant_id=tenant, user=user, defaults={"role": role}
        )
        before = None if created else membership.role
        if not created and membership.role != role:
            refusal = _role_change_refusal(caller_role, role, membership.role) or _last_owner_refusal(membership, role)
            if refusal is not None:
                return None, refusal
            membership.role = role
            membership.save(update_fields=["role", "role_rank"])
        record_role('membership', membership, before, **person(membership))
    return membership, None


class _TenantRBACViewSet(viewsets.ModelViewSet):
    """A ModelViewSet gated by the active-tenant RBAC model.

    ``required_role`` is set per-request in :meth:`initial` from the action,
    *before* DRF runs the permission checks, so :class:`TenantRBAC` sees the
    role appropriate to the action (reads are cheap, writes are privileged).
    """

    permission_classes = [IsAuthenticated, TenantRBAC]
    _ACTION_ROLES: dict[str, str] = {
        "list": Role.VIEWER,
        "retrieve": Role.VIEWER,
        "create": Role.ADMIN,
        "update": Role.ADMIN,
        "partial_update": Role.ADMIN,
        "destroy": Role.ADMIN,
    }

    def initial(self, request, *args: object, **kwargs: object) -> None:
        self.required_role = self._ACTION_ROLES.get(self.action, Role.VIEWER)  # type: ignore[attr-defined]
        super().initial(request, *args, **kwargs)


def _active_tenant() -> Optional[uuid.UUID]:
    return get_active_tenant()


def _outside_key_project(request, project_id) -> bool:
    """True when a key locked to one project targets a different project."""
    restricted = key_project_restriction(request)
    return restricted is not None and str(restricted) != str(project_id)


def _other_project_refusal() -> Response:
    return Response(
        {"error": {"code": "forbidden", "message": "This key can only manage its own project."}},
        status=status.HTTP_403_FORBIDDEN,
    )
