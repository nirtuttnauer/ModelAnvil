"""The key a build works with: its own, short-lived, and switched off when the build ends."""
from __future__ import annotations

from datetime import timedelta

from django.utils import timezone

KEY_LIFETIME = timedelta(days=3)


def issue_key(build, *, user=None, role=None):
    """A key for this build alone: project-bound, capped by the starter's role, expiring in three days. No secret is kept."""
    from modelanvil.identity.models import ApiKey, Role, generate_api_key, role_at_least
    _, hashed = generate_api_key()
    granted = Role.ENGINEER if role is None or role_at_least(role, Role.ENGINEER) else role
    return ApiKey.objects.create(tenant_id=build.tenant_id, project_id=build.project_id, name=f'Model build {str(build.build_id)[-12:]}',
                                 secret_hash=hashed, role=granted, created_by=user, expires_at=timezone.now() + KEY_LIFETIME)


def extend_key(build):
    """Keep the key alive while the build is still moving, e.g. after days waiting for test-case approval or asleep."""
    from modelanvil.identity.models import ApiKey
    now = timezone.now()
    if build.agent_key_id:
        ApiKey.objects.filter(pk=build.agent_key_id, is_active=True, expires_at__lt=now + KEY_LIFETIME / 2).update(expires_at=now + KEY_LIFETIME)


def revoke_key(build):
    from modelanvil.identity.models import ApiKey
    if build.agent_key_id:
        ApiKey.objects.filter(pk=build.agent_key_id).update(is_active=False)
