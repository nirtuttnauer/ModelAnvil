"""Identity REST API (WP-02).

Re-exports viewsets, serializers, and helpers from ``_identity/``.
"""
from __future__ import annotations

from modelanvil.api.views._identity.accounts import (
    ApiKeyCreateSerializer,
    ApiKeySerializer,
    ApiKeyViewSet,
    MembershipSerializer,
    MembershipUpdateSerializer,
    MembershipViewSet,
    TenantSerializer,
    TenantViewSet,
    UserCreateSerializer,
    UserSerializer,
    UserViewSet,
)
from modelanvil.api.views._identity.common import (
    _TenantRBACViewSet,
    _active_tenant,
    _assign_tenant_role,
    _last_owner_refusal,
    _other_project_refusal,
    _outside_key_project,
    _role_change_refusal,
    remove_membership,
)
from modelanvil.api.views._identity.projects import (
    ProjectConfigCreateSerializer,
    ProjectConfigSerializer,
    ProjectConfigViewSet,
    ProjectCreateSerializer,
    ProjectGrantCreateSerializer,
    ProjectGrantSerializer,
    ProjectGrantViewSet,
    ProjectMembershipCreateSerializer,
    ProjectMembershipSerializer,
    ProjectMembershipViewSet,
    ProjectSerializer,
    ProjectViewSet,
    TeamCreateSerializer,
    TeamMembershipCreateSerializer,
    TeamMembershipSerializer,
    TeamMembershipViewSet,
    TeamSerializer,
    TeamViewSet,
    _MembershipGrantViewSet,
    _RoleUpdateSerializer,
)

__all__ = [
    'ApiKeyCreateSerializer', 'ApiKeySerializer', 'ApiKeyViewSet',
    'MembershipSerializer', 'MembershipUpdateSerializer', 'MembershipViewSet',
    'ProjectConfigCreateSerializer', 'ProjectConfigSerializer', 'ProjectConfigViewSet',
    'ProjectCreateSerializer', 'ProjectGrantCreateSerializer', 'ProjectGrantSerializer',
    'ProjectGrantViewSet', 'ProjectMembershipCreateSerializer', 'ProjectMembershipSerializer',
    'ProjectMembershipViewSet', 'ProjectSerializer', 'ProjectViewSet',
    'TeamCreateSerializer', 'TeamMembershipCreateSerializer', 'TeamMembershipSerializer',
    'TeamMembershipViewSet', 'TeamSerializer', 'TeamViewSet',
    'TenantSerializer', 'TenantViewSet', 'UserCreateSerializer', 'UserSerializer',
    'UserViewSet', '_MembershipGrantViewSet', '_RoleUpdateSerializer',
    '_TenantRBACViewSet', '_active_tenant', '_assign_tenant_role',
    '_last_owner_refusal', '_other_project_refusal', '_outside_key_project',
    '_role_change_refusal', 'remove_membership',
]
