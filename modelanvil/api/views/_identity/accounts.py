"""Tenant, User, API key, and tenant Membership API views."""
from __future__ import annotations

from django.db import transaction
from rest_framework import serializers, status, viewsets
from rest_framework.permissions import IsAuthenticated
from rest_framework.response import Response

from modelanvil.api.views._identity.common import (
    _TenantRBACViewSet,
    _active_tenant,
    _assign_tenant_role,
    _last_owner_refusal,
    _role_change_refusal,
    person,
    record_access,
    record_role,
    remove_membership,
)
from modelanvil.identity.auth import TenantRBAC
from modelanvil.identity.models import (
    ApiKey,
    Membership,
    Project,
    Role,
    Tenant,
    User,
    generate_api_key,
    role_at_least,
)


class TenantSerializer(serializers.ModelSerializer):
    class Meta:
        model = Tenant
        fields = ("tenant_id", "slug", "name", "status", "created_at", "updated_at")
        read_only_fields = fields


class TenantViewSet(viewsets.ReadOnlyModelViewSet):
    """The active tenant."""

    serializer_class = TenantSerializer
    permission_classes = [IsAuthenticated, TenantRBAC]
    required_role = Role.VIEWER
    lookup_field = "tenant_id"

    def get_queryset(self):
        tenant = _active_tenant()
        if tenant is None:
            return Tenant.objects.none()
        return Tenant.objects.filter(tenant_id=tenant)


class UserSerializer(serializers.ModelSerializer):
    class Meta:
        model = User
        fields = ("id", "email", "name", "is_active", "created_at")
        read_only_fields = ("id", "created_at")


class UserCreateSerializer(serializers.Serializer):
    email = serializers.EmailField()
    role = serializers.ChoiceField(choices=Role.choices, default=Role.VIEWER)
    name = serializers.CharField(required=False, allow_blank=True, default="")


class UserViewSet(_TenantRBACViewSet):
    """Manage the people who belong to the active tenant."""

    serializer_class = UserSerializer
    lookup_field = "id"
    http_method_names = ["get", "post", "delete", "head", "options"]

    def get_queryset(self):
        tenant = _active_tenant()
        if tenant is None:
            return User.objects.none()
        member_ids = Membership.objects.filter(tenant_id=tenant).values_list("user_id", flat=True)
        return User.objects.filter(id__in=member_ids).order_by("email")

    def create(self, request, *args: object, **kwargs: object) -> Response:
        tenant = _active_tenant()
        ser = UserCreateSerializer(data=request.data)
        ser.is_valid(raise_exception=True)
        membership, refusal = _assign_tenant_role(request, tenant, ser.validated_data)
        if refusal is not None:
            return refusal
        return Response(UserSerializer(membership.user).data, status=status.HTTP_201_CREATED)

    def destroy(self, request, *args: object, **kwargs: object) -> Response:
        tenant = _active_tenant()
        user = self.get_object()
        membership = Membership.objects.get(tenant_id=tenant, user_id=user.id)
        remove_membership(membership)
        return Response(status=status.HTTP_204_NO_CONTENT)


class ApiKeySerializer(serializers.ModelSerializer):
    class Meta:
        model = ApiKey
        fields = ("id", "name", "role", "project", "last_used_at", "expires_at", "is_active", "created_at")
        read_only_fields = ("id", "last_used_at", "created_at")


class ApiKeyCreateSerializer(serializers.Serializer):
    name = serializers.CharField(max_length=200)
    role = serializers.ChoiceField(choices=Role.choices, default=Role.ENGINEER)
    project = serializers.UUIDField(required=False, allow_null=True)
    expires_at = serializers.DateTimeField(required=False, allow_null=True)


class ApiKeyViewSet(_TenantRBACViewSet):
    """Manage API keys for the active tenant."""

    serializer_class = ApiKeySerializer
    lookup_field = "id"
    _ACTION_ROLES = {
        "list": Role.VIEWER,
        "retrieve": Role.VIEWER,
        "create": Role.ENGINEER,
        "update": Role.ADMIN,
        "partial_update": Role.ADMIN,
        "destroy": Role.ADMIN,
    }

    def get_queryset(self):
        tenant = _active_tenant()
        if tenant is None:
            return ApiKey.objects.none()
        return ApiKey.objects.filter(tenant_id=tenant).order_by("-created_at")

    @transaction.atomic
    def create(self, request, *args: object, **kwargs: object) -> Response:
        tenant = _active_tenant()
        ser = ApiKeyCreateSerializer(data=request.data)
        ser.is_valid(raise_exception=True)
        if not role_at_least(request.modelanvil_role, ser.validated_data["role"]):
            raise serializers.ValidationError({"role": "Cannot grant a role above your own."})
        secret, secret_hash = generate_api_key()
        project_id = ser.validated_data.get("project")
        caller_project = getattr(request.user, "project_id", None)
        if caller_project:
            # A project-scoped key can only mint keys for that same project;
            # otherwise it could escape its scope with a tenant-wide key.
            if project_id and project_id != caller_project:
                return Response(
                    {"error": {"code": "forbidden", "message": "This key can only create keys for its own project."}},
                    status=status.HTTP_403_FORBIDDEN,
                )
            project_id = caller_project
        if project_id:
            if not Project.objects.filter(tenant_id=tenant, id=project_id).exists():
                return Response(
                    {"error": {"code": "not_found", "message": "Project not found in this tenant."}},
                    status=status.HTTP_404_NOT_FOUND,
                )
        key = ApiKey.objects.create(
            tenant_id=tenant,
            project_id=project_id,
            name=ser.validated_data["name"],
            role=ser.validated_data["role"],
            secret_hash=secret_hash,
            expires_at=ser.validated_data.get("expires_at"),
            created_by=getattr(request.user, "created_by", None),
        )
        record_access('create', 'api_key', key, role=key.role, for_project=str(key.project_id) if key.project_id else None,
                      expires_at=key.expires_at.isoformat() if key.expires_at else None)
        data = ApiKeySerializer(key).data
        data["secret"] = secret  # plaintext, shown exactly once
        return Response(data, status=status.HTTP_201_CREATED)

    def update(self, request, *args: object, **kwargs: object) -> Response:
        requested_role = request.data.get("role")
        if requested_role is not None and not role_at_least(request.modelanvil_role, requested_role):
            raise serializers.ValidationError({"role": "Cannot grant a role above your own."})
        caller_project = getattr(request.user, "project_id", None)
        if caller_project and "project" in request.data:
            project_id = request.data.get("project")
            if str(project_id or "") != str(caller_project):
                return Response(
                    {"error": {"code": "forbidden", "message": "This key can only update keys for its own project."}},
                    status=status.HTTP_403_FORBIDDEN,
                )
        return super().update(request, *args, **kwargs)

    @transaction.atomic
    def perform_update(self, serializer) -> None:
        fields = ("name", "role", "project_id", "expires_at", "is_active")
        before = {name: getattr(serializer.instance, name) for name in fields}
        key = serializer.save()
        changed = [name for name in fields if getattr(key, name) != before[name]]
        if changed:
            facts = {'changed': [name.removesuffix('_id') for name in changed]}
            if 'role' in changed:
                facts.update({'from': before['role'], 'to': key.role})
            if 'is_active' in changed:
                facts['active'] = key.is_active
            record_access('update', 'api_key', key, **facts)

    @transaction.atomic
    def perform_destroy(self, instance: ApiKey) -> None:
        if not instance.is_active:  # deleting it again changes nothing
            return
        instance.is_active = False
        instance.save(update_fields=["is_active"])
        record_access('delete', 'api_key', instance, role=instance.role)


class MembershipSerializer(serializers.ModelSerializer):
    email = serializers.EmailField(source="user.email", read_only=True)

    class Meta:
        model = Membership
        fields = ("id", "tenant_id", "user_id", "email", "role", "role_rank", "created_at")
        read_only_fields = ("id", "tenant_id", "user_id", "role_rank", "created_at")


class MembershipUpdateSerializer(serializers.Serializer):
    role = serializers.ChoiceField(choices=Role.choices)


class MembershipViewSet(_TenantRBACViewSet):
    """Manage role assignments (memberships) in the active tenant."""

    serializer_class = MembershipSerializer
    lookup_field = "id"

    def get_queryset(self):
        tenant = _active_tenant()
        if tenant is None:
            return Membership.objects.none()
        return (
            Membership.objects.filter(tenant_id=tenant)
            .select_related("user")
            .order_by("-role_rank")
        )

    def create(self, request, *args: object, **kwargs: object) -> Response:
        tenant = _active_tenant()
        ser = UserCreateSerializer(data=request.data)
        ser.is_valid(raise_exception=True)
        membership, refusal = _assign_tenant_role(request, tenant, ser.validated_data)
        if refusal is not None:
            return refusal
        return Response(MembershipSerializer(membership).data, status=status.HTTP_201_CREATED)

    def update(self, request, *args: object, **kwargs: object) -> Response:
        partial = kwargs.pop("partial", False)
        instance = self.get_object()
        ser = MembershipUpdateSerializer(data=request.data, partial=partial)
        ser.is_valid(raise_exception=True)
        if "role" in ser.validated_data:
            requested_role = ser.validated_data["role"]
            caller_role = getattr(request, "modelanvil_role", None)
            with transaction.atomic():
                Tenant.objects.select_for_update().get(pk=instance.tenant_id)
                instance.refresh_from_db()
                refusal = _role_change_refusal(caller_role, requested_role, instance.role) or _last_owner_refusal(
                    instance, requested_role
                )
                if refusal is not None:
                    return refusal
                before, instance.role = instance.role, requested_role
                instance.save()
                record_role('membership', instance, before, **person(instance))
        return Response(MembershipSerializer(instance).data)

    def destroy(self, request, *args: object, **kwargs: object) -> Response:
        membership = self.get_object()
        if not role_at_least(getattr(request, "modelanvil_role", None), membership.role):
            return Response(
                {"error": {"code": "forbidden", "message": "Cannot remove someone above your own role."}},
                status=status.HTTP_403_FORBIDDEN,
            )
        remove_membership(membership)
        return Response(status=status.HTTP_204_NO_CONTENT)
