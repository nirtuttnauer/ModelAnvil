"""Teams, Projects, membership grants, project configs, and cross-project grants."""
from __future__ import annotations

from django.db import IntegrityError, transaction
from django.db.models import Q
from rest_framework import serializers, status
from rest_framework.response import Response

from modelanvil.api.views._identity.common import (
    _TenantRBACViewSet,
    _active_tenant,
    _other_project_refusal,
    _outside_key_project,
    _role_change_refusal,
    person,
    record_access,
    record_role,
)
from modelanvil.identity.models import (
    Project,
    ProjectConfig,
    ProjectGrant,
    ProjectMembership,
    Role,
    Team,
    TeamMembership,
    User,
    key_project_restriction,
    role_at_least,
)


class TeamSerializer(serializers.ModelSerializer):
    class Meta:
        model = Team
        fields = ("id", "slug", "name", "description", "created_at", "updated_at")
        read_only_fields = ("id", "created_at", "updated_at")


class TeamCreateSerializer(serializers.Serializer):
    slug = serializers.SlugField(max_length=64)
    name = serializers.CharField(max_length=200)
    description = serializers.CharField(required=False, allow_blank=True, default="")


class TeamViewSet(_TenantRBACViewSet):
    """Teams in the active tenant."""

    serializer_class = TeamSerializer
    lookup_field = "id"
    _ACTION_ROLES = {
        "list": Role.VIEWER,
        "retrieve": Role.VIEWER,
        "create": Role.MANAGER,
        "update": Role.MANAGER,
        "partial_update": Role.MANAGER,
        "destroy": Role.ADMIN,
    }

    def get_queryset(self):
        tenant = _active_tenant()
        if tenant is None:
            return Team.objects.none()
        return Team.objects.filter(tenant_id=tenant)

    def create(self, request, *args: object, **kwargs: object) -> Response:
        tenant = _active_tenant()
        ser = TeamCreateSerializer(data=request.data)
        ser.is_valid(raise_exception=True)
        if Team.objects.filter(tenant_id=tenant, slug=ser.validated_data["slug"]).exists():
            return Response(
                {"error": {"code": "conflict", "message": "A team with this slug already exists."}},
                status=status.HTTP_409_CONFLICT,
            )
        team = Team(tenant_id=tenant, **ser.validated_data)
        team.save()
        return Response(TeamSerializer(team).data, status=status.HTTP_201_CREATED)

    def destroy(self, request, *args: object, **kwargs: object) -> Response:
        instance = self.get_object()
        if instance.projects.exists():
            return Response(
                {"error": {"code": "conflict", "message": "Team still has projects; remove them first."}},
                status=status.HTTP_409_CONFLICT,
            )
        instance.delete()
        return Response(status=status.HTTP_204_NO_CONTENT)


class ProjectSerializer(serializers.ModelSerializer):
    team_slug = serializers.SlugField(source="team.slug", read_only=True)

    class Meta:
        model = Project
        fields = ("id", "team", "team_slug", "slug", "name", "description", "created_at", "updated_at")
        read_only_fields = ("id", "team_slug", "created_at", "updated_at")


class ProjectCreateSerializer(serializers.Serializer):
    team = serializers.UUIDField()
    slug = serializers.SlugField(max_length=64)
    name = serializers.CharField(max_length=200)
    description = serializers.CharField(required=False, allow_blank=True, default="")


class ProjectViewSet(_TenantRBACViewSet):
    """Projects in the active tenant, each owned by a team in the same tenant."""

    serializer_class = ProjectSerializer
    lookup_field = "id"
    _ACTION_ROLES = {
        "list": Role.VIEWER,
        "retrieve": Role.VIEWER,
        "create": Role.MANAGER,
        "update": Role.MANAGER,
        "partial_update": Role.MANAGER,
        "destroy": Role.ADMIN,
    }

    def get_queryset(self):
        tenant = _active_tenant()
        if tenant is None:
            return Project.objects.none()
        return Project.objects.filter(tenant_id=tenant).select_related("team")

    def update(self, request, *args: object, **kwargs: object) -> Response:
        if _outside_key_project(request, self.get_object().id):
            return _other_project_refusal()
        return super().update(request, *args, **kwargs)

    def destroy(self, request, *args: object, **kwargs: object) -> Response:
        if _outside_key_project(request, self.get_object().id):
            return _other_project_refusal()
        return Response(
            {"error": {"code": "conflict", "message": f"Read the list at {request.path}deletion/ and confirm it there with the project's name. Only an owner can."}},
            status=status.HTTP_409_CONFLICT,
        )

    def create(self, request, *args: object, **kwargs: object) -> Response:
        tenant = _active_tenant()
        ser = ProjectCreateSerializer(data=request.data)
        ser.is_valid(raise_exception=True)
        team = Team.objects.filter(tenant_id=tenant, pk=ser.validated_data["team"]).first()
        if team is None:
            return Response(
                {"error": {"code": "not_found", "message": "Team not found in this tenant."}},
                status=status.HTTP_404_NOT_FOUND,
            )
        if Project.objects.filter(tenant_id=tenant, slug=ser.validated_data["slug"]).exists():
            return Response(
                {"error": {"code": "conflict", "message": "A project with this slug already exists."}},
                status=status.HTTP_409_CONFLICT,
            )
        project = Project(
            team=team,
            tenant_id=tenant,
            slug=ser.validated_data["slug"],
            name=ser.validated_data["name"],
            description=ser.validated_data["description"],
        )
        project.save()
        return Response(ProjectSerializer(project).data, status=status.HTTP_201_CREATED)


class TeamMembershipSerializer(serializers.ModelSerializer):
    email = serializers.EmailField(source="user.email", read_only=True)
    name = serializers.CharField(source="user.name", read_only=True)

    class Meta:
        model = TeamMembership
        fields = ("id", "team", "email", "name", "role", "role_rank", "created_at")
        read_only_fields = ("id", "team", "email", "name", "role_rank", "created_at")


class TeamMembershipCreateSerializer(serializers.Serializer):
    team = serializers.UUIDField()
    user = serializers.EmailField()
    role = serializers.ChoiceField(choices=Role.choices, default=Role.VIEWER)
    name = serializers.CharField(required=False, allow_blank=True, default="")


class ProjectMembershipSerializer(serializers.ModelSerializer):
    email = serializers.EmailField(source="user.email", read_only=True)
    name = serializers.CharField(source="user.name", read_only=True)

    class Meta:
        model = ProjectMembership
        fields = ("id", "project", "email", "name", "role", "role_rank", "created_at")
        read_only_fields = ("id", "project", "email", "name", "role_rank", "created_at")


class ProjectMembershipCreateSerializer(serializers.Serializer):
    project = serializers.UUIDField()
    user = serializers.EmailField()
    role = serializers.ChoiceField(choices=Role.choices, default=Role.VIEWER)
    name = serializers.CharField(required=False, allow_blank=True, default="")


class _RoleUpdateSerializer(serializers.Serializer):
    """Role-only update payload shared by the membership viewsets."""

    role = serializers.ChoiceField(choices=Role.choices)


class _MembershipGrantViewSet(_TenantRBACViewSet):
    """Shared behavior for team/project membership grants."""

    lookup_field = "id"
    _ACTION_ROLES = {
        "list": Role.VIEWER,
        "retrieve": Role.VIEWER,
        "create": Role.MANAGER,
        "update": Role.MANAGER,
        "partial_update": Role.MANAGER,
        "destroy": Role.MANAGER,
    }
    _owner_label = ""
    _owner_field = ""

    _kind = ""  # what the history calls it

    def _facts(self, membership) -> dict:
        return {f"for_{self._owner_field}": str(getattr(membership, f"{self._owner_field}_id")), **person(membership)}

    def _grant_model(self):
        raise NotImplementedError

    def _owner(self, ser_validated: dict, tenant):
        raise NotImplementedError

    def get_create_serializer(self, **kwargs):
        raise NotImplementedError

    def create(self, request, *args: object, **kwargs: object) -> Response:
        tenant = _active_tenant()
        ser = self.get_create_serializer(data=request.data)
        ser.is_valid(raise_exception=True)
        owner = self._owner(ser.validated_data, tenant)
        if owner is None:
            return Response(
                {"error": {"code": "not_found", "message": f"{self._owner_label} not found in this tenant."}},
                status=status.HTTP_404_NOT_FOUND,
            )
        email = ser.validated_data["user"].lower()
        role = ser.validated_data["role"]
        caller_role = getattr(request, "modelanvil_role", None)
        refusal = _role_change_refusal(caller_role, role)
        if refusal is not None:
            return refusal
        with transaction.atomic():
            user, _ = User.objects.get_or_create(
                email=email,
                defaults={"name": ser.validated_data.get("name") or email.split("@")[0]},
            )
            membership, created = self._grant_model().objects.get_or_create(
                **{self._owner_field: owner},
                user=user,
                tenant_id=tenant,
                defaults={"role": role},
            )
            before = None if created else membership.role
            if not created and membership.role != role:
                refusal = _role_change_refusal(caller_role, role, membership.role)
                if refusal is not None:
                    return refusal
                membership.role = role
                membership.save(update_fields=["role", "role_rank"])
            record_role(self._kind, membership, before, **self._facts(membership))
        return Response(self.get_serializer(membership).data, status=status.HTTP_201_CREATED)

    def update(self, request, *args: object, **kwargs: object) -> Response:
        partial = kwargs.pop("partial", False)
        instance = self.get_object()
        ser = _RoleUpdateSerializer(data=request.data, partial=partial)
        ser.is_valid(raise_exception=True)
        if "role" in ser.validated_data:
            requested_role = ser.validated_data["role"]
            caller_role = getattr(request, "modelanvil_role", None)
            refusal = _role_change_refusal(caller_role, requested_role, instance.role)
            if refusal is not None:
                return refusal
            with transaction.atomic():
                before, instance.role = instance.role, requested_role
                instance.save()
                record_role(self._kind, instance, before, **self._facts(instance))
        return Response(self.get_serializer(instance).data)

    def destroy(self, request, *args: object, **kwargs: object) -> Response:
        instance = self.get_object()
        if not role_at_least(getattr(request, "modelanvil_role", None), instance.role):
            return Response(
                {"error": {"code": "forbidden", "message": "Cannot remove a grant above your own role."}},
                status=status.HTTP_403_FORBIDDEN,
            )
        with transaction.atomic():
            record_access('delete', self._kind, instance, role=instance.role, **self._facts(instance))
            instance.delete()
        return Response(status=status.HTTP_204_NO_CONTENT)


class TeamMembershipViewSet(_MembershipGrantViewSet):
    """Role grants on teams in the active tenant."""

    serializer_class = TeamMembershipSerializer
    _owner_label = "Team"
    _owner_field = "team"
    _kind = "team_membership"

    def _grant_model(self):
        return TeamMembership

    def _owner(self, ser_validated: dict, tenant):
        return Team.objects.filter(tenant_id=tenant, pk=ser_validated["team"]).first()

    def get_queryset(self):
        tenant = _active_tenant()
        if tenant is None:
            return TeamMembership.objects.none()
        queryset = TeamMembership.objects.filter(team__tenant_id=tenant).select_related("team", "user")
        team_id = self.request.query_params.get("team")
        if team_id:
            queryset = queryset.filter(team_id=team_id)
        return queryset.order_by("-role_rank")

    def get_create_serializer(self, **kwargs):
        return TeamMembershipCreateSerializer(**kwargs)


class ProjectMembershipViewSet(_MembershipGrantViewSet):
    """Explicit role grants on projects in the active tenant."""

    serializer_class = ProjectMembershipSerializer
    _owner_label = "Project"
    _owner_field = "project"
    _kind = "project_membership"

    def _grant_model(self):
        return ProjectMembership

    def _owner(self, ser_validated: dict, tenant):
        return Project.objects.filter(tenant_id=tenant, pk=ser_validated["project"]).first()

    def get_queryset(self):
        tenant = _active_tenant()
        if tenant is None:
            return ProjectMembership.objects.none()
        queryset = ProjectMembership.objects.filter(project__tenant_id=tenant).select_related("project", "user")
        project_id = self.request.query_params.get("project")
        if project_id:
            queryset = queryset.filter(project_id=project_id)
        return queryset.order_by("-role_rank")

    def get_create_serializer(self, **kwargs):
        return ProjectMembershipCreateSerializer(**kwargs)


class ProjectConfigSerializer(serializers.ModelSerializer):
    created_by_name = serializers.SerializerMethodField()

    class Meta:
        model = ProjectConfig
        fields = ("id", "project", "revision_no", "goals", "notes", "created_by_name", "created_at")
        read_only_fields = fields

    def get_created_by_name(self, obj: ProjectConfig):
        return obj.created_by.name if obj.created_by is not None else None


class ProjectConfigCreateSerializer(serializers.Serializer):
    project = serializers.UUIDField()
    goals = serializers.DictField()
    notes = serializers.CharField(required=False, allow_blank=True, default="")


class ProjectConfigViewSet(_TenantRBACViewSet):
    """Versioned project goals."""

    serializer_class = ProjectConfigSerializer
    lookup_field = "id"
    _ACTION_ROLES = {
        "list": Role.VIEWER,
        "retrieve": Role.VIEWER,
        "create": Role.MANAGER,
    }

    def get_queryset(self):
        tenant = _active_tenant()
        if tenant is None:
            return ProjectConfig.objects.none()
        queryset = ProjectConfig.objects.filter(project__tenant_id=tenant).select_related("project", "created_by")
        restricted = key_project_restriction(self.request)
        if restricted is not None:
            queryset = queryset.filter(project_id=restricted)
        project_id = self.request.query_params.get("project")
        if project_id:
            queryset = queryset.filter(project_id=project_id)
        return queryset.order_by("project", "-revision_no")

    def create(self, request, *args: object, **kwargs: object) -> Response:
        tenant = _active_tenant()
        ser = ProjectConfigCreateSerializer(data=request.data)
        ser.is_valid(raise_exception=True)
        project = Project.objects.filter(tenant_id=tenant, pk=ser.validated_data["project"]).first()
        if project is None:
            return Response(
                {"error": {"code": "not_found", "message": "Project not found in this tenant."}},
                status=status.HTTP_404_NOT_FOUND,
            )
        if _outside_key_project(request, project.id):
            return _other_project_refusal()
        for attempt in range(3):
            try:
                with transaction.atomic():
                    latest = (
                        ProjectConfig.objects.filter(project=project)
                        .order_by("-revision_no")
                        .values_list("revision_no", flat=True)
                        .first()
                    )
                    config = ProjectConfig(
                        project=project,
                        tenant_id=tenant,
                        revision_no=(latest or 0) + 1,
                        goals=ser.validated_data["goals"],
                        notes=ser.validated_data["notes"],
                        created_by=request.user,
                    )
                    config.save()
                return Response(ProjectConfigSerializer(config).data, status=status.HTTP_201_CREATED)
            except IntegrityError:
                if attempt == 2:
                    return Response(
                        {"error": {"code": "conflict", "message": "Concurrent config revision; retry the request."}},
                        status=status.HTTP_409_CONFLICT,
                    )
        return Response(
            {"error": {"code": "conflict", "message": "Concurrent config revision; retry the request."}},
            status=status.HTTP_409_CONFLICT,
        )

    def update(self, request, *args: object, **kwargs: object) -> Response:
        return Response(
            {"error": {"code": "method_not_allowed", "message": "Config revisions are immutable."}},
            status=status.HTTP_405_METHOD_NOT_ALLOWED,
        )

    def destroy(self, request, *args: object, **kwargs: object) -> Response:
        return Response(
            {"error": {"code": "method_not_allowed", "message": "Config revisions are immutable."}},
            status=status.HTTP_405_METHOD_NOT_ALLOWED,
        )


class ProjectGrantSerializer(serializers.ModelSerializer):
    class Meta:
        model = ProjectGrant
        fields = ("id", "tenant_id", "project", "granted_to_project", "resource_type", "resource_id", "role")
        read_only_fields = ("id", "tenant_id")


class ProjectGrantCreateSerializer(serializers.Serializer):
    project = serializers.UUIDField()
    granted_to_project = serializers.UUIDField()
    resource_type = serializers.CharField(required=False, default="all")
    resource_id = serializers.UUIDField(required=False, allow_null=True, default=None)
    role = serializers.ChoiceField(choices=Role.choices, default=Role.VIEWER)


class ProjectGrantViewSet(_TenantRBACViewSet):
    """Manage cross-project resource grants within the active tenant."""

    serializer_class = ProjectGrantSerializer
    lookup_field = "id"
    _ACTION_ROLES = {
        "list": Role.VIEWER,
        "retrieve": Role.VIEWER,
        "create": Role.MANAGER,
        "update": Role.MANAGER,
        "partial_update": Role.MANAGER,
        "destroy": Role.MANAGER,
    }

    def get_queryset(self):
        tenant = _active_tenant()
        if tenant is None:
            return ProjectGrant.objects.none()
        queryset = ProjectGrant.objects.filter(tenant_id=tenant).select_related("project", "granted_to_project")
        restricted = key_project_restriction(self.request)
        if restricted is not None:
            if self.request.method in ("GET", "HEAD", "OPTIONS"):
                queryset = queryset.filter(Q(project_id=restricted) | Q(granted_to_project_id=restricted))
            else:
                queryset = queryset.filter(project_id=restricted)
        return queryset

    def create(self, request, *args: object, **kwargs: object) -> Response:
        tenant = _active_tenant()
        ser = ProjectGrantCreateSerializer(data=request.data)
        ser.is_valid(raise_exception=True)
        owner_proj = Project.objects.filter(tenant_id=tenant, pk=ser.validated_data["project"]).first()
        target_proj = Project.objects.filter(tenant_id=tenant, pk=ser.validated_data["granted_to_project"]).first()
        if not owner_proj or not target_proj:
            return Response(
                {"error": {"code": "not_found", "message": "Project not found in this tenant."}},
                status=status.HTTP_404_NOT_FOUND,
            )
        if _outside_key_project(request, owner_proj.id):
            return _other_project_refusal()
        refusal = _role_change_refusal(getattr(request, "modelanvil_role", None), ser.validated_data.get("role", Role.VIEWER))
        if refusal is not None:
            return refusal
        if owner_proj.id == target_proj.id:
            return Response(
                {"error": {"code": "bad_request", "message": "Cannot grant a project access to itself."}},
                status=status.HTTP_400_BAD_REQUEST,
            )
        with transaction.atomic():
            grant, created = ProjectGrant.objects.get_or_create(
                tenant_id=tenant,
                project=owner_proj,
                granted_to_project=target_proj,
                resource_type=ser.validated_data.get("resource_type", "all"),
                resource_id=ser.validated_data.get("resource_id"),
                defaults={"role": ser.validated_data.get("role", Role.VIEWER)},
            )
            record_role('project_grant', grant, None if created else grant.role, **self._facts(grant))
        return Response(ProjectGrantSerializer(grant).data, status=status.HTTP_201_CREATED)

    def update(self, request, *args: object, **kwargs: object) -> Response:
        """Change only a grant's role; its projects and resource stay fixed."""
        partial = kwargs.pop("partial", False)
        instance = self.get_object()
        ser = _RoleUpdateSerializer(data=request.data, partial=partial)
        ser.is_valid(raise_exception=True)
        if "role" in ser.validated_data:
            refusal = _role_change_refusal(
                getattr(request, "modelanvil_role", None), ser.validated_data["role"], instance.role
            )
            if refusal is not None:
                return refusal
            with transaction.atomic():
                before, instance.role = instance.role, ser.validated_data["role"]
                instance.save(update_fields=["role"])
                record_role('project_grant', instance, before, **self._facts(instance))
        return Response(ProjectGrantSerializer(instance).data)

    @transaction.atomic
    def perform_destroy(self, instance: ProjectGrant) -> None:
        record_access('delete', 'project_grant', instance, role=instance.role, **self._facts(instance))
        super().perform_destroy(instance)

    @staticmethod
    def _facts(grant) -> dict:
        return {'for_project': str(grant.project_id), 'given_to_project': str(grant.granted_to_project_id), 'covers': grant.resource_type}
