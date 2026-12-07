"""Role-assignment boundaries on the organization API.

A caller can grant roles only up to their own, cannot change or remove an
assignment above their own role, cannot leave a workspace without an owner,
and cannot edit the shared user row that every tenant of that person sees.
"""
from __future__ import annotations

from django.test import TestCase, override_settings
from rest_framework.test import APIClient

from modelanvil.api.test_organization import _api_key
from modelanvil.identity.models import (
    Membership,
    Project,
    ProjectGrant,
    ProjectMembership,
    Team,
    TeamMembership,
    Tenant,
    User,
)


@override_settings(ALLOWED_HOSTS=["testserver"])
class RoleBoundaryTests(TestCase):
    def setUp(self) -> None:
        self.client = APIClient()
        self.tenant = Tenant.objects.create(slug="org", name="Org")
        self.other_tenant = Tenant.objects.create(slug="other", name="Other")
        self.owner = User.objects.create(email="owner@example.com", name="Owner")
        self.owner_membership = Membership.objects.create(tenant=self.tenant, user=self.owner, role="owner")
        self.admin_key = _api_key(self.tenant, "admin")
        self.manager_key = _api_key(self.tenant, "manager")
        self.owner_key = _api_key(self.tenant, "owner")
        self.team = Team.objects.create(slug="eng", name="Eng", tenant_id=self.tenant.tenant_id)
        self.project = Project.objects.create(team=self.team, slug="p1", name="P1", tenant_id=self.tenant.tenant_id)
        self.project_2 = Project.objects.create(team=self.team, slug="p2", name="P2", tenant_id=self.tenant.tenant_id)

    def test_admin_cannot_grant_owner(self) -> None:
        for url in ("/api/v1/users/", "/api/v1/memberships/"):
            response = self.client.post(url, {"email": "new@example.com", "role": "owner"}, format="json", **self.admin_key)
            self.assertEqual(response.status_code, 403, f"{url}: {response.content}")
        self.assertFalse(Membership.objects.filter(user__email="new@example.com", role="owner").exists())

    def test_admin_can_still_add_members_up_to_own_role(self) -> None:
        response = self.client.post("/api/v1/memberships/", {"email": "new@example.com", "role": "admin"}, format="json", **self.admin_key)
        self.assertEqual(response.status_code, 201, response.content)
        self.assertEqual(response.json()["role"], "admin")

    def test_admin_cannot_demote_owner_through_create(self) -> None:
        for url in ("/api/v1/users/", "/api/v1/memberships/"):
            response = self.client.post(url, {"email": "owner@example.com", "role": "viewer"}, format="json", **self.admin_key)
            self.assertEqual(response.status_code, 403, f"{url}: {response.content}")
        self.owner_membership.refresh_from_db()
        self.assertEqual(self.owner_membership.role, "owner")

    def test_admin_cannot_demote_owner_through_update(self) -> None:
        response = self.client.patch(
            f"/api/v1/memberships/{self.owner_membership.id}/", {"role": "viewer"}, format="json", **self.admin_key,
        )
        self.assertEqual(response.status_code, 403, response.content)
        self.owner_membership.refresh_from_db()
        self.assertEqual(self.owner_membership.role, "owner")

    def test_last_owner_cannot_be_demoted(self) -> None:
        response = self.client.patch(
            f"/api/v1/memberships/{self.owner_membership.id}/", {"role": "admin"}, format="json", **self.owner_key,
        )
        self.assertEqual(response.status_code, 409, response.content)
        second = User.objects.create(email="owner2@example.com", name="Owner 2")
        Membership.objects.create(tenant=self.tenant, user=second, role="owner")
        response = self.client.patch(
            f"/api/v1/memberships/{self.owner_membership.id}/", {"role": "admin"}, format="json", **self.owner_key,
        )
        self.assertEqual(response.status_code, 200, response.content)
        self.owner_membership.refresh_from_db()
        self.assertEqual(self.owner_membership.role, "admin")

    def test_tenant_admin_cannot_edit_shared_user_row(self) -> None:
        victim = User.objects.create(email="victim@example.com", name="Victim")
        Membership.objects.create(tenant=self.other_tenant, user=victim, role="owner")
        response = self.client.post("/api/v1/users/", {"email": "victim@example.com", "role": "viewer"}, format="json", **self.admin_key)
        self.assertEqual(response.status_code, 201, response.content)
        for method in (self.client.patch, self.client.put):
            response = method(
                f"/api/v1/users/{victim.id}/",
                {"email": "attacker@example.com", "name": "x", "is_active": False},
                format="json",
                **self.admin_key,
            )
            self.assertEqual(response.status_code, 405, response.content)
        victim.refresh_from_db()
        self.assertEqual(victim.email, "victim@example.com")
        self.assertTrue(victim.is_active)

    def test_manager_cannot_grant_team_or_project_role_above_own(self) -> None:
        response = self.client.post(
            "/api/v1/team-memberships/",
            {"team": str(self.team.id), "user": "x@example.com", "role": "owner"},
            format="json",
            **self.manager_key,
        )
        self.assertEqual(response.status_code, 403, response.content)
        response = self.client.post(
            "/api/v1/project-memberships/",
            {"project": str(self.project.id), "user": "x@example.com", "role": "admin"},
            format="json",
            **self.manager_key,
        )
        self.assertEqual(response.status_code, 403, response.content)
        self.assertFalse(TeamMembership.objects.exists())
        self.assertFalse(ProjectMembership.objects.exists())

    def test_manager_cannot_change_or_remove_grant_above_own(self) -> None:
        grant = TeamMembership.objects.create(team=self.team, user=self.owner, role="admin", tenant_id=self.tenant.tenant_id)
        response = self.client.patch(f"/api/v1/team-memberships/{grant.id}/", {"role": "viewer"}, format="json", **self.manager_key)
        self.assertEqual(response.status_code, 403, response.content)
        response = self.client.post(
            "/api/v1/team-memberships/",
            {"team": str(self.team.id), "user": "owner@example.com", "role": "viewer"},
            format="json",
            **self.manager_key,
        )
        self.assertEqual(response.status_code, 403, response.content)
        response = self.client.delete(f"/api/v1/team-memberships/{grant.id}/", **self.manager_key)
        self.assertEqual(response.status_code, 403, response.content)
        grant.refresh_from_db()
        self.assertEqual(grant.role, "admin")

    def test_project_grant_role_is_capped_and_only_role_is_editable(self) -> None:
        response = self.client.post(
            "/api/v1/project-grants/",
            {"project": str(self.project.id), "granted_to_project": str(self.project_2.id), "role": "owner"},
            format="json",
            **self.manager_key,
        )
        self.assertEqual(response.status_code, 403, response.content)
        grant = ProjectGrant.objects.create(
            tenant_id=self.tenant.tenant_id, project=self.project, granted_to_project=self.project_2, role="viewer",
        )
        response = self.client.patch(f"/api/v1/project-grants/{grant.id}/", {"role": "owner"}, format="json", **self.manager_key)
        self.assertEqual(response.status_code, 403, response.content)
        response = self.client.patch(f"/api/v1/project-grants/{grant.id}/", {"role": "engineer"}, format="json", **self.manager_key)
        self.assertEqual(response.status_code, 200, response.content)
        grant.refresh_from_db()
        self.assertEqual(grant.role, "engineer")

    def test_member_email_is_matched_case_insensitively(self) -> None:
        response = self.client.post("/api/v1/memberships/", {"email": "Owner@Example.com", "role": "owner"}, format="json", **self.owner_key)
        self.assertEqual(response.status_code, 201, response.content)
        self.assertEqual(User.objects.filter(email__iexact="owner@example.com").count(), 1)

    def test_project_scoped_key_cannot_mint_wider_key(self) -> None:
        from modelanvil.identity.models import ApiKey, generate_api_key

        secret, digest = generate_api_key()
        ApiKey.objects.create(tenant=self.tenant, name="scoped", role="engineer", secret_hash=digest, project=self.project)
        scoped = {"HTTP_AUTHORIZATION": f"Bearer {secret}"}
        response = self.client.post("/api/v1/api-keys/", {"name": "wider"}, format="json", **scoped)
        self.assertEqual(response.status_code, 201, response.content)
        self.assertEqual(response.json()["project"], str(self.project.id))
        response = self.client.post(
            "/api/v1/api-keys/", {"name": "other", "project": str(self.project_2.id)}, format="json", **scoped,
        )
        self.assertEqual(response.status_code, 403, response.content)


@override_settings(ALLOWED_HOSTS=["testserver"])
class ProjectHeaderLookupTests(TestCase):
    def test_project_header_resolves_against_the_keys_tenant_not_a_stale_one(self) -> None:
        from rest_framework.test import APIRequestFactory

        from modelanvil.core.tenancy import set_active_tenant
        from modelanvil.identity.auth import ApiKeyAuthentication
        from modelanvil.identity.models import ApiKey, generate_api_key

        tenant = Tenant.objects.create(slug="mine", name="Mine")
        stale = Tenant.objects.create(slug="stale", name="Stale")
        team = Team.objects.create(slug="t", name="T", tenant_id=tenant.tenant_id)
        project = Project.objects.create(team=team, slug="p", name="P", tenant_id=tenant.tenant_id)
        secret, digest = generate_api_key()
        ApiKey.objects.create(tenant=tenant, name="k", role="engineer", secret_hash=digest)
        request = APIRequestFactory().get(
            "/api/v1/projects/", HTTP_AUTHORIZATION=f"Bearer {secret}", HTTP_X_PROJECT_ID=str(project.id),
        )
        set_active_tenant(stale.tenant_id)
        try:
            from rest_framework.request import Request

            drf_request = Request(request)
            ApiKeyAuthentication().authenticate(drf_request)
            self.assertEqual(drf_request.modelanvil_project_id, project.id)
        finally:
            set_active_tenant(None)
