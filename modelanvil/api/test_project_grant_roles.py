"""Cross-project grants respect their role.

A project can share a resource with another project. A viewer grant lets the
other project see and use it (for example, pick a shared model for a new
version in its own project), but not change or delete it. A grant of the
action's role (engineer for most edits) allows the change.
"""
from __future__ import annotations

from django.db import transaction
from django.test import RequestFactory, TestCase
from rest_framework.exceptions import PermissionDenied
from rest_framework.test import APIClient

from modelanvil.core.tenancy import bind_request, reset_context
from modelanvil.data.models import DataSource
from modelanvil.identity.models import (
    ApiKey,
    Project,
    ProjectGrant,
    Role,
    Team,
    Tenant,
    generate_api_key,
    grant_role_for,
)
from modelanvil.runners.models import Model, TokenizerVersion


class ProjectGrantRoleTests(TestCase):
    def setUp(self):
        self.tenant = Tenant.objects.create(slug="grants", name="Grants")
        team = Team.objects.create(tenant_id=self.tenant.tenant_id, slug="team", name="Team")
        self.owner_project = Project.objects.create(tenant_id=self.tenant.tenant_id, team=team, slug="owner", name="Owner")
        self.other_project = Project.objects.create(tenant_id=self.tenant.tenant_id, team=team, slug="other", name="Other")
        self.source = DataSource.objects.create(
            tenant_id=self.tenant.tenant_id, project=self.owner_project, name="Shared source", kind="s3",
        )
        self.client = APIClient()
        self.client.credentials(HTTP_AUTHORIZATION=f"Bearer {self._key(Role.ENGINEER, self.other_project)}")

    def _key(self, role, project=None):
        raw, hashed = generate_api_key()
        ApiKey.objects.create(tenant_id=self.tenant.tenant_id, project=project, name=role, role=role, secret_hash=hashed)
        return raw

    def _grant(self, role, resource_type="all", resource_id=None):
        return ProjectGrant.objects.create(
            tenant_id=self.tenant.tenant_id, project=self.owner_project, granted_to_project=self.other_project,
            resource_type=resource_type, resource_id=resource_id, role=role,
        )

    def url(self):
        return f"/api/v1/data-sources/{self.source.source_id}/"

    def test_without_a_grant_the_resource_is_hidden(self):
        self.assertEqual(self.client.get(self.url()).status_code, 404)
        self.assertEqual(self.client.patch(self.url(), {"name": "x"}, format="json").status_code, 404)

    def test_viewer_grant_reads_but_cannot_change_or_delete(self):
        self._grant(Role.VIEWER)
        self.assertEqual(self.client.get(self.url()).status_code, 200)
        res = self.client.patch(self.url(), {"name": "renamed"}, format="json")
        self.assertEqual(res.status_code, 403)
        self.assertIn("shared it with yours as viewer", res.content.decode())
        self.assertEqual(self.client.delete(self.url()).status_code, 403)
        self.source.refresh_from_db()
        self.assertEqual(self.source.name, "Shared source")

    def test_engineer_grant_allows_changes(self):
        self._grant(Role.ENGINEER, resource_type="datasource", resource_id=self.source.source_id)
        res = self.client.patch(self.url(), {"name": "renamed"}, format="json")
        self.assertEqual(res.status_code, 200, res.content)
        self.source.refresh_from_db()
        self.assertEqual(self.source.name, "renamed")

    def test_strongest_matching_grant_wins(self):
        self._grant(Role.VIEWER)
        self._grant(Role.ENGINEER, resource_type="datasource")
        self.assertEqual(self.client.patch(self.url(), {"name": "renamed"}, format="json").status_code, 200)

    def test_grant_never_lifts_the_callers_own_role(self):
        self._grant(Role.ADMIN)
        viewer = APIClient()
        viewer.credentials(HTTP_AUTHORIZATION=f"Bearer {self._key(Role.VIEWER, self.other_project)}")
        self.assertEqual(viewer.get(self.url()).status_code, 200)
        self.assertEqual(viewer.patch(self.url(), {"name": "x"}, format="json").status_code, 403)

    def test_owning_project_and_workspace_wide_keys_are_unaffected(self):
        self._grant(Role.VIEWER)
        for key in (self._key(Role.ENGINEER, self.owner_project), self._key(Role.ENGINEER)):
            client = APIClient()
            client.credentials(HTTP_AUTHORIZATION=f"Bearer {key}")
            self.assertEqual(client.patch(self.url(), {"name": "ok"}, format="json").status_code, 200)

    def test_viewer_grant_still_lets_the_other_project_use_the_resource(self):
        model = Model.objects.create(tenant_id=self.tenant.tenant_id, project=self.owner_project, name="Shared")
        tok = TokenizerVersion.objects.create(
            tenant_id=self.tenant.tenant_id, project=self.other_project, name="Tok", vocabulary_size=10,
        )
        self._grant(Role.VIEWER, resource_type="model", resource_id=model.model_id)
        res = self.client.post("/api/v1/model-versions/", {
            "model": model.pk, "tokenizer": tok.pk, "revision_no": 1, "architecture_ref": "a",
        }, format="json")
        self.assertEqual(res.status_code, 201, res.content)

    def test_grant_role_for(self):
        self.assertIsNone(grant_role_for(self.source, project_id=self.owner_project.id, tenant_id=self.tenant.tenant_id))
        self.assertEqual(grant_role_for(self.source, project_id=self.other_project.id, tenant_id=self.tenant.tenant_id), "")
        self._grant(Role.REVIEWER)
        self.assertEqual(
            grant_role_for(self.source, project_id=self.other_project.id, tenant_id=self.tenant.tenant_id), Role.REVIEWER,
        )

    def test_changes_made_outside_get_object_are_checked_too(self):
        """Custom views that look a resource up themselves still hit the grant check on save."""
        self._grant(Role.VIEWER)
        request = RequestFactory().patch("/api/v1/anything/")
        request.modelanvil_tenant = self.tenant.tenant_id
        request.modelanvil_project_id = self.other_project.id
        request.modelanvil_required_role = Role.ENGINEER
        bind_request(request)
        try:
            self.source.name = "sneaky"
            with self.assertRaises(PermissionDenied), transaction.atomic():
                self.source.save()
            with self.assertRaises(PermissionDenied), transaction.atomic():
                self.source.delete()
        finally:
            reset_context()
        self.source.refresh_from_db()
        self.assertEqual(self.source.name, "Shared source")
