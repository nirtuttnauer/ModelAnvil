"""A key restricted to one project cannot reach other projects in its tenant.

Each test is a request sequence that used to succeed: a project-restricted key
granting itself access to another project, acting as a worker across every
project, editing another project or its configuration, or moving its own
artifacts and datasets into another project.
"""
from __future__ import annotations

from django.test import TestCase
from rest_framework.test import APIClient

from modelanvil.artifacts.models import Artifact, Dataset
from modelanvil.identity.models import ApiKey, Project, ProjectConfig, ProjectGrant, Role, Team, Tenant, generate_api_key


class ProjectKeyIsolationTests(TestCase):
    def setUp(self):
        self.client = APIClient()
        self.tenant = Tenant.objects.create(slug="iso", name="Isolation")
        team = Team.objects.create(tenant_id=self.tenant.tenant_id, slug="team", name="Team")
        self.proj_a = Project.objects.create(tenant_id=self.tenant.tenant_id, team=team, slug="a", name="A")
        self.proj_b = Project.objects.create(tenant_id=self.tenant.tenant_id, team=team, slug="b", name="B")
        self.artifact_a = Artifact.objects.create(
            tenant_id=self.tenant.tenant_id, project=self.proj_a, storage_location_id="loc",
            object_key="a", sha256="a" * 64, byte_size=1, media_type="application/octet-stream",
            state=Artifact.State.COMMITTED,
        )

    def use(self, role, project=None, header_project=None):
        raw, hashed = generate_api_key()
        ApiKey.objects.create(tenant_id=self.tenant.tenant_id, project=project, name=f"{role}", role=role,
                              secret_hash=hashed)
        self.client.credentials(HTTP_AUTHORIZATION=f"Bearer {raw}")
        if header_project is not None:
            self.client.credentials(HTTP_AUTHORIZATION=f"Bearer {raw}", HTTP_X_PROJECT_ID=str(header_project.id))

    # Project grants ------------------------------------------------------
    def test_restricted_manager_cannot_grant_itself_another_projects_resources(self):
        self.use(Role.MANAGER, project=self.proj_b)
        res = self.client.post("/api/v1/project-grants/", {
            "project": str(self.proj_a.id), "granted_to_project": str(self.proj_b.id), "resource_type": "all",
        }, format="json")
        self.assertEqual(res.status_code, 403, res.content)
        self.assertFalse(ProjectGrant.objects.exists())
        self.assertEqual(self.client.get("/api/v1/artifacts/").json()["results"], [])

    def test_restricted_manager_can_share_its_own_project(self):
        self.use(Role.MANAGER, project=self.proj_b)
        res = self.client.post("/api/v1/project-grants/", {
            "project": str(self.proj_b.id), "granted_to_project": str(self.proj_a.id),
        }, format="json")
        self.assertEqual(res.status_code, 201, res.content)

    def test_restricted_manager_cannot_delete_grants_another_project_gave(self):
        grant = ProjectGrant.objects.create(tenant_id=self.tenant.tenant_id, project=self.proj_a,
                                            granted_to_project=self.proj_b, resource_type="all")
        other = Project.objects.create(tenant_id=self.tenant.tenant_id, team=self.proj_a.team, slug="c", name="C")
        hidden = ProjectGrant.objects.create(tenant_id=self.tenant.tenant_id, project=self.proj_a,
                                             granted_to_project=other, resource_type="all")
        self.use(Role.MANAGER, project=self.proj_b)
        listed = {row["id"] for row in self.client.get("/api/v1/project-grants/").json()["results"]}
        self.assertEqual(listed, {str(grant.id)})
        self.assertEqual(self.client.delete(f"/api/v1/project-grants/{grant.id}/").status_code, 404)
        self.assertEqual(self.client.delete(f"/api/v1/project-grants/{hidden.id}/").status_code, 404)
        self.assertEqual(ProjectGrant.objects.count(), 2)

    def test_tenant_wide_manager_with_project_header_keeps_full_grant_control(self):
        self.use(Role.MANAGER, header_project=self.proj_b)
        res = self.client.post("/api/v1/project-grants/", {
            "project": str(self.proj_a.id), "granted_to_project": str(self.proj_b.id),
        }, format="json")
        self.assertEqual(res.status_code, 201, res.content)

    # Projects and project configuration ---------------------------------
    def test_restricted_key_cannot_edit_or_delete_another_project(self):
        self.use(Role.ADMIN, project=self.proj_b)
        res = self.client.patch(f"/api/v1/projects/{self.proj_a.id}/", {"name": "Taken"}, format="json")
        self.assertEqual(res.status_code, 403, res.content)
        self.assertEqual(self.client.delete(f"/api/v1/projects/{self.proj_a.id}/").status_code, 403)
        self.proj_a.refresh_from_db()
        self.assertEqual(self.proj_a.name, "A")
        res = self.client.patch(f"/api/v1/projects/{self.proj_b.id}/", {"name": "Mine"}, format="json")
        self.assertEqual(res.status_code, 200, res.content)

    def test_restricted_key_cannot_read_or_write_another_projects_config(self):
        ProjectConfig.objects.create(project=self.proj_a, tenant_id=self.tenant.tenant_id, revision_no=1,
                                     goals={"secret": "goal"}, notes="")
        self.use(Role.MANAGER, project=self.proj_b)
        self.assertEqual(self.client.get("/api/v1/project-configs/").json()["results"], [])
        res = self.client.post("/api/v1/project-configs/", {
            "project": str(self.proj_a.id), "goals": {"hijacked": True}, "notes": "",
        }, format="json")
        self.assertEqual(res.status_code, 403, res.content)
        self.assertEqual(ProjectConfig.objects.filter(project=self.proj_a).count(), 1)

    # Workers ---------------------------------------------------------------
    def test_restricted_admin_cannot_act_as_a_worker(self):
        self.use(Role.ADMIN, project=self.proj_b)
        res = self.client.post("/api/v1/workers/register/", {"worker_name": "w", "pool": "p"}, format="json")
        self.assertEqual(res.status_code, 403, res.content)
        res = self.client.post("/api/v1/workers/claim/", {"worker_id": 1, "pool": "p"}, format="json")
        self.assertEqual(res.status_code, 403, res.content)
        res = self.client.post("/api/v1/workers/artifact-grants/", {
            "worker_id": 1, "attempt_id": "00000000-0000-0000-0000-000000000001",
            "artifact_id": str(self.artifact_a.artifact_id),
        }, format="json")
        self.assertEqual(res.status_code, 403, res.content)
        self.assertFalse(self.client.get("/api/v1/workers/setup/").json()["can_administer"])

    def test_tenant_wide_admin_with_project_header_can_still_register_workers(self):
        self.use(Role.ADMIN, header_project=self.proj_b)
        res = self.client.post("/api/v1/workers/register/", {"worker_name": "w", "pool": "p"}, format="json")
        self.assertEqual(res.status_code, 201, res.content)

    # Artifacts and datasets ---------------------------------------------
    def test_restricted_engineer_cannot_move_artifacts_or_datasets_into_another_project(self):
        own = Artifact.objects.create(
            tenant_id=self.tenant.tenant_id, project=self.proj_b, storage_location_id="loc",
            object_key="b", sha256="b" * 64, byte_size=1, media_type="application/octet-stream",
            state=Artifact.State.COMMITTED,
        )
        dataset = Dataset.objects.create(tenant_id=self.tenant.tenant_id, project=self.proj_b, name="d")
        self.use(Role.ENGINEER, project=self.proj_b)
        res = self.client.patch(f"/api/v1/artifacts/{own.artifact_id}/", {"project": str(self.proj_a.id)}, format="json")
        self.assertEqual(res.status_code, 400, res.content)
        res = self.client.patch(f"/api/v1/datasets/{dataset.dataset_id}/", {"project": str(self.proj_a.id)}, format="json")
        self.assertEqual(res.status_code, 400, res.content)
        own.refresh_from_db()
        dataset.refresh_from_db()
        self.assertEqual(own.project_id, self.proj_b.id)
        self.assertEqual(dataset.project_id, self.proj_b.id)
