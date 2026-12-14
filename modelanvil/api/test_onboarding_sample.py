"""APIClient integration coverage for bundled sample onboarding."""

import tempfile
import time

from django.conf import settings
from django.test import TestCase, override_settings
from rest_framework.test import APIClient

from modelanvil.annotation.models import AnnotationTask, LabelingCampaign
from modelanvil.annotation.onboarding_sample import SAMPLE_CLASSIFICATION_ITEMS, SAMPLE_PROVENANCE
from modelanvil.identity.models import ApiKey, Project, Role, Team, Tenant, generate_api_key


class OnboardingSampleApiTests(TestCase):
    url = "/api/v1/labeling-campaigns/sample/"

    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        override = override_settings(
            MODELANVIL={
                **settings.MODELANVIL,
                "artifact_backend": "filesystem",
                "artifact_root": root.name,
            }
        )
        override.enable()
        self.addCleanup(override.disable)

        self.tenant = Tenant.objects.create(slug="sample-api", name="Sample API")
        self.team = Team.objects.create(tenant_id=self.tenant.pk, name="Review", slug="review")
        self.first = Project.objects.create(
            tenant_id=self.tenant.pk, team=self.team, name="First", slug="first"
        )
        self.second = Project.objects.create(
            tenant_id=self.tenant.pk, team=self.team, name="Second", slug="second"
        )
        self.client = self.auth_client()

    def auth_client(self, role=Role.ADMIN):
        secret, hashed = generate_api_key()
        ApiKey.objects.create(tenant=self.tenant, name="sample-test", role=role, secret_hash=hashed)
        client = APIClient()
        client.credentials(HTTP_AUTHORIZATION=f"Bearer {secret}")
        return client

    def create_sample(self, project):
        return self.client.post(
            self.url, {}, format="json", HTTP_X_PROJECT_ID=str(project.pk)
        )

    def test_sample_creation_returns_201_then_200_for_the_same_campaign(self):
        created = self.create_sample(self.first)
        self.assertEqual(created.status_code, 201, created.data)
        self.assertEqual(created.data["configuration"]["provenance"], SAMPLE_PROVENANCE)

        repeated = self.create_sample(self.first)
        self.assertEqual(repeated.status_code, 200, repeated.data)
        self.assertEqual(repeated.data["campaign_id"], created.data["campaign_id"])
        self.assertEqual(LabelingCampaign.objects.count(), 1)
        self.assertEqual(AnnotationTask.objects.count(), len(SAMPLE_CLASSIFICATION_ITEMS))
        campaign = LabelingCampaign.objects.get(campaign_id=created.data["campaign_id"])
        self.assertEqual(campaign.project_id, self.first.pk)
        self.assertEqual(campaign.batches.count(), 1)

    def test_sample_creation_is_isolated_between_projects(self):
        first = self.create_sample(self.first)
        second = self.create_sample(self.second)
        self.assertEqual(first.status_code, 201, first.data)
        self.assertEqual(second.status_code, 201, second.data)
        self.assertNotEqual(first.data["campaign_id"], second.data["campaign_id"])
        self.assertNotEqual(first.data["name"], second.data["name"])
        self.assertEqual(LabelingCampaign.objects.count(), 2)

        first_list = self.client.get(
            "/api/v1/labeling-campaigns/", HTTP_X_PROJECT_ID=str(self.first.pk)
        )
        second_list = self.client.get(
            "/api/v1/labeling-campaigns/", HTTP_X_PROJECT_ID=str(self.second.pk)
        )
        self.assertEqual(first_list.status_code, 200, first_list.data)
        self.assertEqual(second_list.status_code, 200, second_list.data)
        self.assertEqual(
            [row["campaign_id"] for row in first_list.data["results"]],
            [first.data["campaign_id"]],
        )
        self.assertEqual(
            [row["campaign_id"] for row in second_list.data["results"]],
            [second.data["campaign_id"]],
        )
        self.assertEqual(
            self.client.get(
                f'/api/v1/labeling-campaigns/{first.data["campaign_id"]}/',
                HTTP_X_PROJECT_ID=str(self.second.pk),
            ).status_code,
            404,
        )
        self.assertEqual(
            self.client.get(
                f'/api/v1/labeling-campaigns/{second.data["campaign_id"]}/',
                HTTP_X_PROJECT_ID=str(self.first.pk),
            ).status_code,
            404,
        )

    def test_viewer_cannot_create_the_sample(self):
        viewer = self.auth_client(Role.VIEWER)
        response = viewer.post(
            self.url, {}, format="json", HTTP_X_PROJECT_ID=str(self.first.pk)
        )
        self.assertEqual(response.status_code, 403, response.content)
        self.assertEqual(LabelingCampaign.objects.count(), 0)
        self.assertEqual(AnnotationTask.objects.count(), 0)

    def test_completed_sample_retry_and_close_publish_export(self):
        started = time.perf_counter()
        created = self.create_sample(self.first)
        self.assertEqual(created.status_code, 201, created.data)
        campaign_id = created.data["campaign_id"]
        batch_id = created.data["batches"][0]["batch_id"]

        tasks = self.client.get(
            f"/api/v1/labeling-batches/{batch_id}/tasks/",
            HTTP_X_PROJECT_ID=str(self.first.pk),
        )
        self.assertEqual(tasks.status_code, 200, tasks.data)
        self.assertEqual(len(tasks.data["results"]), len(SAMPLE_CLASSIFICATION_ITEMS))
        for task in tasks.data["results"]:
            reviewed = self.client.post(
                f'/api/v1/annotation-tasks/{task["task_id"]}/review/',
                {
                    "decision": "corrected",
                    "human_label": {"label": "billing"},
                    "expected_revision": 1,
                },
                format="json",
                HTTP_X_PROJECT_ID=str(self.first.pk),
            )
            self.assertEqual(reviewed.status_code, 201, reviewed.data)

        closed = self.client.post(
            f"/api/v1/labeling-batches/{batch_id}/close/",
            {},
            format="json",
            HTTP_X_PROJECT_ID=str(self.first.pk),
        )
        self.assertEqual(closed.status_code, 200, closed.data)
        self.assertEqual(closed.data["item_count"], len(SAMPLE_CLASSIFICATION_ITEMS))
        self.assertIsNotNone(closed.data["dataset_revision_id"])

        inspection = self.client.get(
            f'/api/v1/dataset-revisions/{closed.data["dataset_revision_id"]}/inspect/',
            HTTP_X_PROJECT_ID=str(self.first.pk),
        )
        self.assertEqual(inspection.status_code, 200, inspection.data)
        self.assertEqual(len(inspection.data["rows"]), len(SAMPLE_CLASSIFICATION_ITEMS))

        exported = self.client.get(
            f'/api/v1/annotation-snapshots/{closed.data["snapshot_id"]}/export/',
            HTTP_X_PROJECT_ID=str(self.first.pk),
        )
        self.assertEqual(exported.status_code, 200, exported.data)
        self.assertEqual(exported.data["manifest_digest"], closed.data["manifest_digest"])
        self.assertEqual(len(exported.data["items"]), len(SAMPLE_CLASSIFICATION_ITEMS))
        time_to_first_export = time.perf_counter() - started

        campaign = self.client.get(
            f"/api/v1/labeling-campaigns/{campaign_id}/",
            HTTP_X_PROJECT_ID=str(self.first.pk),
        )
        self.assertEqual(campaign.status_code, 200, campaign.data)
        self.assertEqual(campaign.data["status"], "completed")

        repeated = self.create_sample(self.first)
        self.assertEqual(repeated.status_code, 200, repeated.data)
        self.assertEqual(repeated.data["campaign_id"], campaign_id)
        self.assertEqual(len(repeated.data["batches"]), 1)
        self.assertEqual(len(repeated.data["snapshots"]), 1)
        self.assertEqual(LabelingCampaign.objects.count(), 1)
        self.assertEqual(AnnotationTask.objects.count(), len(SAMPLE_CLASSIFICATION_ITEMS))
        print(f"sample time-to-first-export: {time_to_first_export:.3f}s")
