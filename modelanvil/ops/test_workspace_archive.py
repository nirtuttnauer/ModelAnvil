"""Regression coverage for portable workspace archives (#299, #308)."""

from __future__ import annotations

import hashlib
import io
import json
import os
import tarfile
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from django.conf import settings
from django.core.management import call_command
from django.test import TestCase, TransactionTestCase, override_settings
from rest_framework.test import APIClient

from modelanvil.core.test_runner import emptying_allowed
from modelanvil.annotation.campaign_engine import CampaignEngine
from modelanvil.annotation.models import (
    AnnotationRecord,
    CampaignBatch,
    CumulativeSnapshot,
    LabelingCampaign,
    LabelSchema,
)
from modelanvil.artifacts.models import Artifact, DatasetRevision
from modelanvil.identity.models import (
    ApiKey,
    Project,
    Role,
    Team,
    Tenant,
    generate_api_key,
)
from modelanvil.jobs.models import WorkerPool
from modelanvil.ops.workspace_archive import (
    SCHEMA_VERSION,
    WorkspaceArchiveError,
    _safe_tar_member_name,
    export_workspace_archive,
    import_workspace_archive,
    validate_workspace_archive,
    verify_workspace_restore,
)
from modelanvil.runners.models import (
    HubCredential,
    Model,
    ModelDeployment,
    ModelVersion,
    SelfImprovementPolicy,
    TokenizerVersion,
    TrainingRun,
)

PLANTED_HUB_TOKEN = "hf_anvil308_planted_hub_token"
PLANTED_SEALED_KEY = "anvil308-planted-sealed-key"
PLANTED_NESTED_KEY = "anvil308-planted-nested-key"
PLANTED_AUTH_HEADER = "anvil308-planted-authorization"
PLANTED_ARTIFACT_SECRET = "anvil308-planted-artifact-secret"
OUTSIDE_SENTINEL = b"outside-sentinel-anvil308"


def _write_raw_archive(path: Path, members: list[tuple[str, bytes]]) -> None:
    with tarfile.open(path, "w:gz") as tar:
        for name, data in members:
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))


def _manifest_for(records: list[dict], files: list[dict] | None = None) -> dict:
    counts: dict[str, int] = {}
    for record in records:
        counts[record["model"]] = counts.get(record["model"], 0) + 1
    records_bytes = json.dumps(records).encode("utf-8")
    return {
        "schema_version": SCHEMA_VERSION,
        "created_at": "2026-12-14T00:00:00+00:00",
        "app_labels": ["annotation"],
        "entity_counts": counts,
        "records_sha256": hashlib.sha256(records_bytes).hexdigest(),
        "files": files or [],
        "exclusions": {"models": ["apikey"], "fields": ["api_key"]},
    }


def _write_archive(
    path: Path,
    records: list[dict] | None = None,
    *,
    files: dict[str, bytes] | None = None,
    manifest_changes: dict | None = None,
) -> None:
    records = records or []
    files = files or {}
    records_bytes = json.dumps(records).encode("utf-8")
    file_entries = [
        {
            "path": rel,
            "size": len(blob),
            "sha256": hashlib.sha256(blob).hexdigest(),
        }
        for rel, blob in sorted(files.items())
    ]
    manifest = _manifest_for(records, file_entries)
    manifest.update(manifest_changes or {})
    members = [
        ("manifest.json", json.dumps(manifest).encode("utf-8")),
        ("records.json", records_bytes),
        *[(f"storage/{rel}", blob) for rel, blob in sorted(files.items())],
    ]
    _write_raw_archive(path, members)


def _read_member(path: Path, name: str) -> bytes:
    with tarfile.open(path, "r:gz") as tar:
        extracted = tar.extractfile(name)
        assert extracted is not None
        return extracted.read()


def _wipe_workspace() -> None:
    """Delete the safe export closure in dependency order for a fresh-install test."""
    labels = [
        "annotation.AnnotationRecord",
        "annotation.AnnotationTask",
        "annotation.CumulativeSnapshot",
        "annotation.CampaignBatch",
        "annotation.ApplicationFeedback",
        "annotation.LabelingCampaign",
        "annotation.ApplicationFeedbackPolicy",
        "annotation.LabelSchema",
        "annotation.RubricRevision",
        "runners.TrainingCheckpoint",
        "runners.TrainingRun",
        "runners.EvaluationRun",
        "runners.EvaluationSuiteVersion",
        "runners.EvaluationSuite",
        "runners.ModelVersion",
        "runners.ProcessorVersion",
        "runners.TokenizerVersion",
        "runners.Model",
        "artifacts.DatasetRevision",
        "artifacts.Dataset",
        "artifacts.Artifact",
        "identity.Project",
        "identity.Team",
        "identity.Tenant",
    ]
    for label in labels:
        model = __import__("django.apps", fromlist=["apps"]).apps.get_model(label)
        getattr(model, "all_objects", model.objects).all().delete()


class PortableWorkspaceArchiveTests(TestCase):
    def _seed_synthetic_workspace(self) -> uuid.UUID:
        tenant = Tenant.objects.create(slug="portable", name="Portable")
        team = Team.objects.create(tenant_id=tenant.pk, slug="team", name="Team")
        project = Project.objects.create(
            tenant_id=tenant.pk, team=team, slug="project", name="Project",
        )
        schema = LabelSchema.objects.create(
            tenant_id=tenant.pk,
            name="Portable Sentiment",
            kind=LabelSchema.Kind.CLASSIFICATION,
            classes=["positive", "negative"],
        )
        engine = CampaignEngine()
        campaign = engine.create_campaign(
            tenant_id=tenant.pk,
            name="Portable Campaign",
            label_schema=schema,
            seed_mode=LabelingCampaign.SeedMode.MANUAL,
        )
        campaign.project = project
        campaign.save(update_fields=["project", "updated_at"])
        batch = engine.start_batch(
            campaign,
            [
                {"id": "s-1", "text": "Fast local inference."},
                {"id": "s-2", "text": "OOM on large batch."},
            ],
        )
        tasks = list(batch.tasks.order_by("sample_ref"))
        engine.submit_review(
            task=tasks[0],
            reviewer_id="rev-1",
            human_label={"label": "positive"},
            decision=AnnotationRecord.Decision.ACCEPTED_WITHOUT_EDIT,
        )
        rec2 = engine.submit_review(
            task=tasks[1],
            reviewer_id="rev-2",
            human_label={"label": "negative"},
            decision=AnnotationRecord.Decision.CORRECTED,
        )
        AnnotationRecord.objects.filter(pk=rec2.pk).update(is_adjudication=True)
        engine.close_batch(batch)
        return campaign.campaign_id

    def test_round_trip_export_wipe_import_and_verify_preserves_provenance(self):
        campaign_id = self._seed_synthetic_workspace()

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp).resolve()
            src_storage = tmp_path / "src_storage"
            src_storage.mkdir()
            (src_storage / "snapshot.txt").write_text("artifact-payload-v1", encoding="utf-8")

            archive_path = tmp_path / "workspace.tar.gz"
            manifest = export_workspace_archive(archive_path, storage_dir=src_storage)
            self.assertEqual(manifest["schema_version"], SCHEMA_VERSION)
            self.assertIn("annotation.labelingcampaign", manifest["entity_counts"])
            self.assertIn("identity.tenant", manifest["entity_counts"])
            self.assertIn("identity.team", manifest["entity_counts"])
            self.assertIn("identity.project", manifest["entity_counts"])
            self.assertEqual(len(manifest["files"]), 1)
            self.assertIn("api_key", manifest["exclusions"]["fields"])
            self.assertIn("hubcredential", manifest["exclusions"]["models"])
            self.assertIn("selfimprovementpolicy", manifest["exclusions"]["models"])

            _wipe_workspace()
            self.assertEqual(LabelingCampaign.objects.count(), 0)
            self.assertEqual(Tenant.objects.count(), 0)

            dst_storage = tmp_path / "dst_storage"
            import_workspace_archive(archive_path, storage_dir=dst_storage)
            verification = verify_workspace_restore(archive_path, storage_dir=dst_storage)
            self.assertTrue(verification["ok"])
            self.assertEqual(verification["verified_files"], 1)

            restored = LabelingCampaign.objects.get(campaign_id=campaign_id)
            self.assertEqual(restored.name, "Portable Campaign")
            self.assertIsNotNone(restored.project_id)
            decisions = set(AnnotationRecord.objects.values_list("decision", flat=True))
            self.assertEqual(
                decisions,
                {AnnotationRecord.Decision.ACCEPTED_WITHOUT_EDIT, AnnotationRecord.Decision.CORRECTED},
            )
            self.assertTrue(AnnotationRecord.objects.filter(is_adjudication=True).exists())
            self.assertEqual((dst_storage / "snapshot.txt").read_text(encoding="utf-8"), "artifact-payload-v1")

    def test_newer_schema_version_and_corrupt_archive_fail_before_any_write(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp).resolve()
            corrupt = tmp_path / "corrupt.tar.gz"
            corrupt.write_bytes(b"not-a-valid-gzip-archive")
            with self.assertRaises(WorkspaceArchiveError):
                import_workspace_archive(corrupt)
            self.assertEqual(LabelingCampaign.objects.count(), 0)

            future = tmp_path / "future.tar.gz"
            _write_archive(future, manifest_changes={"schema_version": 999})
            with self.assertRaises(WorkspaceArchiveError):
                import_workspace_archive(future)
            self.assertEqual(LabelingCampaign.objects.count(), 0)


class ArchivePathAndAtomicityTests(TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.tenant = Tenant.objects.create(slug="paths", name="Paths")

    def test_archive_member_paths_are_rejected_without_rewriting(self):
        unsafe = [
            "../escape",
            "storage/../../escape",
            "/absolute",
            "C:\\absolute",
            "\\\\server\\share",
            "storage//file",
            "./manifest.json",
            "storage/./file",
            "storage/",
        ]
        for name in unsafe:
            with self.subTest(name=name), self.assertRaises(WorkspaceArchiveError):
                _safe_tar_member_name(name)
        self.assertEqual(_safe_tar_member_name("storage/nested/file.bin"), "storage/nested/file.bin")

    def test_export_rejects_symlink_storage_files_and_output_parents(self):
        storage = self.root / "storage"
        storage.mkdir()
        outside = self.root / "outside.bin"
        outside.write_bytes(OUTSIDE_SENTINEL)
        (storage / "linked.bin").symlink_to(outside)
        with self.assertRaisesRegex(WorkspaceArchiveError, "symlink"):
            export_workspace_archive(self.root / "archive.tar.gz", storage_dir=storage)
        self.assertFalse((self.root / "archive.tar.gz").exists())

        real_parent = self.root / "real-parent"
        real_parent.mkdir()
        linked_parent = self.root / "linked-parent"
        linked_parent.symlink_to(real_parent, target_is_directory=True)
        with self.assertRaisesRegex(WorkspaceArchiveError, "symlink"):
            export_workspace_archive(linked_parent / "archive.tar.gz")
        self.assertFalse((real_parent / "archive.tar.gz").exists())
        self.assertEqual(outside.read_bytes(), OUTSIDE_SENTINEL)

    def test_import_rejects_symlink_destination_root_and_components(self):
        archive = self.root / "archive.tar.gz"
        _write_archive(archive, files={"linked/evil.bin": b"evil"})

        outside = self.root / "outside"
        outside.mkdir()
        linked_root = self.root / "linked-root"
        linked_root.symlink_to(outside, target_is_directory=True)
        with self.assertRaisesRegex(WorkspaceArchiveError, "symlink"):
            import_workspace_archive(archive, storage_dir=linked_root)
        self.assertFalse((outside / "linked" / "evil.bin").exists())

        destination = self.root / "destination"
        destination.mkdir()
        (destination / "linked").symlink_to(outside, target_is_directory=True)
        with self.assertRaisesRegex(WorkspaceArchiveError, "symlink"):
            import_workspace_archive(archive, storage_dir=destination)
        self.assertFalse((outside / "evil.bin").exists())
        self.assertEqual(list(self.root.glob(".destination.restore-*")), [])

    def test_traversal_member_is_rejected_before_any_write(self):
        archive = self.root / "traversal.tar.gz"
        manifest = _manifest_for([])
        _write_raw_archive(archive, [
            ("manifest.json", json.dumps(manifest).encode("utf-8")),
            ("records.json", b"[]"),
            ("../escaped.bin", OUTSIDE_SENTINEL),
        ])
        with self.assertRaisesRegex(WorkspaceArchiveError, "Unsafe archive member"):
            import_workspace_archive(archive, storage_dir=self.root / "destination")
        self.assertFalse((self.root / "escaped.bin").exists())

    def test_export_failure_does_not_replace_a_prior_archive(self):
        archive = self.root / "workspace.tar.gz"
        archive.write_bytes(b"prior-archive")
        with patch(
            "modelanvil.ops.workspace_archive.tarfile.open",
            side_effect=OSError("simulated disk full"),
        ), self.assertRaises(WorkspaceArchiveError):
            export_workspace_archive(archive)
        self.assertEqual(archive.read_bytes(), b"prior-archive")
        self.assertEqual(list(self.root.glob(".workspace.tar.gz.*.tmp")), [])

    def test_storage_failure_rolls_back_database_and_restores_previous_artifact(self):
        schema = LabelSchema.objects.create(
            tenant_id=self.tenant.pk,
            name="Labels",
            kind=LabelSchema.Kind.CLASSIFICATION,
            classes=["yes", "no"],
        )
        campaign = CampaignEngine().create_campaign(
            tenant_id=self.tenant.pk,
            name="Campaign",
            label_schema=schema,
            seed_mode=LabelingCampaign.SeedMode.MANUAL,
        )
        source = self.root / "source"
        source.mkdir()
        (source / "snapshot.txt").write_bytes(b"new-artifact")
        archive = self.root / "workspace.tar.gz"
        export_workspace_archive(archive, storage_dir=source)

        _wipe_workspace()
        destination = self.root / "destination"
        destination.mkdir()
        target = destination / "snapshot.txt"
        target.write_bytes(b"previous-artifact")
        real_replace = os.replace

        def fail_new_artifact(src, dst):
            if Path(dst) == target and ".restore-" in str(src) and f"{os.sep}files{os.sep}" in str(src):
                raise OSError("simulated artifact commit failure")
            return real_replace(src, dst)

        with patch(
            "modelanvil.ops.workspace_archive.os.replace",
            side_effect=fail_new_artifact,
        ), self.assertRaises(WorkspaceArchiveError):
            import_workspace_archive(archive, storage_dir=destination)

        self.assertEqual(LabelingCampaign.all_objects.count(), 0)
        self.assertEqual(LabelSchema.all_objects.count(), 0)
        self.assertEqual(Tenant.objects.count(), 0)
        self.assertEqual(target.read_bytes(), b"previous-artifact")
        self.assertEqual(list(self.root.glob(".destination.restore-*")), [])
        self.assertTrue(LabelSchema.all_objects.count() == 0)
        self.assertTrue(campaign.pk is not None)


class ManifestAndVerificationTests(TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.tenant = Tenant.objects.create(slug="verify", name="Verify")
        self.schema = LabelSchema.objects.create(
            tenant_id=self.tenant.pk,
            name="Labels",
            kind=LabelSchema.Kind.CLASSIFICATION,
            classes=["yes", "no"],
        )
        self.campaign = CampaignEngine().create_campaign(
            tenant_id=self.tenant.pk,
            name="Campaign",
            label_schema=self.schema,
            seed_mode=LabelingCampaign.SeedMode.MANUAL,
        )

    def test_malformed_manifests_records_and_truncation_are_workspace_errors(self):
        cases: list[tuple[str, list[tuple[str, bytes]]]] = []
        manifest_list = json.dumps([]).encode("utf-8")
        cases.append(("manifest-list", [
            ("manifest.json", manifest_list), ("records.json", b"[]"),
        ]))
        missing_files = _manifest_for([])
        missing_files.pop("files")
        cases.append(("missing-files", [
            ("manifest.json", json.dumps(missing_files).encode("utf-8")),
            ("records.json", b"[]"),
        ]))
        bad_file = _manifest_for([], [{"path": "../escape", "size": 0, "sha256": "0" * 64}])
        cases.append(("bad-file", [
            ("manifest.json", json.dumps(bad_file).encode("utf-8")),
            ("records.json", b"[]"),
        ]))
        bad_records = _manifest_for({})
        cases.append(("records-object", [
            ("manifest.json", json.dumps(bad_records).encode("utf-8")),
            ("records.json", b"{}"),
        ]))
        credential_record = [{
            "model": "identity.apikey",
            "pk": str(uuid.uuid4()),
            "fields": {"tenant": str(self.tenant.pk), "secret_hash": "planted"},
        }]
        credential_manifest = _manifest_for(credential_record)
        cases.append(("credential-model", [
            ("manifest.json", json.dumps(credential_manifest).encode("utf-8")),
            ("records.json", json.dumps(credential_record).encode("utf-8")),
        ]))

        for name, members in cases:
            with self.subTest(name=name):
                archive = self.root / f"{name}.tar.gz"
                _write_raw_archive(archive, members)
                with self.assertRaises(WorkspaceArchiveError):
                    validate_workspace_archive(archive)

        duplicate = self.root / "duplicate.tar.gz"
        _write_raw_archive(duplicate, [
            ("manifest.json", json.dumps(_manifest_for([])).encode("utf-8")),
            ("manifest.json", json.dumps(_manifest_for([])).encode("utf-8")),
            ("records.json", b"[]"),
        ])
        with self.assertRaisesRegex(WorkspaceArchiveError, "Duplicate archive member"):
            validate_workspace_archive(duplicate)

        valid = self.root / "valid.tar.gz"
        _write_archive(valid)
        truncated = self.root / "truncated.tar.gz"
        truncated.write_bytes(valid.read_bytes()[: max(1, valid.stat().st_size // 2)])
        with self.assertRaises(WorkspaceArchiveError):
            validate_workspace_archive(truncated)

    def test_a_time_in_the_first_millisecond_of_a_second_restores(self):
        # Archives keep milliseconds: this is written as 10:00:05.000Z and read back as 10:00:05Z.
        moment = datetime(2026, 12, 27, 10, 0, 5, 123, tzinfo=timezone.utc)
        LabelingCampaign.all_objects.update(created_at=moment)
        archive = self.root / "workspace.tar.gz"
        export_workspace_archive(archive)
        self.assertIn("10:00:05.000Z", _read_member(archive, "records.json").decode("utf-8"))
        _wipe_workspace()
        import_workspace_archive(archive)
        self.assertTrue(verify_workspace_restore(archive)["ok"])
        self.assertEqual(LabelingCampaign.all_objects.get().created_at, moment.replace(microsecond=0))
        # A time that really changed is still refused.
        LabelingCampaign.all_objects.update(created_at=moment.replace(second=6))
        with self.assertRaisesRegex(WorkspaceArchiveError, "content digest mismatch"):
            verify_workspace_restore(archive)

    def test_restore_verification_rejects_extra_primary_keys(self):
        archive = self.root / "workspace.tar.gz"
        export_workspace_archive(archive)
        _wipe_workspace()
        import_workspace_archive(archive)
        tenant = Tenant.objects.get()
        LabelSchema.all_objects.create(
            tenant_id=tenant.pk,
            name="Unexpected extra schema",
            kind=LabelSchema.Kind.CLASSIFICATION,
            classes=["extra"],
        )
        with self.assertRaisesRegex(WorkspaceArchiveError, "unexpected pks"):
            verify_workspace_restore(archive)

    def test_restore_verification_rejects_content_changes_with_same_primary_keys(self):
        archive = self.root / "workspace.tar.gz"
        export_workspace_archive(archive)
        _wipe_workspace()
        import_workspace_archive(archive)
        campaign = LabelingCampaign.all_objects.get()
        campaign.name = "Changed after restore"
        campaign.save(update_fields=["name", "updated_at"])
        with self.assertRaisesRegex(WorkspaceArchiveError, "content digest mismatch"):
            verify_workspace_restore(archive)


class ApiPublishedSnapshotArchiveTests(TransactionTestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.source_storage = self.root / "source-storage"
        override = override_settings(MODELANVIL={
            **settings.MODELANVIL,
            "artifact_backend": "filesystem",
            "artifact_root": str(self.source_storage),
        })
        override.enable()
        self.addCleanup(override.disable)
        self.tenant = Tenant.objects.create(slug="api-archive", name="API Archive")
        self.team = Team.objects.create(tenant_id=self.tenant.pk, slug="team", name="Team")
        self.project = Project.objects.create(
            tenant_id=self.tenant.pk, team=self.team, slug="project", name="Project",
        )
        self.api_secret, self.api_hash = generate_api_key()
        self.api_key = ApiKey.objects.create(
            tenant=self.tenant,
            project=self.project,
            name="archive-admin",
            role=Role.ADMIN,
            secret_hash=self.api_hash,
        )
        self.client = APIClient()
        self.client.credentials(HTTP_AUTHORIZATION=f"Bearer {self.api_secret}")

    def _published_snapshot(self) -> tuple[dict, dict, CumulativeSnapshot]:
        response = self.client.post("/api/v1/labeling-campaigns/", {
            "name": "API Campaign",
            "kind": "classification",
            "classes": ["positive", "negative"],
            "guidelines": "Review the text",
        }, format="json")
        self.assertEqual(response.status_code, 201, response.content)
        campaign = response.data
        response = self.client.post(
            f'/api/v1/labeling-campaigns/{campaign["campaign_id"]}/batches/',
            {"samples": [{"id": "one", "text": "Excellent"}]},
            format="json",
        )
        self.assertEqual(response.status_code, 201, response.content)
        batch = response.data
        tasks = self.client.get(
            f'/api/v1/labeling-batches/{batch["batch_id"]}/tasks/'
        ).data["results"]
        response = self.client.post(
            f'/api/v1/annotation-tasks/{tasks[0]["task_id"]}/review/',
            {
                "decision": "corrected",
                "human_label": {"label": "positive"},
                "expected_revision": 1,
            },
            format="json",
        )
        self.assertEqual(response.status_code, 201, response.content)
        response = self.client.post(
            f'/api/v1/labeling-batches/{batch["batch_id"]}/close/', {}, format="json",
        )
        self.assertEqual(response.status_code, 200, response.content)
        snapshot = CumulativeSnapshot.all_objects.get(snapshot_id=response.data["snapshot_id"])
        self.assertIsNotNone(snapshot.dataset_revision_id)
        self.assertEqual(snapshot.dataset_revision.state, DatasetRevision.State.PUBLISHED)
        return campaign, batch, snapshot

    def test_real_api_snapshot_dependency_closure_secret_scan_and_fresh_install_round_trip(self):
        campaign_data, batch_data, snapshot = self._published_snapshot()

        tokenizer = TokenizerVersion.all_objects.create(
            tenant_id=self.tenant.pk, project=self.project, name="tokenizer", revision_no=1,
        )
        model = Model.all_objects.create(
            tenant_id=self.tenant.pk, project=self.project, name="model",
        )
        version = ModelVersion.all_objects.create(
            tenant_id=self.tenant.pk,
            project=self.project,
            model=model,
            revision_no=1,
            architecture_ref="fixture",
            tokenizer=tokenizer,
        )
        campaign = LabelingCampaign.all_objects.get(campaign_id=campaign_data["campaign_id"])
        campaign.active_drafting_model = version
        campaign.configuration.update({
            "nested": {"api_key": PLANTED_NESTED_KEY},
            "items": [{"Authorization": PLANTED_AUTH_HEADER}],
            "note": f"Bearer {self.api_secret}",
        })
        campaign.save(update_fields=["active_drafting_model", "configuration", "updated_at"])
        CampaignBatch.all_objects.filter(batch_id=batch_data["batch_id"]).update(
            assigned_drafting_model=version,
        )

        pool = WorkerPool.all_objects.create(tenant_id=self.tenant.pk, name="external-pool")
        training_run = TrainingRun.all_objects.create(
            tenant_id=self.tenant.pk,
            project=self.project,
            recipe_type=TrainingRun.RecipeType.FULL_SFT,
            tokenizer_version=tokenizer,
            pool=pool,
        )
        snapshot.training_run = training_run
        snapshot.save(update_fields=["training_run", "updated_at"])

        HubCredential.all_objects.create(
            tenant_id=self.tenant.pk,
            project=self.project,
            token_ciphertext=PLANTED_HUB_TOKEN,
        )
        deployment = ModelDeployment.all_objects.create(
            tenant_id=self.tenant.pk,
            project=self.project,
            name="deployment",
            model_version=version,
        )
        SelfImprovementPolicy.all_objects.create(
            tenant_id=self.tenant.pk,
            project=self.project,
            deployment=deployment,
            api_key=self.api_key,
            sealed_key=PLANTED_SEALED_KEY,
        )
        artifact = snapshot.dataset_revision.manifest_artifact
        artifact.metadata = {"nested": {"client_secret": PLANTED_ARTIFACT_SECRET}}
        artifact.save(update_fields=["metadata", "updated_at"])

        archive = self.root / "workspace.tar.gz"
        manifest = export_workspace_archive(archive, storage_dir=self.source_storage)
        self.assertIn("identity.project", manifest["entity_counts"])
        self.assertIn("artifacts.datasetrevision", manifest["entity_counts"])
        self.assertIn("runners.modelversion", manifest["entity_counts"])
        self.assertIn("runners.trainingrun", manifest["entity_counts"])
        self.assertTrue(any(
            entry["target_model"] == "jobs.workerpool"
            for entry in manifest["remapped_references"]
        ))

        records_text = _read_member(archive, "records.json").decode("utf-8")
        for planted in [
            PLANTED_HUB_TOKEN,
            PLANTED_SEALED_KEY,
            PLANTED_NESTED_KEY,
            PLANTED_AUTH_HEADER,
            PLANTED_ARTIFACT_SECRET,
            self.api_secret,
            self.api_hash,
        ]:
            self.assertNotIn(planted, records_text)
        for excluded_model in [
            "identity.apikey",
            "runners.hubcredential",
            "runners.selfimprovementpolicy",
            "jobs.workerpool",
        ]:
            self.assertNotIn(f'"model": "{excluded_model}"', records_text)

        with emptying_allowed():
            call_command("flush", interactive=False, verbosity=0)
        self.assertEqual(Tenant.objects.count(), 0)
        self.assertEqual(CumulativeSnapshot.all_objects.count(), 0)

        destination = self.root / "destination-storage"
        import_workspace_archive(archive, storage_dir=destination)
        verification = verify_workspace_restore(archive, storage_dir=destination)
        self.assertTrue(verification["ok"])
        self.assertGreaterEqual(verification["verified_files"], 1)

        restored = CumulativeSnapshot.all_objects.get(snapshot_id=snapshot.snapshot_id)
        self.assertEqual(restored.dataset_revision.state, DatasetRevision.State.PUBLISHED)
        self.assertIsNone(
            TrainingRun.all_objects.get(run_id=training_run.run_id).pool_id
        )
        restored_artifact = Artifact.all_objects.get(artifact_id=artifact.artifact_id)
        restored_path = destination / str(self.tenant.pk) / restored_artifact.object_key
        self.assertEqual(
            hashlib.sha256(restored_path.read_bytes()).hexdigest(),
            restored_artifact.sha256,
        )

        secret, hashed = generate_api_key()
        ApiKey.objects.create(
            tenant_id=self.tenant.pk,
            project_id=self.project.pk,
            name="after-restore",
            role=Role.ADMIN,
            secret_hash=hashed,
        )
        client = APIClient()
        client.credentials(HTTP_AUTHORIZATION=f"Bearer {secret}")
        response = client.get(
            f"/api/v1/annotation-snapshots/{snapshot.snapshot_id}/export/",
            HTTP_X_PROJECT_ID=str(self.project.pk),
        )
        self.assertEqual(response.status_code, 200, response.content)
        self.assertEqual(response.data["items"][0]["sample_ref"], "one")

        with override_settings(MODELANVIL={
            **settings.MODELANVIL,
            "artifact_backend": "filesystem",
            "artifact_root": str(destination),
        }):
            inspected = client.get(
                f"/api/v1/dataset-revisions/{restored.dataset_revision.revision_id}/inspect/",
                HTTP_X_PROJECT_ID=str(self.project.pk),
            )
        self.assertEqual(inspected.status_code, 200, inspected.content)
        self.assertEqual(inspected.data["total"], 1)
        self.assertTrue(inspected.data["rows"][0]["blocks"][0]["text"].startswith("Excellent"))
