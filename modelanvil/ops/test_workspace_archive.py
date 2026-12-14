"""Round-trip, secret-exclusion, and corruption tests for portable workspace archives (#299)."""

import io
import json
import tarfile
import tempfile
import uuid
from pathlib import Path

from django.test import TestCase

from modelanvil.annotation.campaign_engine import CampaignEngine
from modelanvil.annotation.models import (
    AnnotationRecord,
    AnnotationTask,
    CampaignBatch,
    CumulativeSnapshot,
    LabelingCampaign,
    LabelSchema,
)
from modelanvil.ops.workspace_archive import (
    WorkspaceArchiveError,
    export_workspace_archive,
    import_workspace_archive,
    verify_workspace_restore,
)


class PortableWorkspaceArchiveTests(TestCase):
    def _seed_synthetic_workspace(self) -> uuid.UUID:
        tenant_id = uuid.uuid4()
        schema = LabelSchema.objects.create(
            tenant_id=tenant_id,
            name="Portable Sentiment",
            kind=LabelSchema.Kind.CLASSIFICATION,
            classes=["positive", "negative"],
        )
        engine = CampaignEngine()
        campaign = engine.create_campaign(
            tenant_id=tenant_id,
            name="Portable Campaign",
            label_schema=schema,
            seed_mode=LabelingCampaign.SeedMode.MANUAL,
        )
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
            tmp_path = Path(tmp)
            src_storage = tmp_path / "src_storage"
            src_storage.mkdir()
            (src_storage / "snapshot.txt").write_text("artifact-payload-v1", encoding="utf-8")

            archive_path = tmp_path / "workspace.tar.gz"
            manifest = export_workspace_archive(archive_path, storage_dir=src_storage)
            self.assertEqual(manifest["schema_version"], 1)
            self.assertIn("annotation.labelingcampaign", manifest["entity_counts"])
            self.assertEqual(len(manifest["files"]), 1)
            self.assertIn("api_key", manifest["exclusions"]["fields"])

            # Wipe DB tables to simulate a fresh install
            CumulativeSnapshot.objects.all().delete()
            AnnotationRecord.objects.all().delete()
            AnnotationTask.objects.all().delete()
            CampaignBatch.objects.all().delete()
            LabelingCampaign.objects.all().delete()
            LabelSchema.objects.all().delete()
            self.assertEqual(LabelingCampaign.objects.count(), 0)

            dst_storage = tmp_path / "dst_storage"
            import_workspace_archive(archive_path, storage_dir=dst_storage)
            verification = verify_workspace_restore(archive_path, storage_dir=dst_storage)
            self.assertTrue(verification["ok"])
            self.assertEqual(verification["verified_files"], 1)

            # Verify campaign and provenance states survived intact
            restored = LabelingCampaign.objects.get(campaign_id=campaign_id)
            self.assertEqual(restored.name, "Portable Campaign")
            decisions = set(AnnotationRecord.objects.values_list("decision", flat=True))
            self.assertEqual(
                decisions,
                {AnnotationRecord.Decision.ACCEPTED_WITHOUT_EDIT, AnnotationRecord.Decision.CORRECTED},
            )
            self.assertTrue(AnnotationRecord.objects.filter(is_adjudication=True).exists())
            self.assertEqual((dst_storage / "snapshot.txt").read_text(encoding="utf-8"), "artifact-payload-v1")

    def test_newer_schema_version_and_corrupt_archive_fail_before_any_write(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # 1. Corrupt archive
            corrupt = tmp_path / "corrupt.tar.gz"
            corrupt.write_bytes(b"not-a-valid-gzip-archive")
            with self.assertRaises(WorkspaceArchiveError):
                import_workspace_archive(corrupt)
            self.assertEqual(LabelingCampaign.objects.count(), 0)

            # 2. Newer schema version archive
            future = tmp_path / "future.tar.gz"
            records = b"[]"
            manifest = json.dumps({"schema_version": 999, "records_sha256": "0" * 64, "files": []}).encode("utf-8")
            with tarfile.open(future, "w:gz") as tar:
                for name, data in [("manifest.json", manifest), ("records.json", records)]:
                    info = tarfile.TarInfo(name=name)
                    info.size = len(data)
                    tar.addfile(info, io.BytesIO(data))
            with self.assertRaises(WorkspaceArchiveError):
                import_workspace_archive(future)
            self.assertEqual(LabelingCampaign.objects.count(), 0)
