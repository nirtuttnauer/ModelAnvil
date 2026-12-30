"""Registered BPE tokenizers: stored artifacts, immutable version rows, integrity and API roles."""
import hashlib
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

from django.conf import settings
from django.test import TestCase, override_settings
from rest_framework.test import APIClient

from modelanvil.artifacts.models import Artifact
from modelanvil.core.models import AuditEvent
from modelanvil.core.tenancy import reset_context
from modelanvil.identity.models import ApiKey, Project, Role, Team, Tenant, generate_api_key
from modelanvil.runners.models import TokenizerVersion
from modelanvil.runners.training.frontier.tokenizer_bpe import load_tokenizer
from modelanvil.runners.training.frontier.tokenizer_registry import publish_bpe_tokenizer, read_registered_tokenizer

TEXT = (("the quick brown fox jumps over the lazy dog. " * 20 + "שלום עולם! café naïve 日本語テスト\n" * 5
         + "pack my box with five dozen liquor jugs.\n" * 10) * 2)


class RegistryTestBase(TestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        override = override_settings(MODELANVIL={**settings.MODELANVIL, "artifact_backend": "filesystem",
                                                 "artifact_root": self.temp.name})
        override.enable()
        self.addCleanup(override.disable)
        self.tenant = Tenant.objects.create(name="Tokenizer tests", slug="tokenizer-tests")
        self.team = Team.all_objects.create(tenant_id=self.tenant.pk, name="Team", slug="team")
        self.project = Project.all_objects.create(tenant_id=self.tenant.pk, team=self.team, name="One", slug="one")
        self.other = Project.all_objects.create(tenant_id=self.tenant.pk, team=self.team, name="Other", slug="other")

    def artifact_path(self, artifact):
        return Path(self.temp.name) / str(artifact.tenant_id) / str(artifact.object_key)


class TokenizerRegistryTests(RegistryTestBase):
    def test_publish_stores_artifact_and_creates_versioned_records(self):
        published = publish_bpe_tokenizer(TEXT, name="  Tiny BPE  ", tenant_id=self.tenant.pk,
                                          project_id=self.project.pk, vocab_size=300)
        version, artifact = published["tokenizer"], published["artifact"]
        self.assertEqual((version.name, version.revision_no, version.vocabulary_size), ("Tiny BPE", 1, 300))
        self.assertEqual(version.tenant_id, self.tenant.pk)
        self.assertEqual(version.project_id, self.project.pk)
        self.assertEqual(len(version.configuration_digest), 64)
        self.assertEqual(version.artifact_manifest_id, str(artifact.artifact_id))
        self.assertEqual(version.special_tokens["eos_token"], "<eos>")
        self.assertTrue(version.compatibility["stored_artifact"])
        self.assertTrue(version.compatibility["immutable_import"])
        self.assertEqual(version.compatibility["kind"], "bpe-v1")
        self.assertEqual(version.compatibility["artifact_sha256"], artifact.sha256)
        self.assertEqual(artifact.state, Artifact.State.COMMITTED)
        self.assertEqual(artifact.media_type, "application/json")
        self.assertEqual(artifact.metadata["kind"], "frontier_bpe_tokenizer")
        self.assertEqual(artifact.metadata["vocab_size"], 300)
        raw = self.artifact_path(artifact).read_bytes()
        self.assertEqual(len(raw), artifact.byte_size)
        self.assertEqual(hashlib.sha256(raw).hexdigest(), artifact.sha256)
        payload = json.loads(raw)
        stored = load_tokenizer(payload)
        self.assertEqual(stored.digest, version.configuration_digest)
        self.assertEqual(stored.vocab_size, version.vocabulary_size)
        self.assertEqual(stored.decode(stored.encode("hello שלום")), "hello שלום")
        same_payload, same_tokenizer, same_artifact = read_registered_tokenizer(version)
        self.assertEqual(same_payload, payload)
        self.assertEqual(same_tokenizer.digest, version.configuration_digest)
        self.assertEqual(same_artifact.artifact_id, artifact.artifact_id)
        second = publish_bpe_tokenizer(TEXT, name="Tiny BPE", tenant_id=self.tenant.pk,
                                       project_id=self.project.pk, vocab_size=280)
        self.assertEqual(second["tokenizer"].revision_no, 2)
        self.assertNotEqual(second["tokenizer"].tokenizer_id, version.tokenizer_id)
        self.assertNotEqual(second["tokenizer"].configuration_digest, version.configuration_digest)
        self.assertEqual(TokenizerVersion.all_objects.filter(tenant_id=self.tenant.pk, name="Tiny BPE").count(), 2)

    def test_read_refuses_tampered_or_mismatched_artifacts(self):
        published = publish_bpe_tokenizer(TEXT, name="Checked BPE", tenant_id=self.tenant.pk,
                                          project_id=self.project.pk, vocab_size=280)
        version, artifact = published["tokenizer"], published["artifact"]
        path = self.artifact_path(artifact)
        original = path.read_bytes()
        tampered = bytearray(original)
        tampered[len(tampered) // 2] ^= 0x01
        path.write_bytes(bytes(tampered))
        with self.assertRaisesRegex(ValueError, "verified|could not"):
            read_registered_tokenizer(version)
        path.write_bytes(original)
        TokenizerVersion.all_objects.filter(pk=version.pk).update(
            compatibility={**version.compatibility, "artifact_sha256": "0" * 64})
        version.refresh_from_db()
        with self.assertRaisesRegex(ValueError, "metadata does not match"):
            read_registered_tokenizer(version)
        TokenizerVersion.all_objects.filter(pk=version.pk).update(
            compatibility={**version.compatibility, "artifact_sha256": artifact.sha256},
            configuration_digest="f" * 64)
        version.refresh_from_db()
        with self.assertRaisesRegex(ValueError, "digest does not match"):
            read_registered_tokenizer(version)
        TokenizerVersion.all_objects.filter(pk=version.pk).update(artifact_manifest_id="")
        version.refresh_from_db()
        with self.assertRaisesRegex(ValueError, "no stored artifact"):
            read_registered_tokenizer(version)
        missing = TokenizerVersion.all_objects.create(tenant_id=self.tenant.pk, project_id=self.project.pk,
                                                      name="Missing artifact", revision_no=1,
                                                      artifact_manifest_id="00000000-0000-0000-0000-000000000000")
        with self.assertRaisesRegex(ValueError, "unavailable"):
            read_registered_tokenizer(missing)

    def test_failed_storage_rolls_back_registration(self):
        with patch("modelanvil.runners.training.frontier.tokenizer_registry.upload_staged_artifact",
                   side_effect=OSError("disk full")):
            with self.assertRaisesRegex(ValueError, "could not be stored"):
                publish_bpe_tokenizer(TEXT, name="Rolled back", tenant_id=self.tenant.pk,
                                      project_id=self.project.pk, vocab_size=280)
        self.assertFalse(TokenizerVersion.all_objects.filter(tenant_id=self.tenant.pk, name="Rolled back").exists())
        self.assertFalse(Artifact.all_objects.filter(tenant_id=self.tenant.pk).exists())

    def test_bad_inputs_are_refused_before_storage(self):
        cases = [
            (TEXT, {"name": "  "}), (TEXT, {"name": "x" * 201}), (TEXT, {"name": "bad\x01name"}),
            ("   ", {"name": "Blank"}), ("x" * (1024 * 1024 + 1), {"name": "Huge"}),
            (TEXT, {"name": "Bad vocab", "vocab_size": 100}), (TEXT, {"name": "Bad vocab2", "vocab_size": 5000}),
            (TEXT, {"name": "Bad freq", "min_frequency": 1}),
        ]
        for text, kwargs in cases:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    publish_bpe_tokenizer(text, tenant_id=self.tenant.pk, project_id=self.project.pk, **kwargs)
        self.assertFalse(TokenizerVersion.all_objects.filter(tenant_id=self.tenant.pk).exists())
        self.assertFalse(Artifact.all_objects.filter(tenant_id=self.tenant.pk).exists())


class TokenizerPublishApiTests(RegistryTestBase):
    def setUp(self):
        super().setUp()
        self.engineer = self.client_for(Role.ENGINEER, self.project, "engineer")
        self.viewer = self.client_for(Role.VIEWER, self.project, "viewer")
        self.outsider = self.client_for(Role.OWNER, self.other, "outsider")

    def client_for(self, role, project, name):
        secret, hashed = generate_api_key()
        ApiKey.objects.create(tenant=self.tenant, project=project, name=name, role=role, secret_hash=hashed)
        client = APIClient()
        client.credentials(HTTP_AUTHORIZATION="Bearer " + secret, HTTP_X_PROJECT_ID=str(project.pk))
        return client

    def test_publish_endpoint_registers_version_and_artifact_is_readable(self):
        self.assertIn(APIClient().post("/api/v1/tokenizers/train-bpe/", {}, format="json").status_code, (401, 403))
        payload = {"name": "Tiny BPE", "text": TEXT, "vocab_size": 300}
        self.assertEqual(self.viewer.post("/api/v1/tokenizers/train-bpe/", payload, format="json").status_code, 403)
        for bad in (["not", "an", "object"], {"name": "X"}, {"text": TEXT}, {"name": "X", "text": "   "},
                    {**payload, "extra": 1}, {**payload, "vocab_size": 20}, {**payload, "min_frequency": 1},
                    {"name": "X", "text": "x" * (1024 * 1024 + 1)}):
            with self.subTest(bad=str(bad)[:80]):
                self.assertEqual(self.engineer.post("/api/v1/tokenizers/train-bpe/", bad, format="json").status_code, 400)
        response = self.engineer.post("/api/v1/tokenizers/train-bpe/", payload, format="json")
        self.assertEqual(response.status_code, 201, response.content)
        body = response.json()
        self.assertEqual(body["name"], "Tiny BPE")
        self.assertEqual(body["revision_no"], 1)
        self.assertEqual(body["vocabulary_size"], 300)
        self.assertRegex(body["configuration_digest"], r"^[0-9a-f]{64}$")
        self.assertEqual(body["artifact"]["state"], "committed")
        self.assertEqual(body["artifact"]["sha256"], body["compatibility"]["artifact_sha256"])
        self.assertEqual(body["artifact"]["byte_size"], body["compatibility"]["artifact_byte_size"])
        self.assertEqual(body["tokenizer_summary"]["vocab_size"], 300)
        self.assertEqual(body["execution"]["status"], "trained_and_registered")
        tokenizer_id = body["tokenizer_id"]
        self.assertTrue(AuditEvent.all_objects.filter(action="tokenizer.bpe.publish", resource_id=tokenizer_id).exists())
        stored = TokenizerVersion.all_objects.get(tenant_id=self.tenant.pk, tokenizer_id=tokenizer_id)
        self.assertEqual(stored.project_id, self.project.pk)
        listed = self.viewer.get("/api/v1/tokenizers/")
        self.assertEqual(listed.status_code, 200)
        listed_body = listed.json()
        listed_rows = listed_body["results"] if isinstance(listed_body, dict) else listed_body
        self.assertIn(tokenizer_id, {row["tokenizer_id"] for row in listed_rows})
        detail = self.viewer.get(f"/api/v1/tokenizers/{tokenizer_id}/")
        self.assertEqual(detail.status_code, 200)
        self.assertEqual(detail.json()["configuration_digest"], body["configuration_digest"])
        self.assertEqual(detail.json()["special_tokens"]["eos_token"], "<eos>")
        artifact_response = self.viewer.get(f"/api/v1/tokenizers/{tokenizer_id}/artifact/")
        self.assertEqual(artifact_response.status_code, 200, artifact_response.content)
        self.assertEqual(artifact_response["X-Tokenizer-Digest"], body["configuration_digest"])
        self.assertEqual(artifact_response["X-Artifact-SHA256"], body["artifact"]["sha256"])
        loaded = load_tokenizer(artifact_response.json())
        self.assertEqual(loaded.digest, body["configuration_digest"])
        self.assertEqual(loaded.vocab_size, 300)
        self.assertEqual(loaded.decode(loaded.encode("hello שלום")), "hello שלום")
        self.assertEqual(self.outsider.get(f"/api/v1/tokenizers/{tokenizer_id}/").status_code, 404)
        self.assertEqual(self.outsider.get(f"/api/v1/tokenizers/{tokenizer_id}/artifact/").status_code, 404)
        outsider_list = self.outsider.get("/api/v1/tokenizers/").json()
        outsider_rows = outsider_list["results"] if isinstance(outsider_list, dict) else outsider_list
        self.assertNotIn(tokenizer_id, {row["tokenizer_id"] for row in outsider_rows})
        self.assertEqual(self.viewer.patch(f"/api/v1/tokenizers/{tokenizer_id}/", {"name": "Changed"}, format="json").status_code, 403)
        self.assertEqual(self.engineer.patch(f"/api/v1/tokenizers/{tokenizer_id}/", {"name": "Changed"}, format="json").status_code, 400)
        second = self.engineer.post("/api/v1/tokenizers/train-bpe/", {**payload, "vocab_size": 280}, format="json")
        self.assertEqual(second.status_code, 201, second.content)
        self.assertEqual(second.json()["revision_no"], 2)
        self.assertNotEqual(second.json()["tokenizer_id"], tokenizer_id)

    def test_artifact_endpoint_reports_integrity_failures(self):
        response = self.engineer.post("/api/v1/tokenizers/train-bpe/",
                                      {"name": "Tamper check", "text": TEXT, "vocab_size": 280}, format="json")
        self.assertEqual(response.status_code, 201, response.content)
        tokenizer_id = response.json()["tokenizer_id"]
        artifact_id = response.json()["artifact_manifest_id"]
        artifact = Artifact.all_objects.get(tenant_id=self.tenant.pk, artifact_id=artifact_id)
        path = self.artifact_path(artifact)
        data = bytearray(path.read_bytes())
        data[len(data) // 2] ^= 0x01
        path.write_bytes(bytes(data))
        broken = self.viewer.get(f"/api/v1/tokenizers/{tokenizer_id}/artifact/")
        self.assertEqual(broken.status_code, 409)
        self.assertIn("detail", broken.json())
        path.unlink()
        missing = self.viewer.get(f"/api/v1/tokenizers/{tokenizer_id}/artifact/")
        self.assertEqual(missing.status_code, 409)
