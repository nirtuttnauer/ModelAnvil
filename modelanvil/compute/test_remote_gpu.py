"""The remote-GPU guards fail closed on SKU, resume pointer and cold-pull budgets (#292)."""
from __future__ import annotations

import base64
import uuid
from datetime import datetime, timedelta, timezone

from django.test import SimpleTestCase

from modelanvil.compute.remote_gpu import (
    GPUIdentity,
    InstanceIdentity,
    RemoteGPUAdapter,
    RemoteGPUConfig,
    RemoteGPUError,
    assert_gpu,
    checkpoint_key_id,
    sign_checkpoint_ref,
    validate_cold_pull_estimate,
    verify_checkpoint_ref,
)


def _key() -> bytes:
    return bytes(range(32))


def _public_key() -> bytes:
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    return Ed25519PrivateKey.from_private_bytes(_key()).public_key().public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw)


def _config(**changes) -> RemoteGPUConfig:
    value = {
        "expected_gpu_names": ["NVIDIA A100-SXM4-80GB"],
        "gpu_count": 1,
        "checkpoint_public_key": base64.urlsafe_b64encode(_public_key()).decode().rstrip("="),
        "cold_pull_max_seconds": 900,
        "cold_pull_max_bytes": 50 * 1024 ** 3,
    }
    value.update(changes)
    return RemoteGPUConfig.from_mapping(value)


def _body(*, uri: str = "s3://owner-checkpoints/run/step-10.pt") -> dict:
    now = datetime.now(timezone.utc)
    return {
        "schema": "modelanvil.remote-checkpoint/v1",
        "uri": uri,
        "version": "step-10",
        "sha256": "a" * 64,
        "byte_size": 1024,
        "run_id": str(uuid.uuid4()),
        "job_id": str(uuid.uuid4()),
        "step": 10,
        "issued_at": (now - timedelta(minutes=1)).isoformat(),
        "expires_at": (now + timedelta(hours=1)).isoformat(),
    }


class RemoteGPUConfigTests(SimpleTestCase):
    def test_round_trip_preserves_the_pinned_key_identity(self):
        config = _config()
        self.assertEqual(RemoteGPUConfig.from_json(config.to_json()), config)
        self.assertEqual(config.checkpoint_key_id, checkpoint_key_id(_public_key()))

    def test_invalid_configurations_are_refused(self):
        for changes in (
            {"gpu_count": 0}, {"gpu_count": 9}, {"expected_gpu_names": []},
            {"expected_gpu_names": ["Same", "same"]}, {"cold_pull_max_seconds": 0},
            {"cold_pull_max_bytes": 0}, {"storage_schemes": ["file"]},
            {"checkpoint_public_key": base64.urlsafe_b64encode(b"short").decode()},
            {"allow_metadata_fallback": True},
            {"metadata_source": "aws_imds", "allow_metadata_fallback": True},
        ):
            with self.subTest(changes=changes), self.assertRaises(RemoteGPUError):
                _config(**changes)
        with self.assertRaises(RemoteGPUError):
            RemoteGPUConfig.from_mapping({"gpu_count": 1})


class RemoteGPUSkuTests(SimpleTestCase):
    def test_matching_attached_sku_and_count_are_accepted(self):
        evidence = assert_gpu(_config(), nvidia_smi=lambda: GPUIdentity(("NVIDIA A100-SXM4-80GB",), "nvidia-smi"))
        self.assertEqual(evidence, {"source": "nvidia-smi", "names": ["NVIDIA A100-SXM4-80GB"], "count": 1})

    def test_sku_or_count_mismatch_is_refused(self):
        for identity in (GPUIdentity(("NVIDIA H100 80GB HBM3",), "nvidia-smi"),
                         GPUIdentity(("NVIDIA A100-SXM4-80GB", "NVIDIA A100-SXM4-80GB"), "nvidia-smi")):
            with self.subTest(identity=identity), self.assertRaisesRegex(RemoteGPUError, "gpu_sku_mismatch"):
                assert_gpu(_config(), nvidia_smi=lambda identity=identity: identity)

    def test_metadata_fallback_only_accepts_a_pinned_instance_type(self):
        config = _config(allow_metadata_fallback=True, metadata_source="aws_imds",
                         metadata_instance_types={"p4d.24xlarge": 1})
        evidence = assert_gpu(config, nvidia_smi=lambda: (_ for _ in ()).throw(__import__(
            "modelanvil.compute.remote_gpu", fromlist=["GPUProbeUnavailable"]).GPUProbeUnavailable()),
            metadata=lambda: InstanceIdentity("p4d.24xlarge", "aws_imds"))
        self.assertEqual(evidence["instance_type"], "p4d.24xlarge")

    def test_metadata_fallback_refuses_an_unpinned_instance(self):
        from modelanvil.compute.remote_gpu import GPUProbeUnavailable
        config = _config(allow_metadata_fallback=True, metadata_source="aws_imds",
                         metadata_instance_types={"p4d.24xlarge": 1})
        with self.assertRaisesRegex(RemoteGPUError, "gpu_sku_mismatch"):
            assert_gpu(config, nvidia_smi=lambda: (_ for _ in ()).throw(GPUProbeUnavailable()),
                       metadata=lambda: InstanceIdentity("g5.xlarge", "aws_imds"))


class RemoteCheckpointTests(SimpleTestCase):
    def test_signed_owner_checkpoint_verifies(self):
        body = _body()
        envelope = sign_checkpoint_ref(body, _key())
        self.assertEqual(verify_checkpoint_ref(envelope, _config(), job_id=body["job_id"], run_id=body["run_id"]), body)

    def test_worker_local_resume_key_is_refused_before_sync(self):
        for uri in ("file:///tmp/checkpoint.pt", "/tmp/checkpoint.pt", "s3://bucket/../escape",
                    "s3://user:pass@bucket/key", "s3://bucket/key?query=1", "ftp://bucket/key"):
            with self.subTest(uri=uri), self.assertRaises(RemoteGPUError):
                sign_checkpoint_ref(_body(uri=uri), _key())

    def test_tampered_expired_or_foreign_checkpoints_are_refused(self):
        body = _body()
        envelope = sign_checkpoint_ref(body, _key())
        cases = {
            "checkpoint_resume_identity_mismatch": dict(envelope, job_id=str(uuid.uuid4())),
            "checkpoint_resume_digest_mismatch": dict(envelope, step=11),
            "checkpoint_resume_untrusted_key": dict(envelope, signature={**envelope["signature"], "key_id": "ed25519:0000000000000000"}),
            "checkpoint_resume_signature_invalid": dict(envelope, signature={**envelope["signature"], "value": ("B" if envelope["signature"]["value"][0] == "A" else "A") + envelope["signature"]["value"][1:]}),
        }
        for expected, changed in cases.items():
            with self.subTest(expected=expected), self.assertRaises(RemoteGPUError) as caught:
                verify_checkpoint_ref(changed, _config(), job_id=body["job_id"], run_id=body["run_id"])
            self.assertEqual(caught.exception.code, expected)
        expired = _body()
        expired["issued_at"] = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat()
        expired["expires_at"] = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
        with self.assertRaisesRegex(RemoteGPUError, "checkpoint_resume_expired"):
            sign_checkpoint_ref(expired, _key())
        valid = _body()
        with self.assertRaisesRegex(RemoteGPUError, "checkpoint_resume_expired"):
            verify_checkpoint_ref(sign_checkpoint_ref(valid, _key()), _config(), job_id=valid["job_id"],
                                  now=datetime.now(timezone.utc) + timedelta(hours=2))

    def test_unsigned_checkpoint_is_refused(self):
        with self.assertRaisesRegex(RemoteGPUError, "checkpoint_resume_unsigned"):
            verify_checkpoint_ref(_body(), _config(), job_id="x")


class ColdPullTests(SimpleTestCase):
    def test_estimate_must_fit_both_caps(self):
        config = _config(cold_pull_max_seconds=900, cold_pull_max_bytes=1024)
        validate_cold_pull_estimate(config, 900, 1024)
        for seconds, size in ((901, 1), (1, 1025), (-1, 1), (True, 1)):
            with self.subTest(seconds=seconds, size=size), self.assertRaisesRegex(RemoteGPUError, "cold_pull_budget_exceeded"):
                validate_cold_pull_estimate(config, seconds, size)


class RemoteGPUAdapterTests(SimpleTestCase):
    def _descriptor(self, attempt=1, resume=None):
        return {"attempt_number": attempt, "job_id": str(uuid.uuid4()),
                "payload": {"run_id": str(uuid.uuid4()), "remote_resume": resume}}

    def _context(self):
        class Context:
            remote_gpu_evidence = None
            def heartbeat(self, progress=None):
                return True
        return Context()

    def test_first_attempt_asserts_the_gpu_before_the_executor(self):
        seen = []
        adapter = RemoteGPUAdapter(lambda descriptor, context: seen.append(context.remote_gpu_evidence) or "done",
                                   _config(), nvidia_smi=lambda: GPUIdentity(("NVIDIA A100-SXM4-80GB",), "nvidia-smi"))
        self.assertEqual(adapter(self._descriptor(), self._context()), "done")
        self.assertEqual(seen, [{"source": "nvidia-smi", "names": ["NVIDIA A100-SXM4-80GB"], "count": 1}])

    def test_retry_without_a_signed_checkpoint_is_refused(self):
        adapter = RemoteGPUAdapter(lambda *_: "ran", _config(),
                                   nvidia_smi=lambda: GPUIdentity(("NVIDIA A100-SXM4-80GB",), "nvidia-smi"))
        with self.assertRaisesRegex(RemoteGPUError, "signed_checkpoint_required"):
            adapter(self._descriptor(attempt=2), self._context())

    def test_retry_with_a_valid_signed_checkpoint_runs(self):
        descriptor = self._descriptor(attempt=2)
        body = _body()
        body.update(job_id=descriptor["job_id"], run_id=descriptor["payload"]["run_id"])
        descriptor["payload"]["remote_resume"] = sign_checkpoint_ref(body, _key())
        adapter = RemoteGPUAdapter(lambda *_: "resumed", _config(),
                                   nvidia_smi=lambda: GPUIdentity(("NVIDIA A100-SXM4-80GB",), "nvidia-smi"))
        self.assertEqual(adapter(descriptor, self._context()), "resumed")

    def test_a_mismatched_gpu_never_reaches_the_executor(self):
        called = []
        adapter = RemoteGPUAdapter(lambda *_: called.append(True), _config(),
                                   nvidia_smi=lambda: GPUIdentity(("NVIDIA H100 80GB HBM3",), "nvidia-smi"))
        with self.assertRaisesRegex(RemoteGPUError, "gpu_sku_mismatch"):
            adapter(self._descriptor(), self._context())
        self.assertEqual(called, [])
