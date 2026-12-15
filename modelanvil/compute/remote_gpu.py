"""Provider-neutral guards for externally hosted GPU workers.

This module deliberately has no Django imports.  It runs inside the outbound
worker agent, before an operator-installed executor can synchronize artifacts.
The control plane pins the checkpoint verification key in the allocation's
plugin definition; a job can never choose its own trust root.
"""
from __future__ import annotations

import base64
import binascii
import csv
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import io
import json
import re
import subprocess
import time
from typing import Any, Callable, Mapping
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, HTTPSHandler, ProxyHandler, Request, build_opener


REMOTE_GPU_SCHEMA = "modelanvil.remote-gpu/v1"
CHECKPOINT_SCHEMA = "modelanvil.remote-checkpoint/v1"
_STORAGE_SCHEMES = frozenset({"s3", "gs", "az", "https"})
_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9 ._+/:-]{0,119}")
_INSTANCE_TYPE = re.compile(r"[A-Za-z0-9_.-]{1,64}")


class RemoteGPUError(ValueError):
    """A static, sanitized refusal code safe to return through the worker API."""

    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


class GPUProbeUnavailable(RuntimeError):
    """The local GPU tool or metadata transport could not provide an identity."""


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()


def _b64encode(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).decode().rstrip("=")


def _b64decode(value: Any, *, size: int) -> bytes:
    if not isinstance(value, str) or not value or len(value) > 256:
        raise RemoteGPUError("checkpoint_key_invalid")
    try:
        raw = base64.b64decode(value + "=" * (-len(value) % 4), altchars=b"-_", validate=True)
    except (ValueError, binascii.Error):
        raise RemoteGPUError("checkpoint_key_invalid") from None
    if len(raw) != size:
        raise RemoteGPUError("checkpoint_key_invalid")
    return raw


def checkpoint_key_id(public_key: bytes) -> str:
    if not isinstance(public_key, bytes) or len(public_key) != 32:
        raise RemoteGPUError("checkpoint_key_invalid")
    return "ed25519:" + hashlib.sha256(public_key).hexdigest()[:16]


def derive_checkpoint_key(secret: bytes) -> bytes:
    """Domain-separated fallback key for installations without a dedicated key."""
    if not isinstance(secret, bytes) or not secret:
        raise RemoteGPUError("checkpoint_key_invalid")
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.kdf.hkdf import HKDF

    return HKDF(
        algorithm=hashes.SHA256(), length=32, salt=b"modelanvil-remote-checkpoint",
        info=b"ed25519-checkpoint-signing-key-v1",
    ).derive(secret)


def _normalized_name(value: str) -> str:
    return " ".join(value.split()).casefold()


@dataclass(frozen=True)
class RemoteGPUConfig:
    expected_gpu_names: tuple[str, ...]
    gpu_count: int
    checkpoint_public_key: bytes
    checkpoint_key_id: str
    cold_pull_max_seconds: int
    cold_pull_max_bytes: int
    storage_schemes: tuple[str, ...] = ("s3", "gs", "az", "https")
    allow_metadata_fallback: bool = False
    metadata_source: str | None = None
    metadata_instance_types: tuple[tuple[str, int], ...] = ()

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "RemoteGPUConfig":
        if not isinstance(value, dict):
            raise RemoteGPUError("remote_gpu_config_invalid")
        required = {
            "expected_gpu_names", "gpu_count", "checkpoint_public_key",
            "cold_pull_max_seconds", "cold_pull_max_bytes",
        }
        allowed = required | {
            "storage_schemes", "allow_metadata_fallback", "metadata_source", "metadata_instance_types",
        }
        if set(value) - allowed or not required <= set(value):
            raise RemoteGPUError("remote_gpu_config_invalid")
        names = value["expected_gpu_names"]
        if (not isinstance(names, list) or not 1 <= len(names) <= 16
                or any(not isinstance(name, str) or not _NAME.fullmatch(name) for name in names)):
            raise RemoteGPUError("remote_gpu_config_invalid")
        normalized = tuple(_normalized_name(name) for name in names)
        if len(set(normalized)) != len(normalized):
            raise RemoteGPUError("remote_gpu_config_invalid")
        count = value["gpu_count"]
        if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= 8:
            raise RemoteGPUError("remote_gpu_config_invalid")
        seconds = value["cold_pull_max_seconds"]
        byte_cap = value["cold_pull_max_bytes"]
        if (isinstance(seconds, bool) or not isinstance(seconds, int) or not 1 <= seconds <= 86400
                or isinstance(byte_cap, bool) or not isinstance(byte_cap, int)
                or not 1 <= byte_cap <= 1024 ** 4):
            raise RemoteGPUError("remote_gpu_config_invalid")
        schemes = value.get("storage_schemes", ["s3", "gs", "az", "https"])
        if (not isinstance(schemes, list) or not schemes
                or any(not isinstance(scheme, str) or scheme not in _STORAGE_SCHEMES for scheme in schemes)
                or len(set(schemes)) != len(schemes)):
            raise RemoteGPUError("remote_gpu_config_invalid")
        fallback = value.get("allow_metadata_fallback", False)
        if not isinstance(fallback, bool):
            raise RemoteGPUError("remote_gpu_config_invalid")
        source = value.get("metadata_source")
        if source not in (None, "aws_imds", "gcp_metadata") or (fallback and source is None):
            raise RemoteGPUError("remote_gpu_config_invalid")
        instance_types = value.get("metadata_instance_types", {})
        if not isinstance(instance_types, dict):
            raise RemoteGPUError("remote_gpu_config_invalid")
        checked_types = []
        for instance_type, instance_count in instance_types.items():
            if (not isinstance(instance_type, str) or not _INSTANCE_TYPE.fullmatch(instance_type)
                    or isinstance(instance_count, bool) or not isinstance(instance_count, int)
                    or not 1 <= instance_count <= 8):
                raise RemoteGPUError("remote_gpu_config_invalid")
            checked_types.append((instance_type, instance_count))
        if source is not None and (not fallback or not checked_types):
            raise RemoteGPUError("remote_gpu_config_invalid")
        if not source and checked_types:
            raise RemoteGPUError("remote_gpu_config_invalid")
        public_key = _b64decode(value["checkpoint_public_key"], size=32)
        return cls(
            expected_gpu_names=tuple(names), gpu_count=count,
            checkpoint_public_key=public_key, checkpoint_key_id=checkpoint_key_id(public_key),
            cold_pull_max_seconds=seconds, cold_pull_max_bytes=byte_cap,
            storage_schemes=tuple(schemes), allow_metadata_fallback=fallback,
            metadata_source=source, metadata_instance_types=tuple(sorted(checked_types)),
        )

    @classmethod
    def from_json(cls, value: str) -> "RemoteGPUConfig":
        if not isinstance(value, str) or len(value.encode()) > 16384:
            raise RemoteGPUError("remote_gpu_config_invalid")
        try:
            parsed = json.loads(value, parse_constant=lambda _value: (_ for _ in ()).throw(ValueError()))
        except (TypeError, ValueError):
            raise RemoteGPUError("remote_gpu_config_invalid") from None
        return cls.from_mapping(parsed)

    def to_json(self) -> str:
        return json.dumps({
            "expected_gpu_names": list(self.expected_gpu_names),
            "gpu_count": self.gpu_count,
            "checkpoint_public_key": _b64encode(self.checkpoint_public_key),
            "cold_pull_max_seconds": self.cold_pull_max_seconds,
            "cold_pull_max_bytes": self.cold_pull_max_bytes,
            "storage_schemes": list(self.storage_schemes),
            "allow_metadata_fallback": self.allow_metadata_fallback,
            "metadata_source": self.metadata_source,
            "metadata_instance_types": dict(self.metadata_instance_types),
        }, sort_keys=True, separators=(",", ":"), allow_nan=False)


@dataclass(frozen=True)
class GPUIdentity:
    names: tuple[str, ...]
    source: str


@dataclass(frozen=True)
class InstanceIdentity:
    instance_type: str
    source: str


class NvidiaSMIProbe:
    """Read the attached devices without a shell or ambient proxy."""

    def __init__(self, runner: Callable[..., Any] | None = None):
        self._runner = runner or subprocess.run

    def __call__(self) -> GPUIdentity:
        try:
            result = self._runner(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5, check=False,
            )
        except (OSError, subprocess.SubprocessError):
            raise GPUProbeUnavailable() from None
        if result.returncode != 0 or not isinstance(result.stdout, str) or len(result.stdout) > 65536:
            raise GPUProbeUnavailable()
        try:
            rows = list(csv.reader(io.StringIO(result.stdout)))
        except (csv.Error, UnicodeError):
            raise GPUProbeUnavailable() from None
        names = []
        for row in rows:
            if len(row) != 2 or not _NAME.fullmatch(row[0].strip()) or not row[1].strip().isdigit():
                raise GPUProbeUnavailable()
            if int(row[1].strip()) <= 0:
                raise GPUProbeUnavailable()
            names.append(row[0].strip())
        if not 1 <= len(names) <= 8:
            raise GPUProbeUnavailable()
        return GPUIdentity(tuple(names), "nvidia-smi")


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class InstanceMetadataProbe:
    """Read only fixed link-local AWS/GCP metadata endpoints."""

    def __init__(self, source: str, opener=None):
        if source not in ("aws_imds", "gcp_metadata"):
            raise RemoteGPUError("remote_gpu_config_invalid")
        self.source = source
        self._opener = opener or build_opener(ProxyHandler({}), _NoRedirect())

    def _request(self, method: str, url: str, headers: Mapping[str, str]) -> bytes:
        request = Request(url, method=method, headers=dict(headers))
        try:
            with self._opener.open(request, timeout=2) as response:
                if response.status != 200:
                    raise GPUProbeUnavailable()
                body = response.read(4097)
        except (HTTPError, URLError, OSError, ValueError):
            raise GPUProbeUnavailable() from None
        if len(body) > 4096:
            raise GPUProbeUnavailable()
        return body

    def __call__(self) -> InstanceIdentity:
        if self.source == "aws_imds":
            token = self._request(
                "PUT", "http://169.254.169.254/latest/api/token",
                {"X-aws-ec2-metadata-token-ttl-seconds": "60"},
            ).decode("ascii", "strict").strip()
            if not token or len(token) > 4096 or any(ord(char) < 33 or ord(char) > 126 for char in token):
                raise GPUProbeUnavailable()
            body = self._request(
                "GET", "http://169.254.169.254/latest/meta-data/instance-type",
                {"X-aws-ec2-metadata-token": token},
            )
        else:
            body = self._request(
                "GET", "http://metadata.google.internal/computeMetadata/v1/instance/machine-type",
                {"Metadata-Flavor": "Google"},
            )
        try:
            instance_type = body.decode("ascii", "strict").strip().rsplit("/", 1)[-1]
        except UnicodeError:
            raise GPUProbeUnavailable() from None
        if not _INSTANCE_TYPE.fullmatch(instance_type):
            raise GPUProbeUnavailable()
        return InstanceIdentity(instance_type, self.source)


def assert_gpu(
    config: RemoteGPUConfig, *, nvidia_smi: Callable[[], GPUIdentity] | None = None,
    metadata: Callable[[], InstanceIdentity] | None = None,
) -> dict[str, Any]:
    """Fail closed unless the attached SKU/count or pinned metadata mapping matches."""
    probe = nvidia_smi or NvidiaSMIProbe()
    try:
        identity = probe()
    except GPUProbeUnavailable:
        if not config.allow_metadata_fallback or config.metadata_source is None:
            raise RemoteGPUError("gpu_probe_unavailable") from None
        metadata_probe = metadata or InstanceMetadataProbe(config.metadata_source)
        try:
            instance = metadata_probe()
        except GPUProbeUnavailable:
            raise RemoteGPUError("gpu_probe_unavailable") from None
        expected_count = dict(config.metadata_instance_types).get(instance.instance_type)
        if expected_count != config.gpu_count:
            raise RemoteGPUError("gpu_sku_mismatch")
        return {"source": instance.source, "instance_type": instance.instance_type, "count": expected_count}
    if not isinstance(identity, GPUIdentity):
        raise RemoteGPUError("gpu_probe_unavailable")
    expected = {_normalized_name(name) for name in config.expected_gpu_names}
    actual = {_normalized_name(name) for name in identity.names}
    if len(identity.names) != config.gpu_count or actual != expected:
        raise RemoteGPUError("gpu_sku_mismatch")
    return {"source": identity.source, "names": list(identity.names), "count": len(identity.names)}


_CHECKPOINT_BODY_KEYS = frozenset({
    "schema", "uri", "version", "sha256", "byte_size", "run_id", "job_id", "step", "issued_at", "expires_at",
})


def _validate_checkpoint_body(body: Any, storage_schemes: tuple[str, ...], *, now: datetime | None = None) -> None:
    if not isinstance(body, dict) or set(body) != _CHECKPOINT_BODY_KEYS or body.get("schema") != CHECKPOINT_SCHEMA:
        raise RemoteGPUError("checkpoint_resume_invalid")
    uri = body["uri"]
    if not isinstance(uri, str) or not uri or len(uri) > 2048 or "\\" in uri or any(ord(c) <= 32 for c in uri):
        raise RemoteGPUError("checkpoint_resume_invalid")
    parsed = urlsplit(uri)
    if (parsed.scheme not in storage_schemes or not parsed.hostname or not parsed.path.strip("/")
            or parsed.username is not None or parsed.password is not None or parsed.query or parsed.fragment):
        raise RemoteGPUError("checkpoint_resume_local_or_untrusted")
    if any(part in (".", "..") for part in parsed.path.split("/")):
        raise RemoteGPUError("checkpoint_resume_local_or_untrusted")
    version = body["version"]
    if not isinstance(version, str) or not version or len(version) > 256 or any(ord(c) <= 32 for c in version):
        raise RemoteGPUError("checkpoint_resume_invalid")
    if not isinstance(body["sha256"], str) or not _SHA256.fullmatch(body["sha256"]):
        raise RemoteGPUError("checkpoint_resume_invalid")
    size = body["byte_size"]
    if isinstance(size, bool) or not isinstance(size, int) or not 0 <= size <= 1024 ** 4:
        raise RemoteGPUError("checkpoint_resume_invalid")
    for field in ("run_id", "job_id"):
        if not isinstance(body[field], str) or not _UUID.fullmatch(body[field]):
            raise RemoteGPUError("checkpoint_resume_invalid")
    step = body["step"]
    if isinstance(step, bool) or not isinstance(step, int) or step < 0:
        raise RemoteGPUError("checkpoint_resume_invalid")
    try:
        issued = datetime.fromisoformat(body["issued_at"])
        expires = datetime.fromisoformat(body["expires_at"])
    except (TypeError, ValueError):
        raise RemoteGPUError("checkpoint_resume_invalid") from None
    if issued.tzinfo is None or expires.tzinfo is None or expires <= issued:
        raise RemoteGPUError("checkpoint_resume_invalid")
    current = now or datetime.now(timezone.utc)
    if issued > current + timedelta(minutes=5) or expires <= current:
        raise RemoteGPUError("checkpoint_resume_expired")


def sign_checkpoint_ref(body: Mapping[str, Any], private_key: bytes) -> dict[str, Any]:
    """Sign a remote checkpoint pointer with the control plane's private key."""
    if not isinstance(body, Mapping) or not isinstance(private_key, bytes) or len(private_key) != 32:
        raise RemoteGPUError("checkpoint_resume_invalid")
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from cryptography.hazmat.primitives import serialization

    plain = dict(body)
    _validate_checkpoint_body(plain, ("s3", "gs", "az", "https"))
    payload = _canonical(plain)
    key = Ed25519PrivateKey.from_private_bytes(private_key)
    public = key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    return {
        **plain,
        "digest": "sha256:" + hashlib.sha256(payload).hexdigest(),
        "signature": {
            "algorithm": "ed25519", "key_id": checkpoint_key_id(public),
            "value": _b64encode(key.sign(payload)),
        },
    }


def verify_checkpoint_ref(
    envelope: Any, config: RemoteGPUConfig, *, job_id: str, run_id: str | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Verify the pointer, pinned key, expiry and execution identity before any sync."""
    if not isinstance(envelope, dict) or set(envelope) != _CHECKPOINT_BODY_KEYS | {"digest", "signature"}:
        raise RemoteGPUError("checkpoint_resume_unsigned_or_invalid")
    signature = envelope["signature"]
    if (not isinstance(signature, dict) or set(signature) != {"algorithm", "key_id", "value"}
            or signature["algorithm"] != "ed25519" or signature["key_id"] != config.checkpoint_key_id):
        raise RemoteGPUError("checkpoint_resume_untrusted_key")
    body = {key: value for key, value in envelope.items() if key not in {"digest", "signature"}}
    _validate_checkpoint_body(body, config.storage_schemes, now=now)
    if body["job_id"] != job_id or (run_id is not None and body["run_id"] != run_id):
        raise RemoteGPUError("checkpoint_resume_identity_mismatch")
    payload = _canonical(body)
    digest = "sha256:" + hashlib.sha256(payload).hexdigest()
    if not isinstance(envelope["digest"], str) or not hmac.compare_digest(envelope["digest"], digest):
        raise RemoteGPUError("checkpoint_resume_digest_mismatch")
    value = _b64decode(signature["value"], size=64)
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    try:
        Ed25519PublicKey.from_public_bytes(config.checkpoint_public_key).verify(value, payload)
    except (InvalidSignature, ValueError):
        raise RemoteGPUError("checkpoint_resume_signature_invalid") from None
    return body


def validate_cold_pull_estimate(config: RemoteGPUConfig, estimated_seconds: int, estimated_bytes: int) -> None:
    if (isinstance(estimated_seconds, bool) or not isinstance(estimated_seconds, int)
            or not 0 <= estimated_seconds <= config.cold_pull_max_seconds
            or isinstance(estimated_bytes, bool) or not isinstance(estimated_bytes, int)
            or not 0 <= estimated_bytes <= config.cold_pull_max_bytes):
        raise RemoteGPUError("cold_pull_budget_exceeded")


@dataclass
class ColdPullScope:
    estimated_seconds: int
    estimated_bytes: int
    bytes_transferred: int = 0
    started_at: float = 0.0


class RemoteGPUAdapter:
    """Wrap a trusted executor with resume and SKU gates in a fail-closed order."""

    def __init__(
        self, executor: Callable[[dict[str, Any], Any], Any], config: RemoteGPUConfig, *,
        nvidia_smi: Callable[[], GPUIdentity] | None = None,
        metadata: Callable[[], InstanceIdentity] | None = None,
    ):
        if not callable(executor):
            raise RemoteGPUError("remote_gpu_config_invalid")
        self.executor = executor
        self.config = config
        self.nvidia_smi = nvidia_smi
        self.metadata = metadata

    def __call__(self, descriptor: dict[str, Any], context: Any) -> Any:
        if not isinstance(descriptor, dict):
            raise RemoteGPUError("remote_attempt_metadata_invalid")
        attempt_number = descriptor.get("attempt_number")
        if isinstance(attempt_number, bool) or not isinstance(attempt_number, int) or attempt_number < 1:
            raise RemoteGPUError("remote_attempt_metadata_invalid")
        payload = descriptor.get("payload")
        if not isinstance(payload, dict):
            raise RemoteGPUError("remote_attempt_metadata_invalid")
        resume = payload.get("remote_resume")
        if attempt_number > 1 and resume is None:
            raise RemoteGPUError("signed_checkpoint_required")
        if resume is not None:
            verify_checkpoint_ref(
                resume, self.config, job_id=descriptor.get("job_id"), run_id=payload.get("run_id"),
            )
        # This must remain before the executor: executors own artifact discovery,
        # image/weight pulls and every other heavy synchronization path.
        context.remote_gpu_evidence = assert_gpu(
            self.config, nvidia_smi=self.nvidia_smi, metadata=self.metadata,
        )
        if not context.heartbeat():
            return None
        return self.executor(descriptor, context)
