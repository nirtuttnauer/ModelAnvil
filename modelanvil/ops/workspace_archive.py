"""Portable workspace export, import, and restore verification (#299)."""

from __future__ import annotations

import hashlib
import io
import json
import tarfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from django.apps import apps
from django.core import serializers
from django.db import transaction

from modelanvil.ops.backup import _SECRET_FIELD_NAMES, _RedactingJSONSerializer

SCHEMA_VERSION = 1
DEFAULT_WORKSPACE_APPS = ("annotation",)
EXCLUDED_MODEL_NAMES = frozenset({
    "apikey",
    "workercredential",
    "session",
    "token",
    "providercredential",
})


class WorkspaceArchiveError(ValueError):
    """Raised when a workspace archive is corrupt, incompatible, or fails verification."""


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _safe_tar_member_name(name: str) -> str:
    normalized = name.lstrip("./")
    parts = Path(normalized).parts
    if not normalized or normalized.startswith("/") or ".." in parts:
        raise WorkspaceArchiveError(f"Unsafe archive member path: {name!r}")
    return normalized


def _workspace_models(app_labels: tuple[str, ...] = DEFAULT_WORKSPACE_APPS) -> list[Any]:
    models_list = []
    for label in app_labels:
        try:
            app_config = apps.get_app_config(label)
        except LookupError:
            continue
        for model in app_config.get_models():
            if model._meta.model_name.lower() in EXCLUDED_MODEL_NAMES:
                continue
            models_list.append(model)
    return models_list


def export_workspace_archive(
    output_path: str | Path,
    *,
    storage_dir: str | Path | None = None,
    app_labels: tuple[str, ...] = DEFAULT_WORKSPACE_APPS,
) -> dict[str, Any]:
    """Export workspace entities and optional artifact files into a single versioned .tar.gz archive."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    models_list = _workspace_models(app_labels)
    objects = []
    entity_counts: dict[str, int] = {}
    for model in models_list:
        qs = list(model.objects.all())
        if qs:
            key = f"{model._meta.app_label}.{model._meta.model_name}"
            entity_counts[key] = len(qs)
            objects.extend(qs)

    serializer = _RedactingJSONSerializer()
    records_str = serializer.serialize(objects, indent=2)
    records_bytes = records_str.encode("utf-8")

    files_manifest: list[dict[str, Any]] = []
    file_blobs: list[tuple[str, bytes]] = []
    if storage_dir is not None:
        root = Path(storage_dir)
        if root.exists():
            for path in sorted(root.rglob("*")):
                if path.is_file() and not path.is_symlink():
                    rel = path.relative_to(root).as_posix()
                    blob = path.read_bytes()
                    files_manifest.append(
                        {"path": rel, "size": len(blob), "sha256": _sha256_bytes(blob)}
                    )
                    file_blobs.append((f"storage/{rel}", blob))

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "app_labels": list(app_labels),
        "entity_counts": entity_counts,
        "records_sha256": _sha256_bytes(records_bytes),
        "files": files_manifest,
        "exclusions": {
            "models": sorted(EXCLUDED_MODEL_NAMES),
            "fields": sorted(_SECRET_FIELD_NAMES),
        },
    }
    manifest_bytes = json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8")

    with tarfile.open(out, "w:gz") as tar:
        for arcname, blob in [("manifest.json", manifest_bytes), ("records.json", records_bytes), *file_blobs]:
            info = tarfile.TarInfo(name=arcname)
            info.size = len(blob)
            tar.addfile(info, io.BytesIO(blob))

    return manifest


def validate_workspace_archive(archive_path: str | Path) -> tuple[dict[str, Any], bytes, dict[str, bytes]]:
    """Validate archive structure, schema version, and SHA-256 hashes before any write."""
    path = Path(archive_path)
    if not path.exists():
        raise WorkspaceArchiveError(f"Archive not found: {path}")

    try:
        tar = tarfile.open(path, "r:gz")
    except (tarfile.TarError, OSError) as exc:
        raise WorkspaceArchiveError(f"Corrupt workspace archive: {exc}") from exc

    members: dict[str, bytes] = {}
    with tar:
        for member in tar.getmembers():
            if not member.isfile():
                continue
            safe_name = _safe_tar_member_name(member.name)
            extracted = tar.extractfile(member)
            if extracted is None:
                raise WorkspaceArchiveError(f"Unreadable archive member: {safe_name}")
            members[safe_name] = extracted.read()

    if "manifest.json" not in members or "records.json" not in members:
        raise WorkspaceArchiveError("Archive is missing required manifest.json or records.json.")

    try:
        manifest = json.loads(members["manifest.json"].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise WorkspaceArchiveError(f"Invalid manifest.json: {exc}") from exc

    version = manifest.get("schema_version")
    if not isinstance(version, int) or version > SCHEMA_VERSION or version < 1:
        raise WorkspaceArchiveError(
            f"Unsupported workspace archive schema_version={version!r} (supported: 1..{SCHEMA_VERSION})."
        )

    records_bytes = members["records.json"]
    if _sha256_bytes(records_bytes) != manifest.get("records_sha256"):
        raise WorkspaceArchiveError("Checksum mismatch for records.json.")

    storage_blobs: dict[str, bytes] = {}
    for entry in manifest.get("files") or []:
        rel = _safe_tar_member_name(str(entry["path"]))
        key = f"storage/{rel}"
        if key not in members:
            raise WorkspaceArchiveError(f"Missing artifact file in archive: {rel}")
        blob = members[key]
        if _sha256_bytes(blob) != entry.get("sha256"):
            raise WorkspaceArchiveError(f"Checksum mismatch for artifact file: {rel}")
        storage_blobs[rel] = blob

    return manifest, records_bytes, storage_blobs


def import_workspace_archive(
    archive_path: str | Path,
    *,
    storage_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Validate and import a portable workspace archive atomically."""
    manifest, records_bytes, storage_blobs = validate_workspace_archive(archive_path)

    with transaction.atomic():
        deserialized = list(serializers.deserialize("json", records_bytes.decode("utf-8")))
        for obj in deserialized:
            obj.save()

    if storage_dir is not None and storage_blobs:
        root = Path(storage_dir)
        root.mkdir(parents=True, exist_ok=True)
        for rel, blob in storage_blobs.items():
            dest = root / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(blob)

    return manifest


def verify_workspace_restore(
    archive_path: str | Path,
    *,
    storage_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Re-verify restored DB entity counts and artifact file hashes against the archive manifest."""
    manifest, _, _ = validate_workspace_archive(archive_path)

    mismatches: list[str] = []
    for model_key, expected_count in (manifest.get("entity_counts") or {}).items():
        app_label, model_name = model_key.split(".", 1)
        model = apps.get_model(app_label, model_name)
        actual_count = model.objects.count()
        if actual_count < expected_count:
            mismatches.append(f"{model_key}: expected >= {expected_count}, found {actual_count}")

    if storage_dir is not None:
        root = Path(storage_dir)
        for entry in manifest.get("files") or []:
            rel = str(entry["path"])
            dest = root / rel
            if not dest.is_file():
                mismatches.append(f"storage/{rel}: missing after restore")
            elif _sha256_bytes(dest.read_bytes()) != entry.get("sha256"):
                mismatches.append(f"storage/{rel}: sha256 mismatch after restore")

    if mismatches:
        raise WorkspaceArchiveError("Restore verification failed: " + "; ".join(mismatches))

    return {
        "ok": True,
        "schema_version": manifest["schema_version"],
        "entity_counts": manifest["entity_counts"],
        "verified_files": len(manifest.get("files") or []),
    }
