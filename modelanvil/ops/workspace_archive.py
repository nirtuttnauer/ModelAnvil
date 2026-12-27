"""Portable, secret-free workspace export and verified restore (#299, #308)."""

from __future__ import annotations

import copy
import hashlib
import heapq
import io
import json
import os
import re
import shutil
import stat
import tarfile
import tempfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

from django.apps import apps
from django.core import serializers
from django.core.exceptions import ValidationError
from django.core.serializers.json import Serializer as DjangoJSONSerializer
from django.db import IntegrityError, models, transaction

from modelanvil.ops.backup import _SECRET_FIELD_NAMES

SCHEMA_VERSION = 1
DEFAULT_WORKSPACE_APPS = ("annotation",)

# Credential-bearing models are never serialized, even when a caller supplies a
# broad app_labels value. The positive model policy below is the primary guard;
# this list is also recorded in the manifest so the omission is auditable.
EXCLUDED_MODEL_NAMES = frozenset({
    "accountaction",
    "apikey",
    "hubcredential",
    "oauthaccesstoken",
    "oauthclient",
    "opencodecredential",
    "providercredential",
    "remotemcpserver",
    "selfimprovementpolicy",
    "session",
    "token",
    "user",
    "workercredential",
})

_SECRET_VALUE_RE = re.compile(
    r"(?i)(?:\bBearer\s+[A-Za-z0-9._~+/=-]{8,}|\b(?:hf_|mkv_|mkw_|sk-)[A-Za-z0-9_-]{12,})"
)
_SECRET_KEY_NAMES = _SECRET_FIELD_NAMES | frozenset({
    "authorization",
    "client_secret",
    "cookie",
    "credential",
    "credentials",
    "private_key",
    "sealed",
    "sealed_key",
    "set-cookie",
    "token",
    "token_ciphertext",
    "x-api-key",
})
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_TENANT_FIELDS = frozenset({"tenant_id", "created_at", "updated_at"})


def _fields(*names: str) -> frozenset[str]:
    return frozenset(names) | _TENANT_FIELDS


# Only these models and fields can enter a workspace archive. New credential
# fields/models are excluded by default until deliberately reviewed here.
SAFE_MODEL_FIELDS: dict[str, frozenset[str]] = {
    "identity.tenant": _fields("slug", "name", "status"),
    "identity.team": _fields("slug", "name", "description"),
    "identity.project": _fields("team", "slug", "name", "description"),
    "annotation.labelschema": _fields(
        "schema_id", "name", "kind", "classes", "specification",
    ),
    "annotation.rubricrevision": _fields(
        "rubric_id", "name", "revision_no", "guidelines_text", "criteria",
    ),
    "annotation.labelingcampaign": _fields(
        "campaign_id", "project", "name", "status", "seed_mode", "current_cycle",
        "max_cycles", "budget_limit_dollars", "accumulated_cost_dollars",
        "active_drafting_model", "held_out_audit_digest", "label_schema", "rubric",
        "configuration",
    ),
    "annotation.campaignbatch": _fields(
        "batch_id", "campaign", "cycle_no", "status", "assigned_drafting_model",
        "draft_configuration", "sample_count", "approved_count",
        "snapshot_manifest_digest",
    ),
    "annotation.annotationtask": _fields(
        "task_id", "campaign", "batch", "sample_ref", "content", "status",
        "assigned_reviewer", "needs_adjudication",
    ),
    "annotation.annotationrecord": _fields(
        "record_id", "task", "revision_no", "reviewer_id", "original_prediction",
        "human_label", "decision", "is_blind_preference", "is_blind_review",
        "is_adjudication", "preference_choice", "time_spent_seconds",
    ),
    "annotation.cumulativesnapshot": _fields(
        "snapshot_id", "campaign", "cycle_no", "item_count", "manifest_digest",
        "items", "dataset_revision", "training_run", "evaluation_run",
        "qualification",
    ),
    "annotation.applicationfeedbackpolicy": _fields(
        "project", "enabled", "collect_content", "retention_days",
    ),
    "annotation.applicationfeedback": _fields(
        "feedback_id", "project", "receipt_key", "request_digest", "application",
        "application_version", "source_id", "source_group_id",
        "source_group_digest", "prompt_digest", "model_version", "rubric",
        "verdict", "origin_role", "evaluation_role", "evaluation_suite",
        "evaluation_case_id", "content_collected", "consented_by", "campaign",
        "expires_at", "deleted_at", "cleanup_pending",
    ),
    "artifacts.artifact": _fields(
        "artifact_id", "project", "storage_location_id", "object_key",
        "object_version", "sha256", "byte_size", "media_type", "state",
        "committed_at", "tombstoned_at", "metadata",
    ),
    "artifacts.dataset": _fields(
        "dataset_id", "project", "name", "description", "current_revision",
        "metadata",
    ),
    "artifacts.datasetrevision": _fields(
        "revision_id", "project", "dataset", "revision_no", "schema_version",
        "manifest_digest", "manifest_artifact", "recipe_digest",
        "source_snapshots", "row_count", "state", "published_at", "metadata",
    ),
    "runners.model": _fields("model_id", "project", "name", "description", "intended_tasks"),
    "runners.tokenizerversion": _fields(
        "tokenizer_id", "project", "name", "revision_no", "artifact_manifest_id",
        "configuration_digest", "vocabulary_size", "special_tokens",
        "chat_template", "compatibility",
    ),
    "runners.processorversion": _fields(
        "processor_id", "name", "revision_no", "processor_type",
        "configuration_digest", "metadata",
    ),
    "runners.modelversion": _fields(
        "model_version_id", "project", "model", "revision_no", "architecture_ref",
        "artifact_manifest_id", "tokenizer", "processor", "license_evidence",
        "parameters_count", "state", "producing_job_id", "metadata",
    ),
    "runners.evaluationsuite": _fields(
        "suite_id", "project", "name", "description",
    ),
    "runners.evaluationsuiteversion": _fields(
        "suite_version_id", "project", "suite", "revision_no", "cases",
        "cases_count", "schema_id", "scorer_type", "scorer_config",
        "judge_config", "protected_role", "digest", "origin",
    ),
    "runners.evaluationrun": _fields(
        "run_id", "project", "suite_version", "candidate_model_version",
        "baseline_model_version", "protocol_ref", "job", "started_at", "status",
        "completed_at",
    ),
    "runners.trainingrun": _fields(
        "run_id", "recovery_parent", "recovery_checkpoint", "project",
        "recipe_type", "status", "base_model_version", "tokenizer_version",
        "dataset_revision", "dataset_manifest_digest", "pool", "job",
        "hyperparameters", "hardware_config", "resource_reservation_id",
        "initialization_seed", "current_step", "total_steps", "latest_loss",
        "metrics_log", "output_model_version", "started_at", "completed_at",
    ),
    "runners.trainingcheckpoint": _fields(
        "checkpoint_id", "training_run", "step", "state_digest", "is_valid",
        "metrics", "weights_manifest",
    ),
}


class WorkspaceArchiveError(ValueError):
    """Raised when an archive is unsafe, malformed, incompatible, or fails verification."""


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _model_label(model: Any) -> str:
    return f"{model._meta.app_label}.{model._meta.model_name}"


def _all_objects(model: Any):
    manager = getattr(model, "all_objects", None) or model._base_manager
    return manager.all()


def _is_secret_key(name: str) -> bool:
    lowered = name.lower().replace("-", "_")
    return (
        lowered in _SECRET_KEY_NAMES
        or lowered.endswith("_secret")
        or lowered.endswith("_secret_hash")
        or lowered.endswith("_password")
        or lowered.endswith("_api_key")
        or lowered.endswith("_access_token")
        or lowered.endswith("_refresh_token")
    )


def _redact_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: _redact_value(item)
            for key, item in value.items()
            if not _is_secret_key(str(key))
        }
    if isinstance(value, (list, tuple)):
        return [_redact_value(item) for item in value]
    if isinstance(value, str):
        return _SECRET_VALUE_RE.sub("[REDACTED]", value)
    return value


class _WorkspaceJSONSerializer(DjangoJSONSerializer):
    """Serialize only reviewed fields and redact secrets at every nesting level."""

    def get_dump_object(self, obj: Any) -> dict[str, Any]:
        data = super().get_dump_object(obj)
        label = data.get("model")
        allowed = SAFE_MODEL_FIELDS.get(label)
        if allowed is None:
            raise WorkspaceArchiveError(f"Model is not allowlisted for workspace export: {label}")
        fields = data.get("fields")
        if not isinstance(fields, dict):
            raise WorkspaceArchiveError(f"Serializer returned invalid fields for {label}")
        data["fields"] = {
            name: _redact_value(value)
            for name, value in fields.items()
            if name in allowed and not _is_secret_key(name)
        }
        return data


def _safe_tar_member_name(name: str) -> str:
    """Validate a POSIX archive name without normalizing or rewriting it."""
    if not isinstance(name, str) or not name or "\x00" in name or "\\" in name:
        raise WorkspaceArchiveError(f"Unsafe archive member path: {name!r}")
    if name.startswith("/") or PureWindowsPath(name).is_absolute() or PureWindowsPath(name).drive:
        raise WorkspaceArchiveError(f"Unsafe archive member path: {name!r}")
    parts = name.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise WorkspaceArchiveError(f"Unsafe archive member path: {name!r}")
    return name


def _absolute_path(path: str | Path, *, label: str) -> Path:
    candidate = Path(path)
    if ".." in candidate.parts:
        raise WorkspaceArchiveError(f"{label} must not contain '..'")
    return candidate if candidate.is_absolute() else Path.cwd() / candidate


def _assert_no_symlink_components(path: str | Path, *, label: str) -> Path:
    absolute = _absolute_path(path, label=label)
    current = Path(absolute.anchor)
    for part in absolute.parts[1:]:
        current = current / part
        if current.is_symlink():
            raise WorkspaceArchiveError(f"{label} must not traverse a symlink: {current}")
    return absolute


def _ensure_directory(path: str | Path, *, label: str) -> Path:
    absolute = _assert_no_symlink_components(path, label=label)
    try:
        absolute.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise WorkspaceArchiveError(f"Cannot create {label} {absolute}: {exc}") from exc
    absolute = _assert_no_symlink_components(absolute, label=label)
    if not absolute.is_dir():
        raise WorkspaceArchiveError(f"{label} is not a directory: {absolute}")
    resolved = absolute.resolve(strict=True)
    if resolved != absolute:
        raise WorkspaceArchiveError(f"{label} must not traverse a symlink: {absolute}")
    return resolved


def _read_nofollow(path: Path, *, label: str) -> bytes:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        raise WorkspaceArchiveError(f"Cannot safely read {label} {path}: {exc}") from exc
    with os.fdopen(fd, "rb") as handle:
        if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
            raise WorkspaceArchiveError(f"{label} is not a regular file: {path}")
        return handle.read()


def _write_nofollow(path: Path, data: bytes, *, label: str) -> None:
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags, 0o600)
    except OSError as exc:
        raise WorkspaceArchiveError(f"Cannot safely write {label} {path}: {exc}") from exc
    with os.fdopen(fd, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())


def _workspace_models(app_labels: tuple[str, ...]) -> list[Any]:
    models_list: list[Any] = []
    for label in app_labels:
        try:
            app_config = apps.get_app_config(label)
        except LookupError:
            continue
        for model in app_config.get_models():
            if _model_label(model) in SAFE_MODEL_FIELDS:
                models_list.append(model)
    return sorted(models_list, key=_model_label)


def _validate_model_policy(models: list[Any]) -> None:
    for model in models:
        label = _model_label(model)
        allowed = SAFE_MODEL_FIELDS[label]
        for field in model._meta.concrete_fields:
            if field.primary_key or field.name in allowed:
                continue
            if (
                not field.null
                and not field.auto_created
                and not field.has_default()
            ):
                raise WorkspaceArchiveError(
                    f"Required field {label}.{field.name} is not allowlisted for export"
                )


def _relation_fields(model: Any) -> list[Any]:
    return [
        field
        for field in model._meta.concrete_fields
        if field.is_relation and not field.auto_created
    ]


def _collect_workspace_objects(
    app_labels: tuple[str, ...],
) -> tuple[dict[tuple[str, str], Any], list[dict[str, Any]]]:
    models = _workspace_models(app_labels)
    _validate_model_policy(models)
    pending: list[tuple[Any, Any]] = []
    for model in models:
        pending.extend((model, obj.pk) for obj in _all_objects(model).iterator())

    objects: dict[tuple[str, str], Any] = {}
    remapped: list[dict[str, Any]] = []
    while pending:
        model, pk = pending.pop()
        key = (_model_label(model), str(pk))
        if key in objects:
            continue
        obj = _all_objects(model).filter(pk=pk).first()
        if obj is None:
            raise WorkspaceArchiveError(f"Dangling workspace reference: {key[0]} pk={key[1]}")
        objects[key] = obj

        tenant_id = getattr(obj, "tenant_id", None)
        if tenant_id is not None:
            pending.append((apps.get_model("identity.Tenant"), tenant_id))

        for field in _relation_fields(model):
            related_pk = getattr(obj, field.attname)
            if related_pk is None:
                continue
            related_model = field.related_model
            related_label = _model_label(related_model)
            if related_label in SAFE_MODEL_FIELDS:
                pending.append((related_model, related_pk))
                continue
            if not field.null:
                raise WorkspaceArchiveError(
                    f"Required reference {key[0]}.{field.name} points to "
                    f"unsupported model {related_label}"
                )
            remapped.append({
                "model": key[0],
                "pk": key[1],
                "field": field.name,
                "target_model": related_label,
                "target_pk": str(related_pk),
            })

    if remapped:
        by_object: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for entry in remapped:
            by_object.setdefault((entry["model"], entry["pk"]), []).append(entry)
        for key, entries in by_object.items():
            exported = copy.copy(objects[key])
            model = apps.get_model(key[0])
            for entry in entries:
                field = model._meta.get_field(entry["field"])
                setattr(exported, field.attname, None)
            objects[key] = exported

    return objects, sorted(remapped, key=lambda item: (item["model"], item["pk"], item["field"]))


def _topological_order(
    keys: set[tuple[str, str]],
    dependencies: dict[tuple[str, str], dict[tuple[str, str], set[str]]],
) -> list[tuple[str, str]] | None:
    indegree = {key: len(dependencies.get(key, {})) for key in keys}
    dependents: dict[tuple[str, str], list[tuple[str, str]]] = {key: [] for key in keys}
    for key, deps in dependencies.items():
        for dependency in deps:
            if dependency in keys:
                dependents[dependency].append(key)
    ready = [key for key, degree in indegree.items() if degree == 0]
    heapq.heapify(ready)
    ordered: list[tuple[str, str]] = []
    while ready:
        key = heapq.heappop(ready)
        ordered.append(key)
        for dependent in dependents[key]:
            indegree[dependent] -= 1
            if indegree[dependent] == 0:
                heapq.heappush(ready, dependent)
    return ordered if len(ordered) == len(keys) else None


def _find_cycle(
    keys: set[tuple[str, str]],
    dependencies: dict[tuple[str, str], dict[tuple[str, str], set[str]]],
) -> list[tuple[tuple[str, str], tuple[str, str]]]:
    state: dict[tuple[str, str], int] = {}
    stack: list[tuple[str, str]] = []

    def visit(key: tuple[str, str]) -> list[tuple[tuple[str, str], tuple[str, str]]] | None:
        state[key] = 1
        stack.append(key)
        for dependency in sorted(dependencies.get(key, {})):
            if dependency not in keys:
                continue
            if state.get(dependency, 0) == 0:
                found = visit(dependency)
                if found:
                    return found
            elif state.get(dependency) == 1:
                start = stack.index(dependency)
                cycle_keys = stack[start:] + [dependency]
                return list(zip(cycle_keys, cycle_keys[1:], strict=False))
        stack.pop()
        state[key] = 2
        return None

    for key in sorted(keys):
        if state.get(key, 0) == 0:
            found = visit(key)
            if found:
                return found
    return []


def _ordered_workspace_objects(
    objects: dict[tuple[str, str], Any],
) -> tuple[list[Any], list[dict[str, str]]]:
    keys = set(objects)
    dependencies: dict[tuple[str, str], dict[tuple[str, str], set[str]]] = {
        key: {} for key in keys
    }
    for key, obj in objects.items():
        model = apps.get_model(key[0])
        for field in _relation_fields(model):
            related_pk = getattr(obj, field.attname)
            if related_pk is None:
                continue
            dependency = (_model_label(field.related_model), str(related_pk))
            if dependency in keys:
                dependencies[key].setdefault(dependency, set()).add(field.name)
        tenant_id = getattr(obj, "tenant_id", None)
        if tenant_id is not None and key[0] != "identity.tenant":
            tenant_key = ("identity.tenant", str(tenant_id))
            if tenant_key in keys:
                dependencies[key].setdefault(tenant_key, set()).add("tenant_id")

    deferred: list[dict[str, str]] = []
    while True:
        ordered = _topological_order(keys, dependencies)
        if ordered is not None:
            return [objects[key] for key in ordered], deferred
        cycle = _find_cycle(keys, dependencies)
        candidates: list[tuple[tuple[str, str], tuple[str, str], str]] = []
        for source, target in cycle:
            model = apps.get_model(source[0])
            for field_name in dependencies[source][target]:
                field = model._meta.get_field(field_name)
                if field.null:
                    candidates.append((source, target, field_name))
        if not candidates:
            raise WorkspaceArchiveError("Workspace records contain a cyclic required foreign key")
        source, target, field_name = sorted(candidates)[0]
        dependencies[source][target].remove(field_name)
        if not dependencies[source][target]:
            del dependencies[source][target]
        deferred.append({
            "model": source[0],
            "pk": source[1],
            "field": field_name,
            "target_model": target[0],
            "target_pk": target[1],
        })


def _record_digest(record: dict[str, Any]) -> str:
    canonical = json.dumps(
        record, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")
    return _sha256_bytes(canonical)


def _serialize_record(obj: Any) -> dict[str, Any]:
    serialized = _WorkspaceJSONSerializer().serialize([obj])
    try:
        record = json.loads(serialized)[0]
    except (IndexError, TypeError, json.JSONDecodeError) as exc:
        raise WorkspaceArchiveError(f"Could not serialize {_model_label(type(obj))}") from exc
    return record


def _entity_fingerprints(records: list[dict[str, Any]]) -> dict[str, list[dict[str, str]]]:
    fingerprints: dict[str, list[dict[str, str]]] = {}
    for record in records:
        fingerprints.setdefault(record["model"], []).append({
            "pk": str(record["pk"]),
            "sha256": _record_digest(record),
        })
    for entries in fingerprints.values():
        entries.sort(key=lambda entry: entry["pk"])
    return fingerprints


def _collect_storage(storage_dir: str | Path) -> tuple[list[dict[str, Any]], list[tuple[str, bytes]]]:
    root = _ensure_directory(storage_dir, label="storage_dir")
    root_resolved = root.resolve(strict=True)
    files_manifest: list[dict[str, Any]] = []
    file_blobs: list[tuple[str, bytes]] = []
    try:
        for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
            current = Path(dirpath)
            _assert_no_symlink_components(current, label="storage_dir")
            dirnames.sort()
            filenames.sort()
            for name in dirnames:
                child = current / name
                if child.is_symlink():
                    raise WorkspaceArchiveError(f"storage_dir must not traverse a symlink: {child}")
                if not child.resolve(strict=True).is_relative_to(root_resolved):
                    raise WorkspaceArchiveError(f"storage_dir path escapes its root: {child}")
            for name in filenames:
                path = current / name
                rel = _safe_tar_member_name(path.relative_to(root).as_posix())
                _assert_no_symlink_components(path, label="storage_dir")
                resolved = path.resolve(strict=True)
                if not resolved.is_relative_to(root_resolved):
                    raise WorkspaceArchiveError(f"storage_dir path escapes its root: {path}")
                blob = _read_nofollow(path, label="artifact")
                files_manifest.append({
                    "path": rel,
                    "size": len(blob),
                    "sha256": _sha256_bytes(blob),
                })
                file_blobs.append((f"storage/{rel}", blob))
    except WorkspaceArchiveError:
        raise
    except OSError as exc:
        raise WorkspaceArchiveError(f"Cannot read storage_dir {root}: {exc}") from exc
    return files_manifest, file_blobs


def _write_archive(
    output_path: str | Path,
    manifest_bytes: bytes,
    records_bytes: bytes,
    file_blobs: list[tuple[str, bytes]],
) -> None:
    out = _absolute_path(output_path, label="output_path")
    parent = _ensure_directory(out.parent, label="output_path parent")
    out = parent / out.name
    _assert_no_symlink_components(out, label="output_path")
    if out.exists() and not out.is_file():
        raise WorkspaceArchiveError(f"output_path is not a regular file: {out}")

    staged_fd, staged_name = tempfile.mkstemp(
        prefix=f".{out.name}.", suffix=".tmp", dir=parent,
    )
    staged = Path(staged_name)
    try:
        with os.fdopen(staged_fd, "wb") as raw:
            with tarfile.open(fileobj=raw, mode="w:gz") as tar:
                for arcname, blob in [
                    ("manifest.json", manifest_bytes),
                    ("records.json", records_bytes),
                    *file_blobs,
                ]:
                    _safe_tar_member_name(arcname)
                    info = tarfile.TarInfo(name=arcname)
                    info.size = len(blob)
                    tar.addfile(info, io.BytesIO(blob))
            raw.flush()
            os.fsync(raw.fileno())
        _assert_no_symlink_components(out, label="output_path")
        if out.exists() and not out.is_file():
            raise WorkspaceArchiveError(f"output_path is not a regular file: {out}")
        os.replace(staged, out)
    except WorkspaceArchiveError:
        raise
    except (OSError, tarfile.TarError) as exc:
        raise WorkspaceArchiveError(f"Cannot write workspace archive {out}: {exc}") from exc
    finally:
        staged.unlink(missing_ok=True)


def export_workspace_archive(
    output_path: str | Path,
    *,
    storage_dir: str | Path | None = None,
    app_labels: tuple[str, ...] = DEFAULT_WORKSPACE_APPS,
) -> dict[str, Any]:
    """Export a workspace and its safe dependency closure in foreign-key order."""
    try:
        objects, remapped = _collect_workspace_objects(app_labels)
        ordered_objects, deferred = _ordered_workspace_objects(objects)
        records_str = _WorkspaceJSONSerializer().serialize(ordered_objects, indent=2)
        records_bytes = records_str.encode("utf-8")
        records = json.loads(records_str)
        entity_counts = {
            label: len(entries)
            for label, entries in sorted(_entity_fingerprints(records).items())
        }
        files_manifest: list[dict[str, Any]] = []
        file_blobs: list[tuple[str, bytes]] = []
        if storage_dir is not None:
            files_manifest, file_blobs = _collect_storage(storage_dir)
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "app_labels": list(app_labels),
            "entity_counts": entity_counts,
            "entity_fingerprints": _entity_fingerprints(records),
            "records_sha256": _sha256_bytes(records_bytes),
            "files": files_manifest,
            "remapped_references": remapped,
            "deferred_foreign_keys": deferred,
            "exclusions": {
                "models": sorted(EXCLUDED_MODEL_NAMES),
                "fields": sorted(_SECRET_KEY_NAMES),
            },
        }
        manifest_bytes = json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8")
        _write_archive(output_path, manifest_bytes, records_bytes, file_blobs)
        return manifest
    except WorkspaceArchiveError:
        raise
    except (OSError, TypeError, ValueError, serializers.base.DeserializationError) as exc:
        raise WorkspaceArchiveError(f"Workspace export failed: {exc}") from exc


def _validate_manifest_shape(manifest: Any) -> dict[str, Any]:
    if not isinstance(manifest, dict):
        raise WorkspaceArchiveError("Invalid manifest.json: expected a JSON object")
    version = manifest.get("schema_version")
    if isinstance(version, bool) or not isinstance(version, int) or not 1 <= version <= SCHEMA_VERSION:
        raise WorkspaceArchiveError(
            f"Unsupported workspace archive schema_version={version!r} (supported: 1..{SCHEMA_VERSION})."
        )
    if not isinstance(manifest.get("created_at"), str) or not manifest["created_at"]:
        raise WorkspaceArchiveError("Invalid manifest.json: created_at must be a non-empty string")
    app_labels = manifest.get("app_labels")
    if not isinstance(app_labels, list) or not all(isinstance(label, str) for label in app_labels):
        raise WorkspaceArchiveError("Invalid manifest.json: app_labels must be a list of strings")
    counts = manifest.get("entity_counts")
    if not isinstance(counts, dict) or not all(
        isinstance(key, str) and isinstance(value, int) and not isinstance(value, bool) and value >= 0
        for key, value in counts.items()
    ):
        raise WorkspaceArchiveError("Invalid manifest.json: entity_counts must map model names to counts")
    records_sha256 = manifest.get("records_sha256")
    if not isinstance(records_sha256, str) or not _SHA256_RE.fullmatch(records_sha256):
        raise WorkspaceArchiveError("Invalid manifest.json: records_sha256 must be a SHA-256 digest")
    files = manifest.get("files")
    if not isinstance(files, list):
        raise WorkspaceArchiveError("Invalid manifest.json: files must be a list")
    seen_paths: set[str] = set()
    for entry in files:
        if not isinstance(entry, dict):
            raise WorkspaceArchiveError("Invalid manifest.json: each file entry must be an object")
        rel = _safe_tar_member_name(entry.get("path"))
        if rel in seen_paths:
            raise WorkspaceArchiveError(f"Invalid manifest.json: duplicate artifact path {rel}")
        seen_paths.add(rel)
        size = entry.get("size")
        digest = entry.get("sha256")
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise WorkspaceArchiveError(f"Invalid manifest.json: bad size for artifact {rel}")
        if not isinstance(digest, str) or not _SHA256_RE.fullmatch(digest):
            raise WorkspaceArchiveError(f"Invalid manifest.json: bad sha256 for artifact {rel}")
    exclusions = manifest.get("exclusions")
    if not isinstance(exclusions, dict) or not all(
        isinstance(exclusions.get(key), list)
        and all(isinstance(value, str) for value in exclusions[key])
        for key in ("models", "fields")
    ):
        raise WorkspaceArchiveError("Invalid manifest.json: exclusions must contain model and field lists")
    for key in ("remapped_references", "deferred_foreign_keys"):
        value = manifest.get(key, [])
        if not isinstance(value, list) or not all(isinstance(entry, dict) for entry in value):
            raise WorkspaceArchiveError(f"Invalid manifest.json: {key} must be a list of objects")
    fingerprints = manifest.get("entity_fingerprints")
    if fingerprints is not None:
        if not isinstance(fingerprints, dict):
            raise WorkspaceArchiveError("Invalid manifest.json: entity_fingerprints must be an object")
        for label, entries in fingerprints.items():
            if not isinstance(label, str) or not isinstance(entries, list):
                raise WorkspaceArchiveError("Invalid manifest.json: malformed entity fingerprints")
            for entry in entries:
                if (
                    not isinstance(entry, dict)
                    or not isinstance(entry.get("pk"), str)
                    or not isinstance(entry.get("sha256"), str)
                    or not _SHA256_RE.fullmatch(entry["sha256"])
                ):
                    raise WorkspaceArchiveError("Invalid manifest.json: malformed entity fingerprint")
    return manifest


def _parse_records(records_bytes: bytes) -> list[dict[str, Any]]:
    try:
        records = json.loads(records_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise WorkspaceArchiveError(f"Invalid records.json: {exc}") from exc
    if not isinstance(records, list):
        raise WorkspaceArchiveError("Invalid records.json: expected a JSON list")

    seen: set[tuple[str, str]] = set()
    for record in records:
        if not isinstance(record, dict):
            raise WorkspaceArchiveError("Invalid records.json: each record must be an object")
        label = record.get("model")
        if not isinstance(label, str) or label not in SAFE_MODEL_FIELDS:
            raise WorkspaceArchiveError(f"Invalid records.json: model is not allowlisted: {label!r}")
        pk = record.get("pk")
        if pk is None or isinstance(pk, (dict, list, bool)):
            raise WorkspaceArchiveError(f"Invalid records.json: bad primary key for {label}")
        key = (label, str(pk))
        if key in seen:
            raise WorkspaceArchiveError(f"Invalid records.json: duplicate record {label} pk={pk}")
        seen.add(key)
        fields = record.get("fields")
        if not isinstance(fields, dict):
            raise WorkspaceArchiveError(f"Invalid records.json: fields must be an object for {label}")
        if not set(fields).issubset(SAFE_MODEL_FIELDS[label]):
            raise WorkspaceArchiveError(f"Invalid records.json: unallowlisted field on {label}")
        if any(_is_secret_key(str(name)) for name in fields):
            raise WorkspaceArchiveError(f"Invalid records.json: secret field on {label}")

    for record in records:
        label = record["model"]
        model = apps.get_model(label)
        fields = record["fields"]
        for field in _relation_fields(model):
            related_pk = fields.get(field.name)
            if related_pk is None:
                continue
            related_label = _model_label(field.related_model)
            target = (related_label, str(related_pk))
            if related_label not in SAFE_MODEL_FIELDS or target not in seen:
                raise WorkspaceArchiveError(
                    f"Invalid records.json: {label}.{field.name} has an unsupported or missing reference"
                )
        tenant_id = fields.get("tenant_id")
        if tenant_id is not None and ("identity.tenant", str(tenant_id)) not in seen:
            raise WorkspaceArchiveError(
                f"Invalid records.json: {label} is missing its referenced identity.tenant"
            )
    return records


def _validate_fingerprints(
    manifest: dict[str, Any], records: list[dict[str, Any]],
) -> None:
    expected_counts = {
        label: len(entries)
        for label, entries in _entity_fingerprints(records).items()
    }
    if manifest["entity_counts"] != expected_counts:
        raise WorkspaceArchiveError("Manifest entity_counts do not match records.json")
    supplied = manifest.get("entity_fingerprints")
    if supplied is not None and supplied != _entity_fingerprints(records):
        raise WorkspaceArchiveError("Manifest entity_fingerprints do not match records.json")


def validate_workspace_archive(
    archive_path: str | Path,
) -> tuple[dict[str, Any], bytes, dict[str, bytes]]:
    """Validate paths, manifest shape, records, and all hashes before any write."""
    path = _assert_no_symlink_components(archive_path, label="archive_path")
    if not path.is_file():
        raise WorkspaceArchiveError(f"Archive not found: {path}")

    members: dict[str, bytes] = {}
    try:
        with tarfile.open(path, "r:gz") as tar:
            for member in tar:
                safe_name = _safe_tar_member_name(member.name)
                if safe_name in members:
                    raise WorkspaceArchiveError(f"Duplicate archive member: {safe_name}")
                if member.isdir():
                    continue
                if not member.isfile():
                    raise WorkspaceArchiveError(f"Unsafe non-file archive member: {safe_name}")
                extracted = tar.extractfile(member)
                if extracted is None:
                    raise WorkspaceArchiveError(f"Unreadable archive member: {safe_name}")
                blob = extracted.read()
                if len(blob) != member.size:
                    raise WorkspaceArchiveError(f"Truncated archive member: {safe_name}")
                members[safe_name] = blob
    except WorkspaceArchiveError:
        raise
    except (tarfile.TarError, OSError, EOFError, ValueError) as exc:
        raise WorkspaceArchiveError(f"Corrupt workspace archive: {exc}") from exc

    if "manifest.json" not in members or "records.json" not in members:
        raise WorkspaceArchiveError("Archive is missing required manifest.json or records.json.")
    try:
        manifest = _validate_manifest_shape(
            json.loads(members["manifest.json"].decode("utf-8"))
        )
    except WorkspaceArchiveError:
        raise
    except (UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError) as exc:
        raise WorkspaceArchiveError(f"Invalid manifest.json: {exc}") from exc

    records_bytes = members["records.json"]
    if _sha256_bytes(records_bytes) != manifest["records_sha256"]:
        raise WorkspaceArchiveError("Checksum mismatch for records.json.")
    records = _parse_records(records_bytes)
    _validate_fingerprints(manifest, records)

    storage_blobs: dict[str, bytes] = {}
    for entry in manifest["files"]:
        rel = entry["path"]
        key = f"storage/{rel}"
        if key not in members:
            raise WorkspaceArchiveError(f"Missing artifact file in archive: {rel}")
        blob = members[key]
        if len(blob) != entry["size"]:
            raise WorkspaceArchiveError(f"Size mismatch for artifact file: {rel}")
        if _sha256_bytes(blob) != entry["sha256"]:
            raise WorkspaceArchiveError(f"Checksum mismatch for artifact file: {rel}")
        storage_blobs[rel] = blob
    declared = {f"storage/{entry['path']}" for entry in manifest["files"]}
    for name in members:
        if name.startswith("storage/") and name not in declared:
            raise WorkspaceArchiveError(f"Undeclared artifact file in archive: {name}")

    return manifest, records_bytes, storage_blobs


def _required_dependency_order(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_key = {(record["model"], str(record["pk"])): record for record in records}
    dependencies: dict[tuple[str, str], dict[tuple[str, str], set[str]]] = {
        key: {} for key in by_key
    }
    for key, record in by_key.items():
        model = apps.get_model(key[0])
        for field in _relation_fields(model):
            if field.null:
                continue
            related_pk = record["fields"].get(field.name)
            if related_pk is None:
                continue
            dependency = (_model_label(field.related_model), str(related_pk))
            dependencies[key].setdefault(dependency, set()).add(field.name)
        tenant_id = record["fields"].get("tenant_id")
        if tenant_id is not None and key[0] != "identity.tenant":
            dependency = ("identity.tenant", str(tenant_id))
            dependencies[key].setdefault(dependency, set()).add("tenant_id")
    ordered = _topological_order(set(by_key), dependencies)
    if ordered is None:
        raise WorkspaceArchiveError("Workspace records contain a cyclic required foreign key")
    return [by_key[key] for key in ordered]


def _deserialize_records(records_bytes: bytes) -> list[Any]:
    records = _required_dependency_order(_parse_records(records_bytes))
    try:
        return list(serializers.deserialize("json", json.dumps(records)))
    except (serializers.base.DeserializationError, ValueError, TypeError, KeyError) as exc:
        raise WorkspaceArchiveError(f"Invalid records.json: {exc}") from exc


def _restore_records(records_bytes: bytes) -> None:
    deserialized = _deserialize_records(records_bytes)
    nullable_values: list[tuple[Any, Any, Any]] = []
    for item in deserialized:
        obj = item.object
        for field in _relation_fields(type(obj)):
            if not field.null:
                continue
            value = getattr(obj, field.attname)
            if value is not None:
                nullable_values.append((obj, field, value))
                setattr(obj, field.attname, None)
        item.save()
    for obj, field, value in nullable_values:
        type(obj).all_objects.filter(pk=obj.pk).update(**{field.attname: value})


def _comparable(record: dict[str, Any]) -> dict[str, Any]:
    """The record with one spelling for each time.

    Archives keep milliseconds, so a time in the first millisecond of a second is
    written as ``10:00:05.000Z``. The database gives the same time back as
    ``10:00:05Z``. Both mean the same, and only the spelling is evened out here:
    the fingerprints in the archive stay as they were written.
    """
    fields = dict(record["fields"])
    for field in apps.get_model(record["model"])._meta.concrete_fields:
        value = fields.get(field.name)
        if isinstance(field, models.DateTimeField) and isinstance(value, str):
            fields[field.name] = value.replace(".000Z", "Z")
    return {**record, "fields": fields}


def _database_mismatches(records: list[dict[str, Any]]) -> list[str]:
    expected = _entity_fingerprints([_comparable(record) for record in records])
    mismatches: list[str] = []
    for label, entries in sorted(expected.items()):
        model = apps.get_model(label)
        actual = {
            str(obj.pk): _record_digest(_comparable(_serialize_record(obj)))
            for obj in _all_objects(model).iterator()
        }
        expected_pks = {entry["pk"] for entry in entries}
        actual_pks = set(actual)
        missing = sorted(expected_pks - actual_pks)
        unexpected = sorted(actual_pks - expected_pks)
        if missing:
            mismatches.append(f"{label}: missing pks {missing}")
        if unexpected:
            mismatches.append(f"{label}: unexpected pks {unexpected}")
        for entry in entries:
            pk = entry["pk"]
            if pk in actual and actual[pk] != entry["sha256"]:
                mismatches.append(f"{label} pk={pk}: content digest mismatch")
    return mismatches


def _verify_database(records_bytes: bytes) -> None:
    mismatches = _database_mismatches(_parse_records(records_bytes))
    if mismatches:
        raise WorkspaceArchiveError("Restore verification failed: " + "; ".join(mismatches))


class _ArtifactRestore:
    """Stage artifact bytes and compensate destination changes on any failure."""

    def __init__(self, storage_dir: str | Path, blobs: dict[str, bytes]):
        self.root = _ensure_directory(storage_dir, label="storage_dir")
        self.root_resolved = self.root.resolve(strict=True)
        self.staging = Path(tempfile.mkdtemp(
            prefix=f".{self.root.name}.restore-", dir=self.root.parent,
        ))
        self.files_dir = self.staging / "files"
        self.backups_dir = self.staging / "backups"
        self._written: list[Path] = []
        self._backups: list[tuple[Path, Path]] = []
        self._created_dirs: list[Path] = []
        try:
            self.files_dir.mkdir()
            self.backups_dir.mkdir()
            for rel, blob in blobs.items():
                staged = self.files_dir.joinpath(*PurePosixPath(_safe_tar_member_name(rel)).parts)
                staged.parent.mkdir(parents=True, exist_ok=True)
                _write_nofollow(staged, blob, label="staged artifact")
                self._destination(rel)
        except BaseException:
            shutil.rmtree(self.staging, ignore_errors=True)
            raise

    def _destination(self, rel: str) -> Path:
        safe = _safe_tar_member_name(rel)
        candidate = self.root.joinpath(*PurePosixPath(safe).parts)
        try:
            candidate.relative_to(self.root)
        except ValueError as exc:
            raise WorkspaceArchiveError(f"Artifact path escapes storage_dir: {rel}") from exc
        _assert_no_symlink_components(candidate, label="storage_dir")
        resolved = candidate.resolve(strict=False)
        if not resolved.is_relative_to(self.root_resolved):
            raise WorkspaceArchiveError(f"Artifact path escapes storage_dir: {rel}")
        if candidate.exists() and not candidate.is_file():
            raise WorkspaceArchiveError(f"Artifact destination is not a regular file: {candidate}")
        return candidate

    def _ensure_parents(self, destination: Path) -> None:
        relative = destination.relative_to(self.root)
        cursor = self.root
        for part in relative.parts[:-1]:
            cursor = cursor / part
            if not cursor.exists():
                cursor.mkdir()
                self._created_dirs.append(cursor)
            _assert_no_symlink_components(cursor, label="storage_dir")
            if not cursor.resolve(strict=True).is_relative_to(self.root_resolved):
                raise WorkspaceArchiveError(f"Artifact path escapes storage_dir: {destination}")

    def commit(self) -> None:
        try:
            for rel in sorted(self._staged_files()):
                destination = self._destination(rel)
                self._ensure_parents(destination)
                if destination.exists():
                    backup = self.backups_dir.joinpath(*PurePosixPath(rel).parts)
                    backup.parent.mkdir(parents=True, exist_ok=True)
                    os.replace(destination, backup)
                    self._backups.append((destination, backup))
                staged = self.files_dir.joinpath(*PurePosixPath(rel).parts)
                os.replace(staged, destination)
                self._written.append(destination)
        except WorkspaceArchiveError:
            self.rollback()
            raise
        except OSError as exc:
            self.rollback()
            raise WorkspaceArchiveError(f"Artifact restore failed: {exc}") from exc

    def _staged_files(self) -> list[str]:
        return [
            path.relative_to(self.files_dir).as_posix()
            for path in self.files_dir.rglob("*")
            if path.is_file()
        ]

    def rollback(self) -> None:
        for destination in reversed(self._written):
            try:
                destination.unlink(missing_ok=True)
            except OSError:
                pass
        self._written.clear()
        for destination, backup in reversed(self._backups):
            try:
                if backup.exists():
                    os.replace(backup, destination)
            except OSError:
                pass
        self._backups.clear()
        for directory in reversed(self._created_dirs):
            try:
                directory.rmdir()
            except OSError:
                pass
        self._created_dirs.clear()

    def close(self) -> None:
        shutil.rmtree(self.staging, ignore_errors=True)


def import_workspace_archive(
    archive_path: str | Path,
    *,
    storage_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Validate and restore DB rows plus artifacts, compensating either side on failure."""
    manifest, records_bytes, storage_blobs = validate_workspace_archive(archive_path)
    artifacts = _ArtifactRestore(storage_dir, storage_blobs) if storage_dir is not None and storage_blobs else None
    try:
        with transaction.atomic():
            _restore_records(records_bytes)
            _verify_database(records_bytes)
            if artifacts is not None:
                artifacts.commit()
    except Exception as exc:
        if artifacts is not None:
            artifacts.rollback()
        if isinstance(exc, WorkspaceArchiveError):
            raise
        raise WorkspaceArchiveError(f"Workspace restore failed: {exc}") from exc
    finally:
        if artifacts is not None:
            artifacts.close()
    return manifest


def verify_workspace_restore(
    archive_path: str | Path,
    *,
    storage_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Verify exact restored primary-key sets, record digests, and artifact hashes."""
    manifest, records_bytes, storage_blobs = validate_workspace_archive(archive_path)
    try:
        _verify_database(records_bytes)
        if storage_dir is not None:
            root = _ensure_directory(storage_dir, label="storage_dir")
            root_resolved = root.resolve(strict=True)
            for entry in manifest["files"]:
                rel = entry["path"]
                destination = root.joinpath(*PurePosixPath(rel).parts)
                _assert_no_symlink_components(destination, label="storage_dir")
                resolved = destination.resolve(strict=True)
                if not resolved.is_relative_to(root_resolved):
                    raise WorkspaceArchiveError(f"Artifact path escapes storage_dir: {rel}")
                blob = _read_nofollow(destination, label="artifact")
                if len(blob) != entry["size"] or _sha256_bytes(blob) != entry["sha256"]:
                    raise WorkspaceArchiveError(f"storage/{rel}: size or sha256 mismatch after restore")
    except WorkspaceArchiveError:
        raise
    except (OSError, ValueError, ValidationError, IntegrityError) as exc:
        raise WorkspaceArchiveError(f"Restore verification failed: {exc}") from exc

    return {
        "ok": True,
        "schema_version": manifest["schema_version"],
        "entity_counts": manifest["entity_counts"],
        "verified_files": len(storage_blobs),
    }
