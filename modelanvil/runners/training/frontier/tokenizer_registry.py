"""Publish bounded BPE tokenizers as TokenizerVersion records with committed artifacts."""
from __future__ import annotations

import hashlib
import io
import json
import uuid
from typing import Any

from django.db import IntegrityError, transaction
from django.db.models import Max

from modelanvil.artifacts.models import Artifact
from modelanvil.artifacts.storage import artifact_storage_backend, upload_staged_artifact
from modelanvil.data.publication import _read_verified_input
from modelanvil.runners.models import TokenizerVersion
from modelanvil.runners.training.frontier.tokenizer_bpe import (
    MAX_TEXT_BYTES,
    MAX_VOCAB,
    MIN_VOCAB,
    SCHEMA,
    SPECIALS,
    BPETokenizer,
    load_tokenizer,
    tokenizer_summary,
    train_bpe,
)

# TokenizerVersion.special_tokens is a name -> token string map for registry consumers.
SPECIAL_TOKEN_NAMES = {"pad_token": "<pad>", "bos_token": "<bos>", "eos_token": "<eos>", "unk_token": "<unk>"}
MAX_NAME = 200


def publish_bpe_artifact(tokenizer: BPETokenizer, *, name: str, tenant_id: Any, project_id: Any) -> dict[str, Any]:
    """Store a serialized BPE tokenizer artifact and create its immutable TokenizerVersion row."""
    if not isinstance(tokenizer, BPETokenizer):
        raise ValueError("Only a trained BPETokenizer can be published.")
    if not isinstance(name, str):
        raise ValueError("Tokenizer name must be a string.")
    cleaned = name.strip()
    if not 1 <= len(cleaned) <= MAX_NAME or any(ord(char) < 32 for char in cleaned):
        raise ValueError(f"Tokenizer name must be 1-{MAX_NAME} printable characters.")
    payload = tokenizer.serialize()
    artifact_sha = hashlib.sha256(payload).hexdigest()
    compatibility = {
        "kind": "bpe-v1",
        "schema_version": SCHEMA,
        "artifact_sha256": artifact_sha,
        "artifact_byte_size": len(payload),
        "tokenizer_digest": tokenizer.digest,
        "base_byte_tokens": tokenizer.artifact["base_byte_tokens"],
        "special_token_ids": dict(SPECIALS),
        "trained_on_bytes": tokenizer.artifact["trained_on_bytes"],
        "trained_on_sha256": tokenizer.artifact["trained_on_sha256"],
        "min_frequency": tokenizer.artifact["min_frequency"],
        "max_vocab_size_requested": tokenizer.artifact["max_vocab_size_requested"],
        "immutable_import": True,
        "stored_artifact": True,
    }
    try:
        with transaction.atomic():
            previous = (TokenizerVersion.all_objects.filter(tenant_id=tenant_id, name=cleaned)
                        .aggregate(last=Max("revision_no"))["last"])
            revision_no = (previous or 0) + 1
            artifact = Artifact.all_objects.create(
                tenant_id=tenant_id, project_id=project_id, storage_location_id="local",
                object_key=f"tokenizers/{uuid.uuid4()}.json", sha256=artifact_sha, byte_size=len(payload),
                media_type="application/json",
                metadata={"kind": "frontier_bpe_tokenizer", "schema_version": SCHEMA,
                          "tokenizer_digest": tokenizer.digest, "vocab_size": tokenizer.vocab_size,
                          "trained_on_bytes": tokenizer.artifact["trained_on_bytes"],
                          "trained_on_sha256": tokenizer.artifact["trained_on_sha256"]},
            )
            try:
                upload_staged_artifact(artifact, io.BytesIO(payload), backend=artifact_storage_backend())
            except (OSError, ValueError) as exc:
                raise ValueError("Tokenizer artifact could not be stored.") from exc
            version = TokenizerVersion.all_objects.create(
                tenant_id=tenant_id, project_id=project_id, name=cleaned, revision_no=revision_no,
                artifact_manifest_id=str(artifact.artifact_id), configuration_digest=tokenizer.digest,
                vocabulary_size=tokenizer.vocab_size, special_tokens=dict(SPECIAL_TOKEN_NAMES),
                chat_template="", compatibility=compatibility,
            )
    except IntegrityError:
        raise ValueError("A tokenizer with this name was registered concurrently; retry.") from None
    return {"tokenizer": version, "artifact": artifact, "summary": tokenizer_summary(tokenizer)}


def publish_bpe_tokenizer(text: str, *, name: str, tenant_id: Any, project_id: Any,
                          vocab_size: int = 512, min_frequency: int = 2) -> dict[str, Any]:
    """Train the bounded BPE tokenizer on plain text and publish it as a stored TokenizerVersion."""
    if type(vocab_size) is not int or not MIN_VOCAB <= vocab_size <= MAX_VOCAB:
        raise ValueError(f"vocab_size must be an integer from {MIN_VOCAB} to {MAX_VOCAB}.")
    if type(min_frequency) is not int or not 2 <= min_frequency <= 1_000_000:
        raise ValueError("min_frequency must be an integer from 2 to 1,000,000.")
    if not isinstance(text, str):
        raise ValueError("Training text must be a string.")
    if len(text.encode("utf-8")) > MAX_TEXT_BYTES:
        raise ValueError(f"Training text is larger than the {MAX_TEXT_BYTES}-byte bounded BPE trainer limit.")
    tokenizer = train_bpe(text, vocab_size=vocab_size, min_frequency=min_frequency)
    return publish_bpe_artifact(tokenizer, name=name, tenant_id=tenant_id, project_id=project_id)


def read_registered_tokenizer(version: TokenizerVersion) -> tuple[dict[str, Any], BPETokenizer, Artifact]:
    """Load and verify a registered tokenizer's stored artifact against its pinned digest and size."""
    if not version.artifact_manifest_id:
        raise ValueError("Tokenizer has no stored artifact.")
    try:
        artifact = Artifact.all_objects.get(tenant_id=version.tenant_id, artifact_id=version.artifact_manifest_id)
    except (Artifact.DoesNotExist, ValueError, TypeError):
        raise ValueError("Tokenizer artifact is unavailable.") from None
    if artifact.state != Artifact.State.COMMITTED or artifact.storage_location_id != "local" or artifact.object_version is not None:
        raise ValueError("Tokenizer artifact is not a committed local artifact.")
    compatibility = version.compatibility if isinstance(version.compatibility, dict) else {}
    if (artifact.sha256 != compatibility.get("artifact_sha256")
            or artifact.byte_size != compatibility.get("artifact_byte_size")):
        raise ValueError("Tokenizer artifact metadata does not match the registered tokenizer.")
    try:
        raw = _read_verified_input(artifact, artifact_storage_backend())
    except Exception as exc:
        raise ValueError(f"Tokenizer artifact could not be verified: {exc}") from None
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise ValueError("Tokenizer artifact is not valid JSON.") from None
    try:
        tokenizer = load_tokenizer(payload)
    except ValueError as exc:
        raise ValueError(f"Tokenizer artifact is invalid: {exc}") from None
    if tokenizer.digest != version.configuration_digest:
        raise ValueError("Tokenizer artifact digest does not match the registered configuration digest.")
    if tokenizer.vocab_size != version.vocabulary_size:
        raise ValueError("Tokenizer artifact vocabulary size does not match the registered tokenizer.")
    if compatibility.get("tokenizer_digest") not in (None, tokenizer.digest):
        raise ValueError("Tokenizer compatibility digest does not match the artifact.")
    return payload, tokenizer, artifact


__all__ = [
    "MAX_NAME", "SPECIAL_TOKEN_NAMES", "publish_bpe_artifact", "publish_bpe_tokenizer", "read_registered_tokenizer",
]
