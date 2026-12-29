"""Control-plane key handling for signed remote checkpoint pointers."""
from __future__ import annotations

import base64
import binascii
from typing import Any, Mapping

from django.conf import settings

from modelanvil.compute.remote_gpu import (
    RemoteGPUError,
    checkpoint_key_id,
    derive_checkpoint_key,
    sign_checkpoint_ref,
)


def checkpoint_private_key() -> bytes:
    from modelanvil.core import installation_keys

    configured = getattr(settings, "MODELANVIL_CHECKPOINT_SIGNING_KEY", "") or installation_keys.read().get("checkpoint", "")
    if not configured:
        return derive_checkpoint_key(settings.SECRET_KEY.encode())
    try:
        key = base64.b64decode(configured, validate=True)
    except (ValueError, binascii.Error):
        raise RemoteGPUError("checkpoint_key_invalid") from None
    if len(key) != 32:
        raise RemoteGPUError("checkpoint_key_invalid")
    return key


def checkpoint_public_key() -> bytes:
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    key = Ed25519PrivateKey.from_private_bytes(checkpoint_private_key())
    return key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)


def checkpoint_verification_config() -> dict[str, str]:
    public = checkpoint_public_key()
    return {
        "checkpoint_public_key": base64.urlsafe_b64encode(public).decode().rstrip("="),
        "checkpoint_key_id": checkpoint_key_id(public),
    }


def sign_remote_checkpoint(body: Mapping[str, Any]) -> dict[str, Any]:
    return sign_checkpoint_ref(body, checkpoint_private_key())
