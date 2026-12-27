"""Encrypt the credentials ModelAnvil holds for remote MCP servers.

Values are sealed with Fernet (AES-128-CBC plus HMAC-SHA256). The key is derived
with HKDF from ``MODELANVIL_SECRETS_KEY`` when it is set, otherwise from
``SECRET_KEY``. Set ``MODELANVIL_SECRETS_KEY`` so that rotating the Django secret
does not lock stored connections; changing either key means people sign in again.
"""
from __future__ import annotations

import base64
import json
from functools import lru_cache

from cryptography.fernet import Fernet, InvalidToken
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from modelanvil.core.installation_secrets import sealing_material


class SecretUnavailable(ValueError):
    pass


@lru_cache(maxsize=4)
def _fernet(material: str) -> Fernet:
    key = HKDF(algorithm=hashes.SHA256(), length=32, salt=b"modelanvil-remote-mcp",
               info=b"remote-mcp-credentials-v1").derive(material.encode())
    return Fernet(base64.urlsafe_b64encode(key))


def _box(material: str = "") -> Fernet:
    return _fernet(material or sealing_material())


def seal(values: dict) -> str:
    """Return ciphertext for a JSON object of secrets (empty object gives an empty string)."""
    values = {k: v for k, v in values.items() if v}
    if not values:
        return ""
    return _box().encrypt(json.dumps(values, separators=(",", ":")).encode()).decode()


def unseal(token: str, *, material: str = "") -> dict:
    """The sealed object. ``material`` opens values sealed with an earlier secret."""
    if not token:
        return {}
    try:
        return json.loads(_box(material).decrypt(token.encode()))
    except (InvalidToken, ValueError) as exc:
        raise SecretUnavailable("Stored credentials can't be read with this installation's key. Sign in again.") from exc
