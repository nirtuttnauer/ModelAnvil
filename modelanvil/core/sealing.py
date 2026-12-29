"""Saved credentials, encrypted. The one place that turns a secret into ciphertext and back.

Each kind of credential has its own purpose, so ciphertext of one kind opens as no other. The ways a key is made differ
because values saved by earlier versions must still open: never change one, add another.

Values are sealed with the current key only. They are opened with the current key or an earlier one, so connections keep
working while a key is being changed (core/change_key.py).
"""
from __future__ import annotations

import base64
import hashlib
from functools import lru_cache

from cryptography.fernet import Fernet, InvalidToken
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from modelanvil.core.installation_secrets import sealing_material

TOOL_SERVER, HUB_ACCOUNT, OPENCODE_KEY = 'tool-server', 'hub-account', 'opencode-key'
_DERIVE = {
    TOOL_SERVER: lambda material, scope: HKDF(algorithm=hashes.SHA256(), length=32, salt=b'modelanvil-remote-mcp',
                                              info=b'remote-mcp-credentials-v1').derive(material.encode()),
    HUB_ACCOUNT: lambda material, scope: hashlib.sha256(b'modelanvil.hub-credential.v1:' + material.encode()).digest(),
    # The project is part of the key, so one project's sealed text opens for no other.
    OPENCODE_KEY: lambda material, scope: hashlib.sha256(':'.join(('modelanvil.opencode-key.v1', *scope, material)).encode()).digest(),
}


@lru_cache(maxsize=32)
def _box(purpose: str, scope: tuple, material: str) -> Fernet:
    return Fernet(base64.urlsafe_b64encode(_DERIVE[purpose](material, scope)))


def earlier_materials() -> list[str]:
    """What values may still be sealed with: the operator's old keys, those of a change under way, and the main secret."""
    from django.conf import settings

    from modelanvil.core import installation_keys
    found = [*settings.MODELANVIL_OLD_SECRETS_KEYS, *installation_keys.read().get('earlier', []), settings.SECRET_KEY]
    return [material for material in dict.fromkeys(found) if material]


def seal(purpose: str, text: str, scope=()) -> str:
    return _box(purpose, tuple(str(part) for part in scope), sealing_material()).encrypt(text.encode()).decode()


def unseal_with(materials, purpose: str, token: str, scope=()) -> str | None:
    """The value, opened with the first of ``materials`` that fits, or None."""
    for material in materials:
        try:
            return _box(purpose, tuple(str(part) for part in scope), material).decrypt(token.encode()).decode()
        except (InvalidToken, ValueError):
            continue
    return None


def unseal(purpose: str, token: str, scope=()) -> str | None:
    """The value, or None when no key of this installation opens it."""
    try:
        current = [sealing_material()]
    except ValueError:  # an example secret, which seals nothing
        current = []
    return unseal_with([*current, *earlier_materials()], purpose, token, scope)
