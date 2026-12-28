"""Password protection for backups.

A folder of protected backups has one random 32-byte master key. The key is
kept in the folder, wrapped with a key made from the person's password (scrypt).
Every file is encrypted with its own key, derived from the master key and a
random salt in the file's header, in 1 MiB AES-256-GCM blocks. A block's nonce
holds its number and whether it is the last one, so a block that was changed,
moved, repeated or cut off is refused. What a file is for ("database",
"manifest", ...) is part of its key, so one file cannot stand in for another.

The password itself is never written anywhere. All primitives come from the
``cryptography`` library.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import os
from typing import BinaryIO, Iterator

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt

from modelanvil.ops.workspace_backup import BackupError, WrongPassword

MAGIC = b'MABACKUP1'
SALT_BYTES = 16
TAG_BYTES = 16
BLOCK = 1024 * 1024
MINIMUM_PASSWORD = 10
# About 128 MB and a third of a second for each guess.
SCRYPT = {'n': 2 ** 17, 'r': 8, 'p': 1}
# A folder that asks for more than this is damaged or hostile: it could exhaust the computer's memory.
SCRYPT_LIMITS = {'n': 2 ** 18, 'r': 8, 'p': 4}


def check_new_password(password: str) -> str:
    if len(password) < MINIMUM_PASSWORD:
        raise BackupError(f'Use a backup password of at least {MINIMUM_PASSWORD} characters.')
    return password


def _wrapping_key(password: str, salt: bytes, n: int, r: int, p: int) -> bytes:
    return Scrypt(salt=salt, length=32, n=n, r=r, p=p).derive(password.encode('utf-8'))


def wrap_new_key(password: str) -> tuple[bytes, dict]:
    """A new master key, and what to keep in the folder so the password can open it again."""
    check_new_password(password)
    master, salt, nonce = os.urandom(32), os.urandom(SALT_BYTES), os.urandom(12)
    wrapped = AESGCM(_wrapping_key(password, salt, **SCRYPT)).encrypt(nonce, master, MAGIC)
    return master, {'kdf': 'scrypt', **SCRYPT, 'salt': base64.b64encode(salt).decode(),
                    'nonce': base64.b64encode(nonce).decode(), 'wrapped_key': base64.b64encode(wrapped).decode()}


def unwrap_key(password: str, header: dict) -> bytes:
    try:
        cost = {name: header[name] for name in ('n', 'r', 'p')}
        if header.get('kdf') != 'scrypt' or any(type(value) is not int or not 1 <= value <= SCRYPT_LIMITS[name] for name, value in cost.items()):
            raise ValueError
        salt, nonce, wrapped = (base64.b64decode(header[name], validate=True) for name in ('salt', 'nonce', 'wrapped_key'))
        if len(salt) != SALT_BYTES or len(nonce) != 12 or len(wrapped) != 32 + TAG_BYTES:
            raise ValueError
        key = _wrapping_key(password, salt, **cost)
    except (KeyError, TypeError, ValueError):
        raise BackupError('The password details of this backup folder are damaged.') from None
    try:
        return AESGCM(key).decrypt(nonce, wrapped, MAGIC)
    except InvalidTag:
        raise WrongPassword('That password does not open these backups. Nothing was changed.') from None


def _derive(master: bytes, salt: bytes, purpose: str) -> bytes:
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=salt, info=b'modelanvil-backup:' + purpose.encode()).derive(master)


def object_name(master: bytes, sha256: str) -> str:
    """The name a stored file gets in a protected folder. The plain hash would show which public files a person has."""
    return hmac.new(_derive(master, b'', 'object-names'), sha256.encode(), hashlib.sha256).hexdigest()


def encrypted_size(size: int) -> int:
    blocks = max(1, -(-size // BLOCK))
    return len(MAGIC) + SALT_BYTES + size + blocks * TAG_BYTES


def _nonce(number: int, last: bool) -> bytes:
    return number.to_bytes(11, 'big') + (b'\x01' if last else b'\x00')


def _with_last(blocks: Iterator[bytes]) -> Iterator[tuple[bytes, bool]]:
    """Regroup into full blocks, and say which one is the last (an empty file has one empty block)."""
    pending = bytearray()
    for part in blocks:
        pending += part
        while len(pending) > BLOCK:
            yield bytes(pending[:BLOCK]), False
            del pending[:BLOCK]
    yield bytes(pending), True


def encrypt(master: bytes, purpose: str, blocks: Iterator[bytes]) -> Iterator[bytes]:
    salt = os.urandom(SALT_BYTES)
    box = AESGCM(_derive(master, salt, purpose))
    yield MAGIC + salt
    for number, (block, last) in enumerate(_with_last(blocks)):
        yield box.encrypt(_nonce(number, last), block, None)


def decrypt(master: bytes, purpose: str, stream: BinaryIO, name: str) -> Iterator[bytes]:
    """The original bytes. Raises before yielding any block that is not exactly what was written."""
    def refuse():
        raise BackupError(f'{name} in the backup is damaged, cut short or was changed.') from None

    header = stream.read(len(MAGIC) + SALT_BYTES)
    if len(header) != len(MAGIC) + SALT_BYTES or not header.startswith(MAGIC):
        refuse()
    box = AESGCM(_derive(master, header[len(MAGIC):], purpose))
    number, block = 0, stream.read(BLOCK + TAG_BYTES)
    while True:
        following = stream.read(BLOCK + TAG_BYTES)
        try:
            yield box.decrypt(_nonce(number, not following), block, None)
        except (InvalidTag, ValueError):
            refuse()
        if not following:
            return
        number, block = number + 1, following
