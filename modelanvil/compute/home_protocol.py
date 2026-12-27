"""Shared rules for training on another computer at home (experimental).

One computer (the *helper*) runs a small HTTPS service on the local network. Another
ModelAnvil (the *main* computer) pairs with it once and then sends it training jobs:
verified model files, tokenized examples and a trainer spec. The helper runs the same
``scale/trainer.py`` the main computer would run and streams its events back. Datasets,
checkpoints and the finished model stay in the main computer's storage.

Pairing binds the TLS certificate: the code the helper shows starts with part of its
certificate fingerprint, so a machine in the middle cannot present its own certificate,
and ends with a one-time secret that proves the person read the code off the helper's
screen. After pairing, the main computer pins the full fingerprint and sends a bearer
token on every request.

Nothing here imports Django, so the helper and tests can use it on their own.
"""
from __future__ import annotations

import hashlib
import hmac
import ipaddress
import secrets
from pathlib import Path

PROTOCOL = 1
DEFAULT_PORT = 47870
DISCOVERY_PORT = 47871
DISCOVERY_PROBE = b'MODELANVIL-HOME-DISCOVER-1'
DISCOVERY_REPLY = b'MODELANVIL-HOME-HELPER-1 '
# Crockford base32 without I, L, O and U, so codes are easy to read aloud and type.
ALPHABET = '0123456789ABCDEFGHJKMNPQRSTVWXYZ'
FINGERPRINT_CHARS = 11  # 55 bits of the certificate fingerprint: too many to grind a matching certificate
SECRET_CHARS = 5       # 25 bits of one-time secret; the helper allows a few tries per code
CODE_SECONDS = 600
MAX_PAIR_ATTEMPTS = 5
# After this many codes in a row are used up by wrong guesses, pairing pauses until helper mode restarts.
MAX_FAILED_CODES = 3
TRAINER_FILES = ('trainer.py', 'planner.py')
# Spec fields that hold paths. The main computer sends them relative to the job folder.
PATH_FIELDS = ('model_dir', 'train_path', 'validation_path', 'output_dir', 'resume_dir', 'checkpoint_dir')
# Fields no job may carry. Starting from another adapter was an experiment and is not part of home training.
REFUSED_FIELDS = ('init_adapter_dir',)


def encode(raw: bytes, chars: int) -> str:
    value = int.from_bytes(raw, 'big')
    bits = len(raw) * 8
    out = []
    for index in range(chars):
        shift = bits - 5 * (index + 1)
        out.append(ALPHABET[(value >> shift) & 31] if shift >= 0 else ALPHABET[(value << -shift) & 31])
    return ''.join(out)


def fingerprint(der: bytes) -> str:
    return hashlib.sha256(der).hexdigest()


def fingerprint_part(hex_fingerprint: str) -> str:
    return encode(bytes.fromhex(hex_fingerprint), FINGERPRINT_CHARS)


def new_secret() -> str:
    return ''.join(secrets.choice(ALPHABET) for _ in range(SECRET_CHARS))


def pairing_code(hex_fingerprint: str, secret: str) -> str:
    raw = fingerprint_part(hex_fingerprint) + secret
    return '-'.join(raw[i:i + 4] for i in range(0, len(raw), 4))


def normalize_code(code: str) -> str:
    """Accept lower case, spaces and dashes, and the letters people mix up (O for 0, I/L for 1)."""
    table = str.maketrans({'O': '0', 'I': '1', 'L': '1', 'U': 'V'})
    cleaned = ''.join(ch for ch in str(code).upper() if ch.isalnum()).translate(table)
    if len(cleaned) != FINGERPRINT_CHARS + SECRET_CHARS or any(ch not in ALPHABET for ch in cleaned):
        raise ValueError(f'Enter the {FINGERPRINT_CHARS + SECRET_CHARS}-character code shown on the other computer.')
    return cleaned


def split_code(code: str) -> tuple[str, str]:
    cleaned = normalize_code(code)
    return cleaned[:FINGERPRINT_CHARS], cleaned[FINGERPRINT_CHARS:]


def secrets_match(expected: str, given: str) -> bool:
    return hmac.compare_digest(expected.encode(), given.encode())


def token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def trainer_digest(directory: Path | None = None) -> str:
    """The trainer code both computers must share, so a run gives the same result on either."""
    root = directory or Path(__file__).resolve().parent.parent / 'runners' / 'training' / 'scale'
    return hashlib.sha256(b''.join((root / name).read_bytes() for name in TRAINER_FILES)).hexdigest()


def local_address(host: str) -> bool:
    """Only loopback, private and link-local addresses: a home network, never the internet."""
    try:
        address = ipaddress.ip_address(host.split('%')[0])
    except ValueError:
        return False
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped:
        address = address.ipv4_mapped
    return address.is_loopback or address.is_private or address.is_link_local


def check_spec(spec: dict) -> None:
    """Refuse options that home training does not offer, on the computer that sends and the one that runs."""
    for field in REFUSED_FIELDS:
        if spec.get(field) is not None:
            raise ValueError('Starting a run from another adapter is not supported.')


def relative_path(value: str) -> str:
    """A path inside the job folder: no absolute paths, no '..'."""
    if not isinstance(value, str) or not value or len(value) > 400:
        raise ValueError('Paths must be short relative paths.')
    parts = Path(value).parts
    if Path(value).is_absolute() or '\\' in value or any(part in ('..', '') for part in parts) or ':' in value:
        raise ValueError('Paths must stay inside the job folder.')
    return Path(*parts).as_posix()
