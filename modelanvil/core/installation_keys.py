"""The keys an installation may change by itself, in one private file: ``<MODELANVIL_HOME>/installation-keys``.

``connections``  what saved connections are sealed with (core/sealing.py)
``earlier``      what they were sealed with before. Only filled while a change is under way.
``passport``, ``checkpoint``   the seeds that sign model passports and remote checkpoints, base64 of 32 bytes

A part that is missing falls back to the main secret, as in installations from before this file. ModelAnvil makes the file
only where it also made the main secret (``secret-key`` beside it). An operator's settings always win, and there ModelAnvil
cannot change a key by itself. Running programs read the file again when it changes, so a change needs no restart to be safe.

Settings import this module, so it must not import Django models.
"""
from __future__ import annotations

import json
import os
import secrets
import time
from pathlib import Path

from modelanvil.core.installation_secrets import SECRET_FILE

KEYS_FILE = 'installation-keys'
TEXTS = ('connections', 'passport', 'checkpoint')
_seen: dict[Path, tuple] = {}


class KeysUnreadable(ValueError):
    """The file is there but damaged. Going on without it would seal new values with another key."""


def locate(home: Path, secret: str, *, command: str = '') -> Path | None:
    """The file in use, or None where the operator's settings hold the keys."""
    path = home / KEYS_FILE
    if command == 'test':  # a test run never touches the keys of the checkout it runs in
        return None
    if path.exists():
        return path
    try:
        return path if (home / SECRET_FILE).read_text(encoding='utf-8').strip() == secret else None
    except OSError:
        return None


def new_key() -> str:
    return secrets.token_urlsafe(50)


def prepare(home: Path) -> None:
    """Give a new installation a key of its own for saved connections. Call it before the main secret is made."""
    home.mkdir(parents=True, exist_ok=True)
    if (home / SECRET_FILE).exists() or (home / 'modelanvil.db').exists():
        return
    try:
        with os.fdopen(os.open(home / KEYS_FILE, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), 'w', encoding='utf-8') as file:
            json.dump({'connections': new_key()}, file)
    except FileExistsError:
        pass


def _parse(path: Path) -> dict:
    for attempt in range(20):  # another process may be writing its first version
        try:
            value = json.loads(path.read_text(encoding='utf-8'))
            break
        except FileNotFoundError:
            return {}
        except (OSError, ValueError) as exc:
            if attempt == 19:
                raise KeysUnreadable(f'ModelAnvil could not read {path} ({type(exc).__name__}). Put back a copy of it.') from None
            time.sleep(0.05)
    if (not isinstance(value, dict) or any(not isinstance(value.get(name, ''), str) for name in TEXTS)
            or not isinstance(value.get('earlier', []), list) or not all(isinstance(key, str) for key in value.get('earlier', []))):
        raise KeysUnreadable(f'{path} is damaged. Put back a copy of it.')
    return value


def read(path: Path | None = None) -> dict:
    from django.conf import settings
    path = path or settings.MODELANVIL_KEYS_FILE
    if path is None:
        return {}
    try:
        found = path.stat()
        stamp = (found.st_mtime_ns, found.st_size, found.st_ino)
    except FileNotFoundError:
        return {}
    except OSError as exc:
        raise KeysUnreadable(f'ModelAnvil could not read {path} ({type(exc).__name__}).') from None
    if path not in _seen or _seen[path][0] != stamp:
        _seen[path] = (stamp, _parse(path))
    return dict(_seen[path][1])


def write_private(path: Path, text: str) -> None:
    """Replace the file in one step: after a crash it holds the old text or the new one, never half of either."""
    temporary = path.with_name(f'{path.name}.{secrets.token_hex(4)}.tmp')
    try:
        with os.fdopen(os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), 'w', encoding='utf-8') as file:
            file.write(text)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write(values: dict, path: Path | None = None) -> None:
    from django.conf import settings
    path = path or settings.MODELANVIL_KEYS_FILE
    write_private(path, json.dumps({name: value for name, value in values.items() if value}, sort_keys=True))
    _seen.pop(path, None)
