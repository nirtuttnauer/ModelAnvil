"""Loading a model copies its verified files into a temporary folder first. These helpers keep those copies from
filling the disk: they are written one at a time, only when they fit with room to spare, and copies left behind by
a stopped process are removed.

A nearly full disk fails with a message that says what it is and how much room is needed, instead of looking like a
broken or missing model file.
"""
from __future__ import annotations

import contextlib
import errno
import os
from pathlib import Path
import shutil
import stat
import tempfile
import time

from modelanvil import file_location

FULL = {errno.ENOSPC, getattr(errno, 'EDQUOT', errno.ENOSPC)}
# Room left for everything else on the computer. A small model asks for no more than its own size again.
KEEP_FREE = 2 * 10**9
# Only folders with this prefix are ever cleaned up. Every process that makes one holds a lock on it while it lives.
PREFIX = 'modelanvil-copy-'
SETTLE_SECONDS = 60
WAIT_SECONDS = 600


def temporary_folder() -> Path:
    """Where model copies go: beside the model files when the person keeps those on another drive, else the system's folder."""
    from django.conf import settings
    folder = settings.MODELANVIL_TEMPORARY_FOLDER
    if folder is None:
        return Path(tempfile.gettempdir())
    file_location.require(settings.MODELANVIL_FILES_FOLDER)
    folder.mkdir(exist_ok=True)
    return folder


def message(needed: int, folder) -> str:
    return (f'Not enough free disk space to load the model: it needs about {needed / 1e9:.1f} GB in a temporary folder '
            f'({Path(folder).parent}), and {min(needed, KEEP_FREE) / 1e9:.1f} GB must stay free. Free up space and try again.')


def require(needed: int, folder) -> None:
    """Refuse before copying when the files cannot fit with room to spare."""
    if shutil.disk_usage(folder).free < needed + min(needed, KEEP_FREE):
        raise ValueError(message(needed, folder))


def is_full(exc: OSError) -> bool:
    return exc.errno in FULL


def _try_lock(descriptor) -> bool:
    if os.name == 'nt':
        import msvcrt
        lock = lambda: msvcrt.locking(descriptor, msvcrt.LK_NBLCK, 1)  # noqa: E731
    else:
        import fcntl
        lock = lambda: fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)  # noqa: E731
    try:
        lock()
    except OSError:
        return False
    return True


@contextlib.contextmanager
def copying(needed: int, folder):
    """Hold this while writing a copy: one at a time on this computer, so the free space seen here is really free."""
    owner = os.getuid() if hasattr(os, 'getuid') else 'user'
    path = Path(tempfile.gettempdir()) / f'modelanvil-copying-{owner}.lock'
    try:
        descriptor = os.open(path, os.O_CREAT | os.O_RDWR | getattr(os, 'O_NOFOLLOW', 0), 0o600)
    except OSError as exc:
        if is_full(exc):
            raise ValueError(message(needed, folder)) from None
        raise ValueError(f'The temporary folder {path.parent} cannot be used: {exc.strerror}.') from None
    try:
        deadline = time.monotonic() + WAIT_SECONDS
        while not _try_lock(descriptor):
            if time.monotonic() > deadline:
                raise ValueError('Another model is still being copied on this computer. Try again when it finishes.')
            time.sleep(0.05)
        remove_leftovers()
        require(needed, folder)
        yield
    finally:
        os.close(descriptor)  # Also releases the lock; the system does the same if the process dies.


@contextlib.contextmanager
def model_folder(kind: str):
    """A private temporary folder for one model copy, locked while in use so nothing else takes it for a leftover."""
    with tempfile.TemporaryDirectory(prefix=f'{PREFIX}{kind}-', dir=temporary_folder()) as temp:
        if os.name == 'nt':  # Windows cannot lock a folder; leftovers are not cleaned up there.
            yield Path(temp)
            return
        descriptor = os.open(temp, os.O_RDONLY)
        try:
            _try_lock(descriptor)
            yield Path(temp)
        finally:
            os.close(descriptor)


def remove_leftovers() -> int:
    """Delete model copies whose process is gone (a stopped or crashed run cannot delete its own)."""
    if os.name == 'nt':
        return 0
    removed = 0
    for path in temporary_folder().glob(f'{PREFIX}*'):
        try:
            descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        except OSError:
            continue
        try:
            info = os.fstat(descriptor)
            # A folder made a moment ago may not be locked yet.
            if (stat.S_ISDIR(info.st_mode) and info.st_uid == os.getuid()
                    and time.time() - info.st_mtime > SETTLE_SECONDS and _try_lock(descriptor)):
                shutil.rmtree(path, ignore_errors=True)
                removed += 1
        finally:
            os.close(descriptor)
    return removed
