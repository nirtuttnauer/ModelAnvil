"""The backup folder: stored files kept once by their hash, and one folder for each backup.

::

    modelanvil-backups.json      what this folder is, and how to open it when it has a password
    objects/ab/ab12...           stored files, shared by all backups in the folder
    backups/<time>-<id>/         one finished backup: manifest, database, and secrets when protected

Everything is written under a ``.partial-`` name first and renamed when it is
complete, so a file or backup with its final name is a whole one.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import shutil
import time
from pathlib import Path
from typing import Callable, Iterable, Iterator

from modelanvil.ops.workspace_backup import BackupCancelled, BackupError, crypto

STORE_FORMAT, STORE_VERSION = 'modelanvil.workspace-backups', 1
MARKER = 'modelanvil-backups.json'
PARTIAL = '.partial-'
BLOCK = 1024 * 1024
STALE_PARTIAL_SECONDS = 24 * 60 * 60
READ_AGAIN_SECONDS = 30 * 24 * 60 * 60
MANIFEST_LIMIT = 256 * 1024 * 1024
BACKUP_ID = re.compile(r'^\d{8}T\d{6}Z-[0-9a-f]{8}$')
SHA256 = re.compile(r'^[0-9a-f]{64}$')


def new_backup_id(now: float | None = None) -> str:
    return time.strftime('%Y%m%dT%H%M%SZ', time.gmtime(now)) + '-' + secrets.token_hex(4)


def read_blocks(stream, stop: Callable[[], bool] = lambda: False) -> Iterator[bytes]:
    while block := stream.read(BLOCK):
        if stop():
            raise BackupCancelled('Stopped. Nothing was lost: finished files are used again next time.')
        yield block


class Hashed:
    """Passes blocks through while adding up their SHA-256 and size."""

    def __init__(self, blocks: Iterable[bytes], progress: Callable[[int], None] = lambda size: None):
        self.blocks, self.progress, self.digest, self.size = blocks, progress, hashlib.sha256(), 0

    def __iter__(self) -> Iterator[bytes]:
        for block in self.blocks:
            self.digest.update(block)
            self.size += len(block)
            self.progress(len(block))
            yield block

    @property
    def sha256(self) -> str:
        return self.digest.hexdigest()


def private_folder(path: Path) -> None:
    """Create a folder, and every missing one above it, that only its owner can open. Existing folders keep their mode."""
    missing = []
    while not path.exists():
        missing.append(path)
        path = path.parent
    for folder in reversed(missing):
        folder.mkdir(mode=0o700, exist_ok=True)


def write_private(path: Path, blocks: Iterable[bytes], *, verify: Callable[[], None] = lambda: None) -> None:
    """Write a new file only its owner can read. It gets its name after ``verify`` accepted what was written."""
    private_folder(path.parent)
    temporary = path.with_name(f'{PARTIAL}{secrets.token_hex(8)}')
    try:
        with os.fdopen(os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, 'O_BINARY', 0), 0o600), 'wb') as file:
            for block in blocks:
                file.write(block)
            file.flush()
            os.fsync(file.fileno())
        verify()
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _json(path: Path, limit: int = 65536) -> dict:
    with path.open('rb') as file:
        raw = file.read(limit + 1)
    value = json.loads(raw) if len(raw) <= limit else None
    if not isinstance(value, dict):
        raise ValueError('not an object')
    return value


class Store:
    """One backup folder, opened with its password when it has one."""

    def __init__(self, root: Path, master: bytes | None):
        self.root, self.master = root, master

    @property
    def protected(self) -> bool:
        return self.master is not None

    # -- opening ---------------------------------------------------------
    @staticmethod
    def describe(root: Path) -> dict | None:
        """The folder's marker, None when the folder has no backups, or an error when it can't be read."""
        try:
            marker = _json(Path(root) / MARKER)
        except FileNotFoundError:
            return None
        except (OSError, ValueError):
            raise BackupError(f'{Path(root) / MARKER} could not be read, so this backup folder cannot be opened.') from None
        if marker.get('format') != STORE_FORMAT:
            raise BackupError(f'{root} is not a ModelAnvil backup folder.')
        if type(marker.get('version')) is not int or marker['version'] > STORE_VERSION:
            raise BackupError('This backup folder was made by a newer version of ModelAnvil. Update ModelAnvil first.')
        return marker

    @classmethod
    def open(cls, root: Path, password: str | None = None) -> 'Store':
        root = Path(root)
        marker = cls.describe(root)
        if marker is None:
            raise BackupError(f'There is no ModelAnvil backup in {root}.')
        encryption = marker.get('encryption')
        if encryption is None:
            if password:
                raise BackupError('The backups in this folder have no password. Leave the password empty, or choose another folder.')
            return cls(root, None)
        if not isinstance(encryption, dict):
            raise BackupError('The password details of this backup folder are damaged.')
        if not password:
            raise BackupError('The backups in this folder are protected. Enter their password.')
        return cls(root, crypto.unwrap_key(password, encryption))

    @classmethod
    def open_or_create(cls, root: Path, password: str | None = None) -> 'Store':
        root = Path(root)
        if cls.describe(root) is not None:
            return cls.open(root, password)
        if root.exists() and (not root.is_dir() or any(entry.name not in ('.DS_Store', 'desktop.ini') for entry in root.iterdir())):
            raise BackupError(f'{root} already holds other files. Choose an empty or new folder for backups.')
        master, encryption = crypto.wrap_new_key(password) if password else (None, None)
        try:
            private_folder(root)
            marker = {'format': STORE_FORMAT, 'version': STORE_VERSION, 'created_at': int(time.time()), 'encryption': encryption}
            write_private(root / MARKER, [json.dumps(marker, indent=2).encode()])
        except OSError as error:
            raise BackupError(f'Could not write to {root}: {error.strerror or type(error).__name__}.') from None
        return cls(root, master)

    # -- files -----------------------------------------------------------
    def seal(self, purpose: str, blocks: Iterable[bytes]) -> Iterable[bytes]:
        return crypto.encrypt(self.master, purpose, iter(blocks)) if self.protected else blocks

    def read(self, path: Path, purpose: str, name: str, stop: Callable[[], bool] = lambda: False) -> Iterator[bytes]:
        """The original bytes of a file in the store. Protected files are checked block by block."""
        try:
            with path.open('rb') as file:
                if self.protected:
                    for block in crypto.decrypt(self.master, purpose, file, name):
                        if stop():
                            raise BackupCancelled('Stopped.')
                        yield block
                else:
                    yield from read_blocks(file, stop)
        except FileNotFoundError:
            raise BackupError(f'{name} is missing from the backup.') from None
        except OSError as error:
            raise BackupError(f'{name} could not be read from the backup: {error.strerror or type(error).__name__}.') from None

    def stored_size(self, size: int) -> int:
        return crypto.encrypted_size(size) if self.protected else size

    def object_path(self, sha256: str) -> Path:
        name = crypto.object_name(self.master, sha256) if self.protected else sha256
        return self.root / 'objects' / name[:2] / name

    def has_object(self, sha256: str, size: int) -> bool:
        try:
            return self.object_path(sha256).stat().st_size == self.stored_size(size)
        except OSError:
            return False

    def due_again(self, sha256: str, now: float | None = None) -> bool:
        """Whether a stored file was last read or written more than a month ago. Its modification time says when."""
        return self.object_path(sha256).stat().st_mtime < (now or time.time()) - READ_AGAIN_SECONDS

    def still_good(self, sha256: str, size: int, stop: Callable[[], bool], progress: Callable[[int], None]) -> bool:
        """Read a stored file back. Disks and synchronised folders can damage a file without changing its size."""
        content = Hashed(self.read_object(sha256, 'A stored file', stop), progress)
        try:
            for _ in content:
                pass
        except BackupCancelled:
            raise
        except BackupError:
            return False
        if content.sha256 != sha256 or content.size != size:
            return False
        try:
            os.utime(self.object_path(sha256))
        except OSError:
            pass  # a drive that refuses this is only read more often
        return True

    def add_object(self, sha256: str, size: int, blocks: Iterable[bytes], name: str) -> None:
        """Copy one stored file, refusing it when its bytes are not the ones that were recorded."""
        source = Hashed(blocks)

        def verify():
            if source.sha256 != sha256 or source.size != size:
                raise BackupError(f'The stored file {name} is not what ModelAnvil saved: its content changed on this computer. '
                                  'The backup stopped, so that it does not replace a good copy.')

        write_private(self.object_path(sha256), self.seal('object', source), verify=verify)

    def read_object(self, sha256: str, name: str, stop: Callable[[], bool] = lambda: False) -> Iterator[bytes]:
        return self.read(self.object_path(sha256), 'object', name, stop)

    # -- backups ---------------------------------------------------------
    @property
    def extension(self) -> str:
        return '.enc' if self.protected else ''

    def backup_dir(self, backup_id: str) -> Path:
        if not BACKUP_ID.match(backup_id or ''):
            raise BackupError('That is not the name of a backup.')
        return self.root / 'backups' / backup_id

    def list(self) -> list[str]:
        """Finished backups, newest first."""
        try:
            names = [entry.name for entry in (self.root / 'backups').iterdir() if BACKUP_ID.match(entry.name)]
        except FileNotFoundError:
            return []
        except OSError as error:
            raise BackupError(f'The backup folder could not be read: {error.strerror or type(error).__name__}.') from None
        return sorted(names, reverse=True)

    def write_manifest(self, directory: Path, manifest: dict) -> None:
        body = json.dumps(manifest, sort_keys=True)
        wrapped = json.dumps({'sha256': hashlib.sha256(body.encode()).hexdigest(), 'manifest': body}).encode()
        write_private(directory / f'manifest.json{self.extension}', self.seal('manifest', [wrapped]))

    def read_manifest(self, backup_id: str) -> dict:
        path = self.backup_dir(backup_id) / f'manifest.json{self.extension}'
        try:
            if path.stat().st_size > MANIFEST_LIMIT:
                raise BackupError('The list of contents of this backup is too large to be real.')
        except OSError:
            raise BackupError('This backup has no list of contents, so it was never finished or part of it is missing.') from None
        raw = b''.join(self.read(path, 'manifest', 'The list of contents'))
        try:
            wrapped = json.loads(raw)
            body = wrapped['manifest']
            if hashlib.sha256(body.encode()).hexdigest() != wrapped['sha256']:
                raise ValueError
            manifest = json.loads(body)
            if not isinstance(manifest, dict):
                raise ValueError
        except (KeyError, TypeError, ValueError, AttributeError):
            raise BackupError('The list of contents of this backup is damaged or was changed.') from None
        return manifest

    def remove_stale_partials(self, now: float | None = None) -> None:
        """Leftovers of a backup that was killed. Recent ones may belong to another computer's running backup."""
        oldest = (now or time.time()) - STALE_PARTIAL_SECONDS
        for pattern in (f'objects/*/{PARTIAL}*', f'backups/{PARTIAL}*'):
            for path in self.root.glob(pattern):
                try:
                    if path.lstat().st_mtime < oldest:
                        shutil.rmtree(path) if path.is_dir() and not path.is_symlink() else path.unlink()
                except OSError:
                    continue
