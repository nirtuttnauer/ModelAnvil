"""Decide whether a backup can be restored here, without changing anything.

Nothing in a backup is trusted: the list of contents is checked field by field,
paths must stay inside the workspace, every byte is hashed, and the database
has to agree with the list.
"""
from __future__ import annotations

import os
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path, PureWindowsPath
from typing import Callable

from modelanvil.ops.workspace_backup import BackupError, create
from modelanvil.ops.workspace_backup.store import SHA256, Hashed, Store, write_private

DAMAGED = 'The list of contents of this backup is damaged or was changed'


def _whole(value) -> bool:
    return type(value) is int and value >= 0


def _checked_path(path) -> bool:
    from modelanvil.artifacts.storage import LocalArtifactStorage
    if not isinstance(path, str) or '/' not in path or any(ord(character) < 32 for character in path) or len(path) > 1100:
        return False
    # On Windows a part such as "D:" points at another drive, and any other colon at a hidden stream of a file.
    if any(PureWindowsPath(part).drive or (os.name == 'nt' and ':' in part) for part in path.split('/')):
        return False
    tenant, key = path.split('/', 1)
    try:
        # The same rules the app uses for its own files: a workspace ID, then a path that can't leave its folder.
        return LocalArtifactStorage._tenant_id(tenant) == tenant and bool(LocalArtifactStorage._object_key(key))
    except ValueError:
        return False


def read_checked_manifest(store: Store, backup_id: str) -> dict:
    """The list of contents, when it is well formed and this version of ModelAnvil can restore it."""
    from modelanvil.version import current_version, is_newer
    manifest = store.read_manifest(backup_id)
    if manifest.get('format') != create.FORMAT:
        raise BackupError('This is not a ModelAnvil workspace backup.')
    newer = 'This backup was made by a newer version of ModelAnvil{}. Update ModelAnvil, then restore it.'
    app_version = manifest.get('app_version')
    if type(manifest.get('version')) is int and manifest['version'] > create.VERSION:
        raise BackupError(newer.format(f' ({app_version})' if isinstance(app_version, str) else ''))
    database, files, counts = manifest.get('database'), manifest.get('files'), manifest.get('row_counts')
    well_formed = (
        manifest.get('version') == create.VERSION and manifest.get('backup_id') == backup_id and _whole(manifest.get('created_at'))
        and isinstance(app_version, str) and manifest.get('protected') is store.protected
        and isinstance(database, dict) and _whole(database.get('size')) and isinstance(database.get('sha256'), str) and SHA256.match(database['sha256'])
        and isinstance(files, list) and all(
            isinstance(entry, dict) and set(entry) == {'path', 'sha256', 'size'} and _whole(entry['size'])
            and isinstance(entry['sha256'], str) and SHA256.match(entry['sha256']) and isinstance(entry['path'], str) for entry in files)
        and isinstance(counts, dict) and all(_whole(value) for value in counts.values())
        and all(isinstance(manifest.get(name), kind) for name, kind in (
            ('migrations', list), ('summary', dict), ('secrets', list), ('connections', list), ('reconnect', list), ('not_included', dict))))
    if not well_formed:
        raise BackupError(f'{DAMAGED}.')
    if any(name not in create.SECRET_FILES for name in manifest['secrets']):
        raise BackupError(f'{DAMAGED}.')
    if manifest['secrets'] and not store.protected:
        # ModelAnvil never writes one there. Somebody who knows the key could open every sign-in saved after the restore.
        raise BackupError('This backup has no password but brings a secret key, so it was changed by someone and was refused.')
    unsafe = next((entry['path'] for entry in files if not _checked_path(entry['path'])), None)
    if unsafe is not None:
        raise BackupError(f'This backup has a file with an unsafe name ({unsafe[:120]!r}), so it was refused.')
    # Two names that differ only in case would overwrite each other on macOS and Windows.
    if len({entry['path'].casefold() for entry in files}) != len(files):
        raise BackupError(f'{DAMAGED}: it lists the same file twice.')
    if is_newer(app_version, current_version()) or set(manifest['migrations']) - known_migrations():
        raise BackupError(newer.format(f' ({app_version})'))
    return manifest


def known_migrations() -> set[str]:
    """Every migration this version has, including ones that a squashed migration stands for."""
    from django.db.migrations.loader import MigrationLoader
    loader = MigrationLoader(None, load=False)
    loader.load_disk()
    known = set(loader.disk_migrations)
    for migration in loader.disk_migrations.values():
        known.update(migration.replaces)
    return {f'{app}.{name}' for app, name in known}


def verify_database(path: Path, manifest: dict) -> None:
    """The database copy is sound and holds exactly what the list of contents says."""
    problem = BackupError('The database in this backup does not match its list of contents, so the backup is damaged or was changed.')
    try:
        with closing(sqlite3.connect(f'{path.as_uri()}?mode=ro', uri=True)) as connection:
            if connection.execute('PRAGMA quick_check').fetchone() != ('ok',):
                raise problem
            details = create.describe_database(connection)
            files = create.committed_files(connection)
    except (sqlite3.DatabaseError, ValueError):
        raise problem from None
    key = lambda entry: entry['path']  # noqa: E731
    if (details['row_counts'] != manifest['row_counts'] or details['migrations'] != manifest['migrations']
            or sorted(files, key=key) != sorted(manifest['files'], key=key)):
        raise problem


def extract_database(store: Store, manifest: dict, target: Path, advance: Callable[[int], None], stop: Callable[[], bool]) -> None:
    source = store.backup_dir(manifest['backup_id']) / f'{create.DATABASE}{store.extension}'
    blocks = Hashed(store.read(source, 'database', 'The database', stop), advance)

    def verify():
        if (blocks.sha256, blocks.size) != (manifest['database']['sha256'], manifest['database']['size']):
            raise BackupError('The database in the backup is damaged, cut short or was changed.')

    write_private(target, blocks, verify=verify)
    verify_database(target, manifest)


def verified_object(store: Store, entry: dict, advance: Callable[[int], None], stop: Callable[[], bool]) -> tuple[Hashed, Callable[[], None]]:
    """A stored file's bytes, and the check to make once they were all read."""
    blocks = Hashed(store.read_object(entry['sha256'], entry['path'], stop), advance)

    def verify():
        if (blocks.sha256, blocks.size) != (entry['sha256'], entry['size']):
            raise BackupError(f'{entry["path"]} in the backup is damaged, cut short or was changed.')

    return blocks, verify


def resolve(store: Store, backup_id: str | None) -> str:
    """The newest backup when none is named."""
    names = store.list()
    if not names:
        raise BackupError('There is no finished backup in this folder.')
    if backup_id is None:
        return names[0]
    if backup_id not in names:
        raise BackupError(f'There is no backup named {backup_id} in this folder.')
    return backup_id


def check_backup(folder: Path, backup_id: str | None = None, *, password: str | None = None, home: Path | None = None,
                 progress: Callable[[str, int, int], None] = lambda stage, done, total: None,
                 stop: Callable[[], bool] = lambda: False) -> dict:
    """Read a whole backup and say what a restore would bring back. Raises with the reason when it can't be restored."""
    from django.conf import settings
    store = Store.open(folder, password)
    manifest = read_checked_manifest(store, resolve(store, backup_id))
    contents = {entry['sha256']: entry for entry in manifest['files']}
    total = manifest['database']['size'] + sum(entry['size'] for entry in contents.values())
    done = 0

    def advance(count: int) -> None:
        nonlocal done
        done += count
        progress('check', done, total)

    progress('check', 0, total)
    # The database has to be readable to be checked. The copy stays on this computer's own disk and is removed at the end.
    with tempfile.TemporaryDirectory(prefix=create.WORK, dir=home or settings.MODELANVIL_HOME) as work:
        extract_database(store, manifest, Path(work) / create.DATABASE, advance, stop)
    for entry in contents.values():
        blocks, verify = verified_object(store, entry, advance, stop)
        for _ in blocks:
            pass
        verify()
    check_secrets(store, manifest)
    return create.summarize(manifest)


def check_secrets(store: Store, manifest: dict) -> dict[str, str]:
    found = {}
    for name in manifest['secrets']:
        path = store.backup_dir(manifest['backup_id']) / f'{name}{store.extension}'
        try:
            value = b''.join(store.read(path, name, 'The secret key')).decode('utf-8')
        except UnicodeDecodeError:
            value = ''
        if not value.strip() or len(value) > 4096:
            raise BackupError('The secret key in the backup is damaged.')
        found[name] = value
    return found
