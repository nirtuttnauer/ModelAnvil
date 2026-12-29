"""Copy the live workspace into a backup folder.

The database is copied first, in one consistent step that SQLite provides for
databases in use. The copy then says which stored files belong to it. Stored
files never change once committed, so they can be read while the app works.
"""
from __future__ import annotations

import os
import shutil
import sqlite3
import tempfile
import time
import uuid
from contextlib import closing
from pathlib import Path
from typing import Callable

from modelanvil.ops.workspace_backup import BackupCancelled, BackupError
from modelanvil.ops.workspace_backup.store import (
    PARTIAL, SHA256, STALE_PARTIAL_SECONDS, Hashed, Store, new_backup_id, private_folder, read_blocks, write_private,
)

FORMAT, VERSION = 'modelanvil.workspace-backup', 1
DATABASE = 'database.sqlite3'
WORK = '.backup-'
# Small files that open saved sign-ins. They are copied only into a protected backup.
SECRET_FILES = {'secret-key': 'secret-key', 'installation-keys': 'installation-keys', 'opencode-sealing-key': 'storage/opencode-sealing-key'}
ACTIVE_JOBS = ('queued', 'running', 'interrupted')
ACTIVE_BUILDS = ('queued', 'running', 'waiting')
# Sign-ins that are encrypted with the workspace's secret key: what they are, the table, the encrypted column, a name.
CONNECTIONS = (
    ('Hugging Face account', 'runners_hubcredential', 'token_ciphertext', 'username'),
    ('OpenCode key', 'runners_opencodecredential', 'key_ciphertext', None),
    ('Connected tool server', 'agent_access_remotemcpserver', 'sealed', 'name'),
    ('Home computer', 'compute_homecomputer', 'sealed_token', 'name'),
    ('Self-improvement schedule', 'runners_selfimprovementpolicy', 'sealed_key', None),
)
SUMMARY = {'models': 'runners_modelversion', 'datasets': 'artifacts_dataset', 'training_runs': 'runners_trainingrun',
           'builds': 'builds_modelbuild', 'deployments': 'runners_modeldeployment', 'conversations': 'runners_chatconversation',
           'evaluations': 'runners_evaluationrun', 'failure_reports': 'runners_failurereport'}
LEFT_OUT = ('Training software and downloaded starter models, which are installed again when needed',
            'Logs', 'Pairings with other computers and phones, and this computer\'s own app key',
            'Settings given as environment variables')


def _quoted(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def table_names(connection: sqlite3.Connection) -> list[str]:
    return [name for (name,) in connection.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name")]


def row_counts(connection: sqlite3.Connection) -> dict[str, int]:
    return {name: connection.execute(f'SELECT COUNT(*) FROM {_quoted(name)}').fetchone()[0] for name in table_names(connection)}


def committed_files(connection: sqlite3.Connection) -> list[dict]:
    """Every stored file the database points to, once, with the size and hash recorded when it was saved."""
    files: dict[str, dict] = {}
    for tenant, key, sha256, size in connection.execute(
            "SELECT tenant_id, object_key, sha256, byte_size FROM artifacts_artifact WHERE state = 'committed' ORDER BY id"):
        path = f'{uuid.UUID(tenant)}/{key}'
        entry = {'path': path, 'sha256': sha256, 'size': size}
        if not SHA256.match(sha256 or '') or files.setdefault(path, entry) != entry:
            raise BackupError(f'The database has conflicting records of the stored file {path}.')
    return list(files.values())


def describe_database(connection: sqlite3.Connection) -> dict:
    tables = set(table_names(connection))
    counts = row_counts(connection)
    jobs = [{'name': name, 'status': status} for name, status in connection.execute(
        f"SELECT name, status FROM jobs_job WHERE status IN ({','.join('?' * len(ACTIVE_JOBS))}) ORDER BY id", ACTIVE_JOBS)]
    builds = [{'name': name, 'status': status, 'step': step} for name, status, step in connection.execute(
        f"SELECT name, status, step FROM builds_modelbuild WHERE status IN ({','.join('?' * len(ACTIVE_BUILDS))}) ORDER BY id", ACTIVE_BUILDS)]
    connections = [{'kind': kind, 'name': name or ''} for kind, table, column, label in CONNECTIONS if table in tables
                   for (name,) in connection.execute(f"SELECT {label or 'NULL'} FROM {table} WHERE {column} <> '' ORDER BY 1")]
    return {
        'migrations': [f'{app}.{name}' for app, name in connection.execute('SELECT app, name FROM django_migrations ORDER BY app, name')],
        'row_counts': counts,
        'summary': {label: counts.get(table, 0) for label, table in SUMMARY.items()},
        'running_jobs': jobs, 'running_builds': builds, 'connections': connections,
        'unfinished_uploads': connection.execute("SELECT COUNT(*) FROM artifacts_artifact WHERE state = 'staging'").fetchone()[0],
    }


def database_source() -> str:
    """The live SQLite database as a read-only URI."""
    from django.db import connection
    name = str(connection.settings_dict['NAME'])
    if connection.vendor != 'sqlite':
        raise BackupError('This installation keeps its data in PostgreSQL. Use the self-host backup command instead: '
                          'see docs/self-host-install.md.')
    return name if name.startswith('file:') else Path(name).resolve().as_uri() + '?mode=ro'


def copy_database(source_uri: str, target: Path) -> None:
    with closing(sqlite3.connect(source_uri, uri=True, timeout=30)) as source, closing(sqlite3.connect(target)) as copy:
        source.backup(copy)


def _refuse_own_storage(folder: Path) -> None:
    from django.conf import settings
    if Path(folder).resolve().is_relative_to(Path(settings.MODELANVIL['artifact_root']).expanduser().resolve()):
        raise BackupError('Choose a folder outside ModelAnvil\'s own storage.')


def _room_for_the_copy(source_uri: str, home: Path) -> None:
    """The database is copied to this computer's own disk first, so that disk needs room too."""
    with closing(sqlite3.connect(source_uri, uri=True, timeout=30)) as connection:
        needed = connection.execute('PRAGMA page_count').fetchone()[0] * connection.execute('PRAGMA page_size').fetchone()[0]
    free = shutil.disk_usage(home).free
    if free < needed:
        raise BackupError(f'The backup first copies the database on this computer. That needs {needed / 1e9:.1f} GB, '
                          f'and the disk with {home} has {free / 1e9:.1f} GB free.')


def _still_committed(source_uri: str, entry: dict) -> bool:
    tenant, key = entry['path'].split('/', 1)
    with closing(sqlite3.connect(source_uri, uri=True, timeout=30)) as connection:
        return connection.execute("SELECT 1 FROM artifacts_artifact WHERE state = 'committed' AND tenant_id = ? AND object_key = ?",
                                  (uuid.UUID(tenant).hex, key)).fetchone() is not None


class _DeletedMeanwhile(Exception):
    pass


def create_backup(folder: Path, *, password: str | None = None, home: Path | None = None,
                  progress: Callable[[str, int, int], None] = lambda stage, done, total: None,
                  stop: Callable[[], bool] = lambda: False) -> dict:
    """Back up this installation's workspace. Returns what the new backup holds."""
    _refuse_own_storage(folder)  # before anything is written there
    return create_in_store(lambda: Store.open_or_create(folder, password), home=home, progress=progress, stop=stop)


def create_in_store(open_store: Callable[[], Store], *, home: Path | None = None,
                    progress: Callable[[str, int, int], None] = lambda stage, done, total: None,
                    stop: Callable[[], bool] = lambda: False) -> dict:
    from django.conf import settings

    from modelanvil.core import change_key
    home = Path(home or settings.MODELANVIL_HOME)
    source_uri = database_source()
    store = open_store()
    _refuse_own_storage(store.root)
    try:
        store.remove_stale_partials()
        _remove_stale_work(home)
        # A file deleted between copying the database and reading that file: take a newer copy of the database.
        for _attempt in range(3):
            try:
                with change_key.alone():
                    return _create(store, home, source_uri, progress, stop)
            except _DeletedMeanwhile:
                continue
        raise BackupError('Files kept being deleted while the backup ran. Try again when ModelAnvil is quiet.')
    except change_key.ChangeRunning as error:
        raise BackupError(str(error)) from None
    except OSError as error:
        raise BackupError(f'The backup stopped: {error.strerror or type(error).__name__}'
                          f'{f" ({error.filename})" if error.filename else ""}.') from error
    except sqlite3.Error as error:
        # A full disk or a locked database while copying it is reported by SQLite, not as an OSError.
        raise BackupError(f'The database could not be copied or read: {error}.') from error


def _remove_stale_work(home: Path) -> None:
    """Copies of the database left by a backup that was killed."""
    for path in home.glob(f'{WORK}*'):
        if path.is_dir() and not path.is_symlink() and path.stat().st_mtime < time.time() - STALE_PARTIAL_SECONDS:
            shutil.rmtree(path, ignore_errors=True)


def _create(store: Store, home: Path, source_uri: str, progress, stop) -> dict:
    from django.conf import settings

    from modelanvil.artifacts.storage import artifact_storage_backend
    from modelanvil.version import current_version

    started = time.time()
    backup_id = new_backup_id(started)
    backend = artifact_storage_backend()
    directory = store.root / 'backups' / f'{PARTIAL}{backup_id}'
    # The unencrypted copy of the database stays on this computer's own disk, never on the backup drive.
    with tempfile.TemporaryDirectory(prefix=WORK, dir=home) as work:
        copy = Path(work) / DATABASE
        progress('database', 0, 0)
        _room_for_the_copy(source_uri, home)
        copy_database(source_uri, copy)
        with closing(sqlite3.connect(copy)) as connection:
            details = describe_database(connection)
            files = committed_files(connection)
        contents = {entry['sha256']: entry for entry in files}
        missing, damaged = [entry for entry in contents.values() if not store.has_object(entry['sha256'], entry['size'])], []
        absent = {entry['sha256'] for entry in missing}
        due = [entry for entry in contents.values() if entry['sha256'] not in absent and store.due_again(entry['sha256'])]
        if due:
            read, all_due = 0, sum(entry['size'] for entry in due)

            def read_back(count: int) -> None:
                nonlocal read
                read += count
                progress('check', read, all_due)

            damaged = [entry for entry in due if not store.still_good(entry['sha256'], entry['size'], stop, read_back)]
            missing += damaged  # copied again from this computer, which also repairs the older backups that share it
        size = copy.stat().st_size
        total = size + sum(entry['size'] for entry in missing)
        # A repaired file replaces the damaged one, so repairs need room for one file at a time.
        needed = (store.stored_size(size) + sum(store.stored_size(entry['size']) for entry in missing if entry['sha256'] in absent)
                  + max((store.stored_size(entry['size']) for entry in damaged), default=0))
        free = shutil.disk_usage(store.root).free
        if free < needed:
            raise BackupError(f'The backup needs {needed / 1e9:.1f} GB and {store.root} has {free / 1e9:.1f} GB free.')
        done = 0

        def advance(count: int) -> None:
            nonlocal done
            done += count
            progress('files', done, total)

        progress('files', 0, total)
        for entry in missing:
            tenant, key = entry['path'].split('/', 1)
            try:
                stream = backend.open(tenant, key)
            except FileNotFoundError:
                if not _still_committed(source_uri, entry):
                    raise _DeletedMeanwhile from None
                raise BackupError(f'The stored file {entry["path"]} is missing from this computer. The backup stopped.') from None
            with closing(stream):
                blocks = Hashed(read_blocks(stream, stop), advance)
                store.add_object(entry['sha256'], entry['size'], blocks, entry['path'])
        private_folder(directory)
        try:
            with copy.open('rb') as stream:
                database = Hashed(read_blocks(stream, stop), advance)
                write_private(directory / f'{DATABASE}{store.extension}', store.seal('database', database))
            included = _write_secrets(store, directory, home, settings.SECRET_KEY) if store.protected else []
            # A separate MODELANVIL_SECRETS_KEY is the operator's to keep; it is not in the backup either.
            reconnect = [] if store.protected and not settings.MODELANVIL_SECRETS_KEY else details['connections']
            manifest = {
                'format': FORMAT, 'version': VERSION, 'backup_id': backup_id, 'created_at': int(started),
                'app_version': current_version(), 'protected': store.protected,
                'database': {'sha256': database.sha256, 'size': database.size},
                'migrations': details['migrations'], 'row_counts': details['row_counts'], 'summary': details['summary'],
                'files': files, 'secrets': included, 'connections': details['connections'],
                'reconnect': reconnect,
                'not_included': {
                    'secret_key': not store.protected, 'running_jobs': details['running_jobs'],
                    'running_builds': details['running_builds'], 'unfinished_uploads': details['unfinished_uploads'],
                    'other': list(LEFT_OUT),
                },
            }
            store.write_manifest(directory, manifest)
            if stop():
                raise BackupCancelled('Stopped.')
            os.replace(directory, store.backup_dir(backup_id))
        except BaseException:
            shutil.rmtree(directory, ignore_errors=True)
            raise
    progress('done', total, total)
    return {**summarize(manifest), 'folder': str(store.root), 'copied_bytes': total, 'reused_files': len(contents) - len(missing),
            'copied_files': len(missing), 'repaired_files': len(damaged), 'seconds': round(time.time() - started, 1)}


def _write_secrets(store: Store, directory: Path, home: Path, secret_key: str) -> list[str]:
    """The keys that open saved sign-ins, each encrypted like the rest of a protected backup."""
    included = []
    for name, location in SECRET_FILES.items():
        # The key in use may come from the environment instead of the file, so it is taken from the running settings.
        value = secret_key if name == 'secret-key' else None
        if value is None:
            try:
                value = (home / location).read_text(encoding='utf-8')
            except FileNotFoundError:
                continue
        write_private(directory / f'{name}{store.extension}', store.seal(name, [value.encode()]))
        included.append(name)
    return included


def summarize(manifest: dict) -> dict:
    """What a person wants to know about a backup, without its lists of files and tables."""
    unique = {entry['sha256']: entry['size'] for entry in manifest['files']}
    return {
        'backup_id': manifest['backup_id'], 'created_at': manifest['created_at'], 'app_version': manifest['app_version'],
        'protected': manifest['protected'], 'summary': manifest['summary'], 'files': len(manifest['files']),
        'bytes': manifest['database']['size'] + sum(unique.values()), 'reconnect': manifest['reconnect'],
        'not_included': manifest['not_included'],
    }
