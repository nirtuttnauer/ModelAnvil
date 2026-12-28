"""Build a workspace from a backup, in a folder of its own.

Nothing here touches the workspace in use. The new one is built completely,
checked, upgraded and cleaned of what belonged to the other computer. The
desktop app switches to it at its next start (modelanvil/desktop_restore.py).
"""
from __future__ import annotations

import json
import os
import secrets
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable

from modelanvil.ops.workspace_backup import BackupCancelled, BackupError, create
from modelanvil.ops.workspace_backup.check import check_secrets, extract_database, read_checked_manifest, resolve, verified_object
from modelanvil.ops.workspace_backup.store import PARTIAL, Store, write_private

ROOT = Path(__file__).resolve().parents[3]
REPORT = 'restored.json'


def restore_into(target: Path, folder: Path, backup_id: str | None = None, *, password: str | None = None, desktop: bool = False,
                 progress: Callable[[str, int, int], None] = lambda stage, done, total: None,
                 stop: Callable[[], bool] = lambda: False) -> dict:
    """Restore a backup into ``target``, a folder that does not exist yet. It appears there only when it is ready."""
    target = Path(target)
    if target.exists():
        raise BackupError(f'{target} already exists. A restore never writes over anything; name a new folder.')
    store = Store.open(folder, password)
    manifest = read_checked_manifest(store, resolve(store, backup_id))
    keys = check_secrets(store, manifest)
    work = target.with_name(f'{PARTIAL}{target.name}')
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        size = manifest['database']['size']
        # The database is copied once more while it is upgraded.
        needed = 2 * size + sum(entry['size'] for entry in manifest['files'])
        free = shutil.disk_usage(target.parent).free
        if free < needed:
            raise BackupError(f'The restore needs {needed / 1e9:.1f} GB and this disk has {free / 1e9:.1f} GB free.')
        if work.exists():
            shutil.rmtree(work)  # left by a restore that was stopped
        work.mkdir(mode=0o700)
        try:
            report = _build(store, manifest, keys, work, desktop, progress, stop)
            if stop():
                raise BackupCancelled('Stopped. Your current workspace was not changed.')
            os.replace(work, target)
        except BaseException:
            shutil.rmtree(work, ignore_errors=True)
            raise
    except OSError as error:
        raise BackupError(f'The restore stopped: {error.strerror or type(error).__name__}. Your current workspace was not changed.') from error
    return report


def prepare_for_desktop(data_dir: Path, folder: Path, backup_id: str | None = None, **options) -> dict:
    """Restore a backup beside the desktop app's workspace. The app switches to it at its next start."""
    from modelanvil import desktop_restore
    state = desktop_restore.pending(data_dir)
    if state and state.get('state') != 'ready':
        raise BackupError('A restore is being finished. Restart ModelAnvil first.')
    desktop_restore.cancel(data_dir)
    report = restore_into(desktop_restore.ready_dir(data_dir), folder, backup_id, desktop=True, **options)
    desktop_restore.schedule(data_dir, report)
    return report


def _build(store: Store, manifest: dict, keys: dict[str, str], work: Path, desktop: bool, progress, stop) -> dict:
    total = manifest['database']['size'] + sum(entry['size'] for entry in manifest['files'])
    done = 0

    def advance(count: int) -> None:
        nonlocal done
        done += count
        progress('restore', done, total)

    progress('restore', 0, total)
    extract_database(store, manifest, work / 'modelanvil.db', advance, stop)
    storage = work / 'storage' / 'artifacts'
    for entry in manifest['files']:
        target = storage.joinpath(*entry['path'].split('/'))
        if not target.resolve().is_relative_to(storage.resolve()):
            raise BackupError(f'This backup has a file with an unsafe name ({entry["path"][:120]!r}), so it was refused.')
        blocks, verify = verified_object(store, entry, advance, stop)
        write_private(target, blocks, verify=verify)
    for name, location in create.SECRET_FILES.items():
        if name in keys:
            write_private(work / location, [keys[name].encode()])
    if 'secret-key' not in keys:
        write_private(work / create.SECRET_FILES['secret-key'], [secrets.token_urlsafe(50).encode()])
    progress('finish', 0, 0)
    finished = _finish(work, desktop, stop)
    report = {
        **create.summarize(manifest), 'restored_at': int(time.time()), 'stopped': finished['stopped'],
        'reconnect': [*(item for item in manifest['reconnect'] if item['kind'] != 'Home computer'),
                      *({'kind': 'Home computer', 'name': name} for name in finished['home_computers']),
                      *({'kind': 'Phone', 'name': name} for name in finished['phones'])],
        'rented_computers': finished['rented_computers'],
    }
    write_private(work / REPORT, [json.dumps(report, sort_keys=True).encode()])
    return report


def _finish(work: Path, desktop: bool, stop: Callable[[], bool]) -> dict:
    """Upgrade and clean the copy in a process of its own, whose settings point at the new folder."""
    environment = {name: value for name, value in os.environ.items() if name not in (
        'DJANGO_SECRET_KEY', 'DATABASE_NAME', 'DATABASE_ENGINE', 'MODELANVIL_ARTIFACT_ROOT', 'MODELANVIL_ARTIFACT_BACKEND')}
    environment.update(MODELANVIL_HOME=str(work), DJANGO_SECRET_KEY_FILE=str(work / 'secret-key'), PYTHONIOENCODING='utf-8',
                       DJANGO_SETTINGS_MODULE='modelanvil.settings')
    command = [sys.executable, '-s', str(ROOT / 'manage.py'), 'finish_restored_workspace', *(['--desktop'] if desktop else [])]
    child = subprocess.Popen(command, cwd=ROOT, env=environment, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             encoding='utf-8', creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    try:
        while True:
            try:
                output, errors = child.communicate(timeout=0.5)
                break
            except subprocess.TimeoutExpired:
                if stop():
                    raise BackupCancelled('Stopped. Your current workspace was not changed.') from None
    finally:
        if child.poll() is None:
            child.kill()
            child.communicate()
    if child.returncode:
        reason = (errors.strip().splitlines() or ['no reason given'])[-1][:400]
        raise BackupError(f'The restored copy could not be upgraded for this version of ModelAnvil: {reason}')
    return json.loads(output.strip().splitlines()[-1])
