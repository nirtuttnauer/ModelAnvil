"""Moving the large files to another folder from the app. The move itself is in modelanvil/file_location.py.

It takes turns with backups and restores, and asks for the folder through the same window (modelanvil/desktop_backups.py).
"""
from __future__ import annotations

import shutil
import threading
import time
from pathlib import Path

from django.conf import settings

from modelanvil import desktop_backups, file_location
from modelanvil.ops.workspace_backup import BackupCancelled, BackupError

COMMAND = 'python manage.py move_files /path/to/folder'
MEASURE_SECONDS = 300
_measured = {'at': 0.0, 'bytes': None}
_lock = threading.Lock()


def home() -> Path:
    return Path(settings.MODELANVIL_HOME)


def available() -> bool:
    """On a person's own computer, where ModelAnvil chooses the place itself."""
    return settings.MODELANVIL_FILES_MOVABLE and settings.DATABASES['default']['ENGINE'].endswith('sqlite3')


def _run(operation, work):
    try:
        return work()
    except file_location.MoveStopped:
        raise BackupCancelled('Stopped.') from None
    except file_location.MoveError as error:
        raise BackupError(str(error)) from None


def _options(operation):
    return {'progress': lambda done, total: operation.progress('files', done, total), 'stop': operation.cancelled.is_set}


def move() -> None:
    def work(operation):
        chosen = desktop_backups._ask_for_folder(operation, 'files')
        operation.stage = 'starting'
        if _run(operation, lambda: file_location.find_again(home(), chosen)):
            desktop_backups.start_again()
            return {'found': True}
        _run(operation, lambda: file_location.prepare(home(), chosen, **_options(operation)))
        return {}

    desktop_backups._start(desktop_backups.Operation('move'), work)


def move_back() -> None:
    def work(operation):
        _run(operation, lambda: file_location.prepare(home(), None, **_options(operation)))
        return {}

    desktop_backups._start(desktop_backups.Operation('move'), work)


def cancel() -> None:
    operation = desktop_backups.current()
    if operation is not None and operation.kind in desktop_backups.FILE_KINDS:
        desktop_backups.cancel()


def restart() -> None:
    """Copy what is new, then start again on the new folder."""
    if (file_location.journal(home()) or {}).get('state') != 'ready':
        raise BackupError('There are no copied files to switch to.')
    waiting = desktop_backups.working()
    if waiting:
        raise desktop_backups.Busy(f'{waiting} Restart when it is finished.')

    def work(operation):
        _run(operation, lambda: file_location.refresh(home(), **_options(operation)))
        desktop_backups.start_again()
        return {}

    desktop_backups._start(desktop_backups.Operation('switch'), work)


def cancel_move() -> None:
    operation = desktop_backups.current()
    if operation is not None and operation.state == 'running':
        raise desktop_backups.Busy('Something else is still running here. Wait for it or stop it first.')
    file_location.cancel(home())


def dismiss() -> None:
    file_location.dismiss_outcome(home())
    operation = desktop_backups.current()
    if operation is not None and operation.kind in desktop_backups.FILE_KINDS:
        desktop_backups.dismiss('operation')


def _size(folder) -> int | None:
    """Counting every file takes a moment on a slow drive, so the answer is kept for a while."""
    with _lock:
        if _measured['bytes'] is None or time.monotonic() - _measured['at'] > MEASURE_SECONDS:
            try:
                _measured.update(at=time.monotonic(), bytes=file_location.measure(file_location.pieces(home(), folder))[0])
            except (OSError, file_location.MoveError):
                return None
        return _measured['bytes']


def _free(folder) -> int | None:
    try:
        return shutil.disk_usage(folder).free
    except OSError:
        return None  # unplugged a moment ago


def status() -> dict:
    folder = settings.MODELANVIL_FILES_FOLDER
    here = folder is None or file_location.connected(folder)
    state = file_location.journal(home())
    ready = state if state and state['state'] == 'ready' else None
    operation = desktop_backups.current()
    return {
        'folder': str(folder) if folder else None, 'data_folder': str(home()), 'connected': here,
        'bytes': _size(folder) if here else None, 'free_bytes': _free(folder or home()) if here else None,
        'temporary_here': folder is not None and settings.MODELANVIL_TEMPORARY_FOLDER is None,
        'command': None if settings.MODELANVIL_DESKTOP else COMMAND,
        'ready': {'folder': ready['to'] and ready['to']['folder'], 'bytes': ready['bytes']} if ready else None,
        'waiting_for': desktop_backups.working() if ready else None,
        'operation': operation.describe() if operation and operation.kind in desktop_backups.FILE_KINDS else None,
        'outcome': file_location.outcome(home()),
    }
