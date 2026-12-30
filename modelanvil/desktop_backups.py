"""Backups in the desktop app: one operation at a time, the weekly schedule, and the hand-off to the shell.

The web app never names a folder. It asks for one here, the desktop shell (desktop/src-tauri/src/workspace.rs)
opens the computer's own folder window, and only what the person picks there is used. The two talk through small
files in ``<data folder>/backups/``, like updates do:

``request.json``   written here: ``choose`` (open the folder window) or ``restart`` (start again to switch to a
                   restored workspace). The shell polls for it and removes it.
``choice.json``    written by the shell: the answer to one ``choose``, by its ID. No path means "cancelled".
``state.json``     the chosen folder, the schedule and how the last backup went.

A password is held in memory while its operation runs and never written. A weekly backup of a protected folder
uses that folder's key instead, encrypted with this installation's secret key.
"""
from __future__ import annotations

import base64
import logging
import os
import secrets
import threading
import time
from pathlib import Path
from typing import Callable

from django.conf import settings

from modelanvil import desktop_restore, file_location
from modelanvil.desktop_updates import _read, _write
from modelanvil.ops.workspace_backup import BackupCancelled, BackupError, WrongPassword
from modelanvil.ops.workspace_backup.store import BACKUP_ID, Store

WEEK = 7 * 24 * 60 * 60
# A backup that is this late is shown as overdue; before that it only waits for a quiet moment.
GRACE = 24 * 60 * 60
RETRY = 60 * 60
CHOICE_TIMEOUT = 10 * 60
# Backups with and without a password can't share a folder, so each kind has its own inside the one the person picked.
FOLDERS = {False: 'ModelAnvil backups', True: 'ModelAnvil backups (password)'}
# Operations of modelanvil/desktop_files.py. They take turns with backups, and Backup and restore does not show them.
FILE_KINDS = ('move', 'switch')
log = logging.getLogger(__name__)


class Busy(ValueError):
    pass


def home() -> Path:
    return Path(settings.MODELANVIL_HOME)


def _file(name: str) -> Path:
    return home() / 'backups' / name


# -- what is remembered --------------------------------------------------------------------------------------------
_state_lock = threading.Lock()


def _state() -> dict:
    return _read(_file('state.json')) or {}


def _remember(**changes) -> dict:
    with _state_lock:
        state = {**_state(), **changes}
        _write(_file('state.json'), state)
        os.chmod(_file('state.json'), 0o600)
        return state


def sealed_key() -> str:
    """The sealed key of the weekly backup, for core/change_key.py."""
    return _state().get('sealed_key') or ''


def replace_sealed_key(old: str, new: str) -> bool:
    with _state_lock:
        state = _state()
        if state.get('sealed_key') != old:
            return False
        _write(_file('state.json'), {**state, 'sealed_key': new})
        os.chmod(_file('state.json'), 0o600)
        return True


def store_folder(chosen: str | Path, protected: bool) -> Path:
    """Where backups go for the folder the person picked. Picking a backup folder itself also works."""
    chosen = Path(chosen)
    if chosen.name in FOLDERS.values() and Store.describe(chosen) is not None:
        chosen = chosen.parent
    return chosen / FOLDERS[protected]


def found_backups(chosen: str | None) -> tuple[list[dict], str | None]:
    """Every backup in the picked folder, newest first, and why a folder could not be read."""
    if not chosen:
        return [], None
    root = Path(chosen)
    if not root.is_dir():
        return [], f'{root} is not connected or was removed.'
    found, problem, seen = [], None, set()
    # Also the picked folder itself, for backups made with the command.
    for folder in (root, *(root / name for name in FOLDERS.values())):
        try:
            marker = Store.describe(folder)
            if marker is None or folder in seen:
                continue
            seen.add(folder)
            for entry in (folder / 'backups').iterdir():
                if BACKUP_ID.match(entry.name) and entry.is_dir():
                    found.append({'backup_id': entry.name, 'protected': marker.get('encryption') is not None, 'folder': str(folder)})
        except FileNotFoundError:
            continue
        except (BackupError, OSError) as error:
            problem = str(error)
    return sorted(found, key=lambda entry: entry['backup_id'], reverse=True), problem


# -- one operation at a time ----------------------------------------------------------------------------------------
class Operation:
    """A backup, check, restore or folder choice running in the background."""

    def __init__(self, kind: str, *, scheduled: bool = False):
        self.id, self.kind, self.scheduled = secrets.token_hex(8), kind, scheduled
        self.stage, self.done, self.total = 'starting', 0, 0
        self.state, self.error, self.wrong_password, self.result = 'running', None, False, None
        self.cancelled = threading.Event()
        self.thread: threading.Thread | None = None

    def progress(self, stage: str, done: int, total: int) -> None:
        self.stage, self.done, self.total = stage, done, total

    def describe(self) -> dict:
        return {'id': self.id, 'kind': self.kind, 'state': self.state, 'stage': self.stage, 'done': self.done, 'total': self.total,
                'scheduled': self.scheduled, 'error': self.error, 'wrong_password': self.wrong_password, 'result': self.result}


_lock = threading.Lock()
_current: Operation | None = None


def current() -> Operation | None:
    return _current


def _start(operation: Operation, work: Callable[[Operation], dict | None]) -> Operation:
    global _current
    with _lock:
        if _current is not None and _current.state == 'running':
            raise Busy('Something else is still running here. Wait for it or stop it first.')
        waiting = desktop_restore.pending(home())
        if waiting and waiting.get('state') != 'ready':
            raise Busy('A restore is being finished. Restart ModelAnvil first.')
        if operation.kind == 'restore' and file_location.journal(home()):
            raise Busy('Your model files are being moved. Restart ModelAnvil to finish that first.')
        if operation.kind == 'move' and waiting:
            raise Busy('A restored workspace is waiting for a restart. Finish that first.')
        _current = operation

    def run() -> None:
        from django.db import close_old_connections
        try:
            operation.result = work(operation)
            operation.state = 'done'
        except BackupCancelled:
            operation.state = 'cancelled'
        except Exception as error:  # noqa: BLE001 - shown to the person instead of ending the thread silently
            if not isinstance(error, BackupError):
                log.exception('workspace %s failed', operation.kind)
            operation.error = str(error) if isinstance(error, BackupError) else 'Something went wrong. The details are in the log.'
            operation.wrong_password = isinstance(error, WrongPassword)
            operation.state = 'failed'
        finally:
            close_old_connections()

    operation.thread = threading.Thread(target=run, name=f'workspace-{operation.kind}', daemon=True)
    operation.thread.start()
    return operation


def cancel() -> bool:
    operation = _current
    if operation is None or operation.state != 'running':
        return False
    operation.cancelled.set()
    return True


# -- the folder window ----------------------------------------------------------------------------------------------
def _ask_for_folder(operation: Operation, purpose: str) -> str:
    """Open the computer's folder window through the shell and wait for the answer."""
    operation.stage = 'choosing'
    _file('choice.json').unlink(missing_ok=True)
    _write(_file('request.json'), {'action': 'choose', 'id': operation.id, 'purpose': purpose, 'at': int(time.time())})
    deadline = time.monotonic() + CHOICE_TIMEOUT
    try:
        while time.monotonic() < deadline:
            answer = _read(_file('choice.json'))
            if answer and answer.get('id') == operation.id:
                path = answer.get('path')
                if not path:
                    raise BackupCancelled('No folder was chosen.')
                if not Path(path).is_dir():
                    raise BackupError(f'{path} is not a folder that can be used.')
                return str(path)
            if operation.cancelled.wait(0.25):
                raise BackupCancelled('Stopped.')
    finally:
        _file('request.json').unlink(missing_ok=True)
        _file('choice.json').unlink(missing_ok=True)
    raise BackupError('No folder was chosen.')


def choose_folder(purpose: str) -> Operation:
    """``backup``: where backups go from now on. ``restore``: only to look for a backup, for example from another computer."""
    def work(operation: Operation) -> dict:
        path = _ask_for_folder(operation, purpose)
        if purpose == 'restore':
            _remember(restore_folder=path)
        else:
            _use_folder(path)
        return {'folder': path}

    return _start(Operation('choose'), work)


def _use_folder(path: str) -> None:
    if Path(path).resolve().is_relative_to(home().resolve()):
        raise BackupError('That folder is inside ModelAnvil\'s own data. Choose another one.')
    if path != _state().get('folder'):
        # Another place has other keys, and the schedule should not go on silently somewhere new without its key.
        _remember(folder=path, restore_folder=None, sealed_key=None, error=None)


# -- backing up -----------------------------------------------------------------------------------------------------
def start_backup(password: str | None = None) -> Operation:
    def work(operation: Operation) -> dict:
        folder = _state().get('folder')
        if not folder:
            _use_folder(_ask_for_folder(operation, 'backup'))
            folder = _state()['folder']
        opened: list[Store] = []

        def open_store() -> Store:
            opened.append(Store.open_or_create(store_folder(folder, bool(password)), password))
            return opened[0]

        return _run_backup(operation, folder, open_store, lambda: _seal_key(opened[0]))

    return _start(Operation('backup'), work)


def _run_backup(operation: Operation, folder: str, open_store: Callable[[], Store], key: Callable[[], str | None]) -> dict:
    from modelanvil.ops.workspace_backup.create import create_in_store
    try:
        if not Path(folder).is_dir():
            raise BackupError(f'{folder} is not connected or was removed.')
        result = create_in_store(open_store, home=home(), progress=operation.progress, stop=operation.cancelled.is_set)
    except BackupCancelled:
        raise
    except Exception as error:
        if not isinstance(error, WrongPassword):
            _remember(error={'at': int(time.time()), 'reason': str(error) if isinstance(error, BackupError) else 'Something went wrong. The details are in the log.',
                             'scheduled': operation.scheduled})
        raise
    _remember(last={'at': result['created_at'], 'backup_id': result['backup_id'], 'bytes': result['bytes'], 'copied_bytes': result['copied_bytes'],
                    'protected': result['protected'], 'folder': result['folder'], 'scheduled': operation.scheduled},
              protected=result['protected'], sealed_key=key(), error=None, ever=True)
    return result


def _seal_key(store: Store) -> str | None:
    from modelanvil.agent_access.secret_box import seal
    return seal({'key': base64.b64encode(store.master).decode()}) if store.master else None


def _weekly_store(state: dict) -> Store:
    from modelanvil.agent_access.secret_box import SecretUnavailable, unseal
    protected = bool(state.get('protected'))
    folder = store_folder(state['folder'], protected)
    if not protected:
        return Store.open_or_create(folder)
    try:
        master = base64.b64decode(unseal(state.get('sealed_key') or '')['key'])
    except (SecretUnavailable, KeyError, ValueError):
        raise BackupError('The weekly backup needs the password once more. Back up now with the password to go on.') from None
    if Store.describe(folder) is None:
        raise BackupError(f'{folder} has no backups any more. Back up now with the password to go on.')
    return Store(folder, master)


# -- the schedule ---------------------------------------------------------------------------------------------------
def set_weekly(on: bool) -> None:
    state = _state()
    if on and not state.get('folder'):
        raise BackupError('Make one backup first, so there is a folder for the weekly one.')
    _remember(weekly=on, weekly_since=int(time.time()) if on else None, error=None if not on else state.get('error'))


def _due(state: dict) -> int | None:
    if not state.get('weekly') or not state.get('folder'):
        return None
    return ((state.get('last') or {}).get('at') or (state.get('weekly_since') or 0) - WEEK) + WEEK


def working() -> str | None:
    """What a scheduled backup waits for."""
    from modelanvil.builds.models import ModelBuild
    from modelanvil.jobs.models import Job
    if ModelBuild.all_objects.filter(status__in=('queued', 'running')).exists():
        return 'A build is working.'
    if Job.all_objects.filter(status__in=('queued', 'running')).exists():
        return 'Training is running.'
    return None


def run_due(now: float | None = None) -> Operation | None:
    """Start the weekly backup when it is due and nothing is working. A missed week runs at the next quiet moment."""
    now = time.time() if now is None else now
    state = _state()
    due = _due(state)
    if due is None or now < due or (_current is not None and _current.state == 'running') or desktop_restore.pending(home()):
        return None
    if now - ((state.get('error') or {}).get('at') or 0) < RETRY or working():
        return None
    try:
        return _start(Operation('backup', scheduled=True),
                      lambda operation: _run_backup(operation, state['folder'], lambda: _weekly_store(_state()), lambda: _state().get('sealed_key')))
    except Busy:
        return None


def start_schedule() -> None:
    def loop() -> None:
        from django.db import close_old_connections
        time.sleep(120)  # leave the first minutes after a start to the person
        while True:
            try:
                run_due()
            except Exception:  # noqa: BLE001 - the loop must outlive one bad pass
                log.exception('the weekly backup check failed')
            finally:
                close_old_connections()
            time.sleep(60)

    threading.Thread(target=loop, name='weekly-backup', daemon=True).start()


# -- checking and restoring -----------------------------------------------------------------------------------------
def _known(backup_id: str) -> dict:
    """Backups are named by their ID and looked up in the chosen folders, so the web app never sends a path."""
    state = _state()
    for folder in (state.get('restore_folder'), state.get('folder')):
        for entry in found_backups(folder)[0]:
            if entry['backup_id'] == backup_id:
                return entry
    raise BackupError('That backup is not in the chosen folder any more.')


def start_check(backup_id: str, password: str | None) -> Operation:
    from modelanvil.ops.workspace_backup.check import check_backup
    entry = _known(backup_id)
    return _start(Operation('check'), lambda operation: check_backup(
        Path(entry['folder']), backup_id, password=password, home=home(), progress=operation.progress, stop=operation.cancelled.is_set))


def start_restore(backup_id: str, password: str | None) -> Operation:
    from modelanvil.ops.workspace_backup.restore import prepare_for_desktop
    entry = _known(backup_id)
    return _start(Operation('restore'), lambda operation: prepare_for_desktop(
        home(), Path(entry['folder']), backup_id, password=password, progress=operation.progress, stop=operation.cancelled.is_set))


def restart() -> None:
    """Ask the shell to start the backend again, which switches to the restored workspace."""
    if not desktop_restore.pending(home()):
        raise BackupError('There is no restored workspace to switch to.')
    start_again()


def start_again() -> None:
    """Ask the shell to start the backend again."""
    _write(_file('request.json'), {'action': 'restart', 'at': int(time.time())})


# -- the whole picture ----------------------------------------------------------------------------------------------
def _same_disk(folder: str | None) -> bool | None:
    try:
        if not folder:
            return None
        files = settings.MODELANVIL_FILES_FOLDER
        disks = {os.stat(home()).st_dev, *([os.stat(files).st_dev] if files and file_location.connected(files) else [])}
        return os.stat(folder).st_dev in disks
    except OSError:
        return None


_sizes: dict[str, int] = {}


def _previous() -> list[dict]:
    """Replaced workspaces don't change, so each one is measured once."""
    names = desktop_restore.previous_names(home())
    if any(name not in _sizes for name in names):
        _sizes.update({entry['name']: entry['bytes'] for entry in desktop_restore.previous_workspaces(home())})
    return [{'name': name, 'bytes': _sizes.get(name, 0)} for name in names]


def _reminder(state: dict) -> bool:
    from modelanvil.builds.models import ModelBuild
    return not state.get('ever') and not state.get('reminder_dismissed') and ModelBuild.all_objects.filter(status='completed').exists()


def status() -> dict:
    state, now = _state(), time.time()
    due = _due(state)
    late = due is not None and now > due
    looking_in = state.get('restore_folder') or state.get('folder')
    backups, problem = found_backups(looking_in)
    waiting = desktop_restore.pending(home())
    operation = _current
    return {
        'folder': state.get('folder'), 'restore_folder': state.get('restore_folder'), 'same_disk': _same_disk(state.get('folder')),
        'protected': bool(state.get('protected')), 'last': state.get('last'), 'error': state.get('error'),
        'weekly': bool(state.get('weekly')), 'next_at': due, 'overdue': late and now > due + GRACE,
        'waiting_for': working() if late else None,
        'backups': [{key: entry[key] for key in ('backup_id', 'protected')} for entry in backups[:50]], 'backups_problem': problem,
        'operation': operation.describe() if operation and operation.kind not in FILE_KINDS else None,
        'restore_ready': waiting.get('report') if waiting and waiting.get('state') == 'ready' else None,
        'outcome': desktop_restore.outcome(home()), 'previous_workspaces': _previous(),
        'reminder': _reminder(state),
    }


def dismiss(what: str) -> None:
    if what == 'reminder':
        _remember(reminder_dismissed=True)
    elif what == 'outcome':
        desktop_restore.dismiss_outcome(home())
    elif what == 'operation':
        global _current
        with _lock:
            if _current is not None and _current.state != 'running':
                _current = None
