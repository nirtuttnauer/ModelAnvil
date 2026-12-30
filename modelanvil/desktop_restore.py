"""Switch the desktop app to a restored workspace, at a start, and keep the old one.

``modelanvil.ops.workspace_backup.restore`` builds the restored workspace in
``<data folder>/restore/ready/`` while the app keeps running on the current one.
The switch happens here at the next start, before anything opens the database.
Only renames on one disk are needed, and each step is written down first in
``restore/pending.json``, so a start that was killed half way is finished by the
next one:

``ready``      built and waiting for a restart. Nothing has moved.
``move_out``   the current workspace is moving to ``previous-workspaces/<name>/``.
``move_in``    the restored one is taking its place.
``trying``     in place, but ModelAnvil has not come up with it yet.
``undo_out``, ``undo_in``   it did not come up: the way back.

Once ModelAnvil runs on the restored workspace, ``restore/outcome.json`` says so.
The previous workspace stays until the person removes it.

This module must not import Django: it runs before settings are loaded.
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import time
from pathlib import Path

from modelanvil import file_location

# Everything in the data folder that belongs to a workspace. Training software, logs, the port and update files
# belong to the app and stay. The copy for going back from an update holds the old workspace's database, so it goes along.
ITEMS = ('modelanvil.db', 'modelanvil.db-wal', 'modelanvil.db-shm', 'modelanvil.db-journal', 'secret-key', 'installation-keys', 'desktop-key',
         'storage', 'media', 'home-helper', 'phone-link', 'updates/rollback', file_location.LOCATION)
STARTS = 2
log = logging.getLogger(__name__)


def folder(data_dir: Path) -> Path:
    return Path(data_dir) / 'restore'


def ready_dir(data_dir: Path) -> Path:
    return folder(data_dir) / 'ready'


def previous_root(data_dir: Path) -> Path:
    return Path(data_dir) / 'previous-workspaces'


def _read(path: Path) -> dict | None:
    try:
        value = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def _write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    with open(temporary, 'w', encoding='utf-8') as handle:
        json.dump(value, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def pending(data_dir: Path) -> dict | None:
    return _read(folder(data_dir) / 'pending.json')


def outcome(data_dir: Path) -> dict | None:
    return _read(folder(data_dir) / 'outcome.json')


def dismiss_outcome(data_dir: Path) -> None:
    (folder(data_dir) / 'outcome.json').unlink(missing_ok=True)


def schedule(data_dir: Path, report: dict) -> None:
    """The workspace in ``restore/ready`` is complete: use it from the next start on."""
    if not (ready_dir(data_dir) / 'modelanvil.db').is_file():
        raise FileNotFoundError('There is no restored workspace to switch to.')
    dismiss_outcome(data_dir)
    _write(folder(data_dir) / 'pending.json', {'state': 'ready', 'report': report, 'at': int(time.time())})


def cancel(data_dir: Path) -> bool:
    """Drop a restored workspace that has not been switched to."""
    state = pending(data_dir)
    if state and state.get('state') != 'ready':
        return False
    (folder(data_dir) / 'pending.json').unlink(missing_ok=True)
    shutil.rmtree(ready_dir(data_dir), ignore_errors=True)
    return state is not None


def _move(source: Path, target: Path) -> None:
    """Rename every workspace item that is still in ``source``. Safe to repeat after a kill."""
    for item in ITEMS:
        if not os.path.lexists(source / item):
            continue
        (target / item).parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(20):
            try:
                os.replace(source / item, target / item)
                break
            except PermissionError:
                # On Windows a program that is still closing keeps the file for a moment.
                if attempt == 19:
                    raise
                time.sleep(0.25)


def apply(data_dir: Path) -> None:
    """Finish, start or take back a switch. Called at every start, before the database is opened.

    If a file can't be moved, the steps so far are taken back and the current workspace is used.
    """
    data_dir = Path(data_dir)
    journal = folder(data_dir) / 'pending.json'
    state = pending(data_dir)
    if state is None:
        _tidy(data_dir)
        return

    def enter(name: str, **extra) -> None:
        state.update(state=name, **extra)
        _write(journal, state)

    if state['state'] == 'ready':
        if not (ready_dir(data_dir) / 'modelanvil.db').is_file():
            _finish(data_dir, state, 'failed', 'The restored workspace is gone.')
            return
        name = time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())
        while (previous_root(data_dir) / name).exists():
            name += '-2'
        enter('move_out', previous=name)
    previous = previous_root(data_dir) / state['previous']
    try:
        if state['state'] == 'move_out':
            previous.mkdir(parents=True, exist_ok=True)
            _move(data_dir, previous)
            enter('move_in')
        if state['state'] == 'move_in':
            _move(ready_dir(data_dir), data_dir)
            enter('trying', starts=0)
    except OSError as error:
        log.exception('could not switch to the restored workspace')
        # Nothing has come in yet while the old workspace is moving out, so only the second half has to go back out.
        enter('undo_in' if state['state'] == 'move_out' else 'undo_out',
              reason=f'A file could not be moved: {error.strerror or type(error).__name__}.')
    if state['state'] == 'trying':
        if state['starts'] < STARTS and not state.get('reason'):
            enter('trying', starts=state['starts'] + 1)
            return
        enter('undo_out', reason=state.get('reason') or 'ModelAnvil did not start with it.')
    if state['state'] == 'undo_out':
        _move(data_dir, folder(data_dir) / 'failed')
        enter('undo_in')
    if state['state'] == 'undo_in':
        _move(previous, data_dir)
        shutil.rmtree(previous, ignore_errors=True)
        _finish(data_dir, state, 'failed', state['reason'])


def start_failed(data_dir: Path, error: BaseException) -> None:
    """ModelAnvil could not start on the restored workspace: the next start goes back to the previous one."""
    state = pending(data_dir)
    if state and state.get('state') == 'trying':
        reason = str(error).strip().splitlines()
        _write(folder(data_dir) / 'pending.json', {**state, 'reason': f'ModelAnvil did not start with it: {(reason or [type(error).__name__])[-1][:300]}'})


def started(data_dir: Path) -> None:
    """ModelAnvil is running. If that is the first time on a restored workspace, the switch is final."""
    state = pending(data_dir)
    if state and state.get('state') == 'trying':
        _finish(data_dir, state, 'restored')


def _finish(data_dir: Path, state: dict, result: str, reason: str | None = None) -> None:
    _write(folder(data_dir) / 'outcome.json', {'result': result, 'reason': reason, 'report': state.get('report'),
                                               'previous': state.get('previous') if result == 'restored' else None, 'at': int(time.time())})
    (folder(data_dir) / 'pending.json').unlink(missing_ok=True)
    _tidy(data_dir)


def _tidy(data_dir: Path) -> None:
    """What a stopped restore left behind. With no switch written down, nothing in here is in use."""
    root = folder(data_dir)
    if root.is_dir():
        for entry in root.iterdir():
            if entry.is_dir():
                shutil.rmtree(entry, ignore_errors=True)


def previous_names(data_dir: Path) -> list[str]:
    root = previous_root(data_dir)
    busy = (pending(data_dir) or {}).get('previous')
    return [path.name for path in sorted(root.iterdir(), reverse=True) if path.is_dir() and path.name != busy] if root.is_dir() else []


def previous_workspaces(data_dir: Path) -> list[dict]:
    """The workspaces that restores replaced, newest first."""
    return [{'name': name, 'bytes': sum(entry.stat().st_size for entry in (previous_root(data_dir) / name).rglob('*')
                                        if entry.is_file() and not entry.is_symlink())} for name in previous_names(data_dir)]


def remove_previous(data_dir: Path, name: str) -> bool:
    """Delete one replaced workspace, at the person's request."""
    if name not in previous_names(data_dir):
        return False
    # Its model files may be on another drive. Without that drive nothing is deleted, so nothing is forgotten there.
    if not file_location.remove_with(previous_root(data_dir) / name):
        raise file_location.FilesAway
    shutil.rmtree(previous_root(data_dir) / name)
    return True
