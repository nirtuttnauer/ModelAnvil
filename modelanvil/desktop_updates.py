"""The desktop app's update hand-off between the shell and the web app.

The desktop shell (desktop/src-tauri/src/updater.rs) checks for, downloads and
verifies updates. It shares what it is doing with the backend through small
JSON files in ``<data folder>/updates/``, so the web app can show the update
in the workspace and ask for a restart without any IPC bridge:

``state.json``     written by the shell: idle, checking, downloading, ready,
                   installing or error, with the version, notes and progress,
                   and the public key this app checks updates with.
``request.json``   written here when the person presses "Restart now" or
                   "Check now"; the shell polls for it and removes it.
``pending.json``   written by the shell just before it installs an update.
``outcome.json``   written by the shell on the first start after an update:
                   ``updated``, ``rolled_back`` or ``rollback_failed``.
``rollback/``      a copy of the database taken before a new version migrates
                   it, so a rollback can put the old schema back.
``db-version``     the version that last migrated the database.

Everything here is best effort: a missing or unreadable file means "nothing to
show", never an error page.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import sqlite3
import time
from pathlib import Path

ACTIONS = ('install', 'check')
STATES = ('idle', 'checking', 'downloading', 'ready', 'installing', 'error')
REQUEST_TTL = 10 * 60
# A state file the shell stopped refreshing means the shell is gone or old.
STATE_STALE_AFTER = 24 * 60 * 60


def updates_dir(data_dir: Path) -> Path:
    return Path(data_dir) / 'updates'


def _read(path: Path) -> dict | None:
    try:
        value = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def _write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value), encoding='utf-8')
    os.replace(temporary, path)


def _text(value, limit: int = 200) -> str | None:
    return str(value)[:limit] if isinstance(value, (str, int, float)) and str(value) else None


def _number(value) -> int | None:
    return int(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0 else None


def update_key(encoded) -> dict | None:
    """The ID and SHA-256 fingerprint of the app's update key, to compare with desktop/README.md."""
    try:
        raw = base64.b64decode(base64.b64decode(encoded).decode().splitlines()[1])
    except (TypeError, ValueError, IndexError):
        return None
    if len(raw) != 42 or raw[:2] != b'Ed':
        return None
    digest = hashlib.sha256(raw[10:]).hexdigest().upper()
    return {'id': raw[9:1:-1].hex().upper(), 'fingerprint': ' '.join(digest[i:i + 4] for i in range(0, 64, 4))}


def status(data_dir: Path, *, now: float | None = None) -> dict:
    """What the desktop shell reports, cleaned up for the web app."""
    folder = updates_dir(data_dir)
    clock = time.time() if now is None else now
    raw = _read(folder / 'state.json') or {}
    state = raw.get('state') if raw.get('state') in STATES else 'idle'
    updated_at = _number(raw.get('updated_at')) or 0
    if state not in ('idle', 'ready') and clock - updated_at > STATE_STALE_AFTER:
        state = 'idle'
    result = {
        'state': state,
        'version': _text(raw.get('version'), 64),
        'notes': _text(raw.get('notes'), 4000),
        'downloaded': _number(raw.get('downloaded')),
        'total': _number(raw.get('total')),
        'error': _text(raw.get('error'), 500),
        'checked_at': _number(raw.get('checked_at')),
        'automatic': raw.get('automatic') is not False,
        'available': raw.get('configured') is not False and bool(raw),
        'requested': None,
        'key': update_key(raw.get('public_key')),
    }
    pending = _read(folder / 'request.json') or {}
    # A request the shell never picked up (it quit, or is an older build) stops showing after a while.
    if pending.get('action') in ACTIONS and clock - (_number(pending.get('at')) or 0) <= REQUEST_TTL:
        result['requested'] = pending['action']
    outcome = _read(folder / 'outcome.json')
    if outcome and outcome.get('result') in ('updated', 'rolled_back', 'rollback_failed'):
        result['outcome'] = {
            'result': outcome['result'],
            'version': _text(outcome.get('version'), 64),
            'from': _text(outcome.get('from'), 64),
            'failed_version': _text(outcome.get('failed_version'), 64),
            'reason': _text(outcome.get('reason'), 500),
            'notes': _text(outcome.get('notes'), 4000),
            'at': _number(outcome.get('at')),
        }
    return result


def request(data_dir: Path, action: str, *, now: float | None = None) -> None:
    """Ask the shell to install the downloaded update or check now."""
    if action not in ACTIONS:
        raise ValueError(f'Unknown update action: {action}')
    _write(updates_dir(data_dir) / 'request.json', {'action': action, 'at': int(time.time() if now is None else now)})


def dismiss_outcome(data_dir: Path) -> None:
    """The person has seen the "updated" or "went back" notice."""
    path = updates_dir(data_dir) / 'outcome.json'
    try:
        os.replace(path, path.with_name('outcome.seen.json'))
    except FileNotFoundError:
        pass


def snapshot_before_migrate(data_dir: Path, version: str, database: Path) -> dict | None:
    """Copy the database before a new version migrates it.

    Runs on every start; it only copies when the database was last migrated
    by a different version. The copy is what a rollback restores, since an
    older version cannot read a newer schema. One snapshot is kept: when a
    version's migration fails, the marker still names the old version and the
    next start must keep the copy taken before the first attempt, not replace
    it with the already half-migrated database.
    """
    folder = updates_dir(data_dir)
    marker = folder / 'db-version'
    try:
        previous = marker.read_text(encoding='utf-8').strip() or None
    except OSError:
        previous = None
    if previous == version or not Path(database).is_file():
        return None
    target_dir = folder / 'rollback'
    existing = _read(target_dir / 'snapshot.json') or {}
    if (existing.get('from') == previous and existing.get('to') == version
            and (target_dir / 'modelanvil.db').is_file()):
        return None
    target_dir.mkdir(parents=True, exist_ok=True)
    temporary = target_dir / 'modelanvil.db.tmp'
    temporary.unlink(missing_ok=True)
    source = sqlite3.connect(f'file:{database}?mode=ro', uri=True)
    try:
        copy = sqlite3.connect(temporary)
        try:
            source.backup(copy)
        finally:
            copy.close()
    finally:
        source.close()
    os.replace(temporary, target_dir / 'modelanvil.db')
    snapshot = {'from': previous, 'to': version, 'at': int(time.time())}
    _write(target_dir / 'snapshot.json', snapshot)
    return snapshot


def record_migrated(data_dir: Path, version: str) -> None:
    marker = updates_dir(data_dir) / 'db-version'
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(version, encoding='utf-8')


def running_jobs() -> int:
    """Jobs a restart would interrupt."""
    try:
        from modelanvil.jobs.models import Job
        return Job.all_objects.filter(status__in=['queued', 'running']).count()
    except Exception:  # noqa: BLE001 - only a hint for the restart prompt
        return 0
