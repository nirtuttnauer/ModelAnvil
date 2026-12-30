"""Where ModelAnvil keeps its large files, and how they move to another folder, such as one on an external drive.

Models, checkpoints, uploads and downloaded starter models can live in a folder the person picks. The database, the
keys and the logs always stay in the data folder on the computer, so a drive that is unplugged in the middle of
something can't damage them, and ModelAnvil still opens without it.

``file-location.json``      in the data folder: the folder in use. No file means the data folder itself.
``modelanvil-files.json``   in the chosen folder: which installation it belongs to. Without it the drive counts as not
                            connected, and nothing is written there. An empty mount point is not mistaken for the drive.
``file-move.json``          in the data folder: a move that is under way.

A move copies while ModelAnvil works, and reads every copied file back. It takes effect at the next start, before
anything opens a file: that start copies what is new, drops what was deleted meanwhile, and writes
``file-location.json``. Only then are the old files deleted. A start that was killed half way is finished by the next.

``copying``   the copy was not finished. The next start throws the unfinished copy away.
``ready``     everything is copied; waiting for a restart.
``remove``    the new folder is in use, and the old files are being deleted.

This module must not import Django: it runs before settings are loaded.
"""
from __future__ import annotations

import errno
import hashlib
import json
import logging
import os
import secrets
import shutil
import sys
import threading
import time
from pathlib import Path
from typing import Callable, Iterator

LOCATION = 'file-location.json'
JOURNAL = 'file-move.json'
OUTCOME = 'file-move-outcome.json'
MARKER = 'modelanvil-files.json'
FOLDER = 'ModelAnvil files'
TEMPORARY = 'temporary'
# Name in a chosen folder -> place in the data folder. A source checkout may hold other things in data/, so only the
# starter models that ModelAnvil downloads there are named (runners/training/managed.py: model_directory).
PIECES = {'artifacts': 'storage/artifacts',
          'starter-models/smollm2-1.7b-instruct': 'data/smollm2-1.7b-instruct',
          'starter-models/smollm2-135m-instruct': 'data/smollm2-135m-instruct'}
KEEP_FREE = 2 * 10**9
BLOCK = 4 * 1024 * 1024
# File systems on external drives store times in steps of up to two seconds.
TIME_STEP = 2.0
NO_LINKS = {errno.EPERM, errno.ENOSYS, errno.EINVAL, getattr(errno, 'ENOTSUP', errno.EPERM), getattr(errno, 'EOPNOTSUPP', errno.EPERM)}
AWAY = 'The drive with your model files is not connected. Connect it and try again.'
log = logging.getLogger(__name__)


class FilesAway(OSError):
    """The chosen folder can't be reached, most likely because its drive is unplugged."""

    def __init__(self, folder=None):
        super().__init__(errno.ENXIO, AWAY)
        self.folder = folder

    def __str__(self):
        return AWAY


class MoveError(Exception):
    """A move that can't start or go on, with a reason for the person."""


class MoveStopped(Exception):
    pass


def _read(path: Path) -> dict | None:
    try:
        value = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def _write(path: Path, value: dict) -> None:
    temporary = path.with_name(path.name + '.tmp')
    with open(temporary, 'w', encoding='utf-8') as handle:
        json.dump(value, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


# -- where the files are ----------------------------------------------------------------------------------------------
def location(home) -> dict | None:
    """``{folder, id, links}`` of the chosen folder, or None while the files are in the data folder."""
    path = Path(home) / LOCATION
    value = _read(path)
    if value is None and path.exists():
        # Falling back to the data folder would show an empty model store and write new files beside the real one.
        raise MoveError(f'{path} can\'t be read. It says which folder holds your model files.')
    return value


def connected(folder) -> bool:
    return (Path(folder) / MARKER).is_file()


def require(folder) -> None:
    if folder and not connected(folder):
        raise FilesAway(folder)


def _belongs(folder, identity) -> bool:
    return (_read(Path(folder) / MARKER) or {}).get('id') == identity


def pieces(home, folder=None) -> dict[str, Path]:
    return {name: Path(folder) / name if folder else Path(home) / place for name, place in PIECES.items()}


def journal(home) -> dict | None:
    return _read(Path(home) / JOURNAL)


def outcome(home) -> dict | None:
    return _read(Path(home) / OUTCOME)


def dismiss_outcome(home) -> None:
    (Path(home) / OUTCOME).unlink(missing_ok=True)


def _end(home, result: str, **details) -> None:
    _write(Path(home) / OUTCOME, {'result': result, 'at': int(time.time()), **details})
    (Path(home) / JOURNAL).unlink(missing_ok=True)


# -- copying ----------------------------------------------------------------------------------------------------------
def _files(root: Path) -> Iterator[tuple[str, os.stat_result]]:
    """Every stored file under ``root``. Half-written uploads belong to a running process and stay behind."""
    def failed(error: OSError):
        if not isinstance(error, FileNotFoundError):
            raise error

    for folder, folders, names in os.walk(root, onerror=failed):
        for name in (*folders, *names):
            if os.path.islink(os.path.join(folder, name)):
                raise MoveError(f'{os.path.join(folder, name)} is a link to another place. Replace it with the real file, then try again.')
        for name in names:
            if name.startswith('.upload-'):  # artifacts/storage.py: put
                continue
            path = Path(folder, name)
            try:
                yield path.relative_to(root).as_posix(), path.stat()
            except FileNotFoundError:
                continue  # deleted a moment ago


def _same(old: os.stat_result, new: os.stat_result) -> bool:
    return old.st_size == new.st_size and abs(old.st_mtime - new.st_mtime) <= TIME_STEP


def measure(roots: dict[str, Path]) -> tuple[int, int]:
    """``(bytes, files)`` stored under the pieces."""
    size = count = 0
    for root in roots.values():
        for _, info in _files(root):
            size, count = size + info.st_size, count + 1
    return size, count


def _digest(path: Path, stop) -> str:
    """Read a file from the drive itself where the system allows it, not from the copy still in memory."""
    sha = hashlib.sha256()
    with open(path, 'rb') as handle:
        if sys.platform == 'darwin':
            import fcntl
            fcntl.fcntl(handle.fileno(), 48, 1)  # F_NOCACHE
        while block := handle.read(BLOCK):
            if stop():
                raise MoveStopped
            sha.update(block)
    return sha.hexdigest()


def _copy(source: Path, target: Path, info: os.stat_result, advance, stop) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + '.moving')
    sha = hashlib.sha256()
    try:
        with open(source, 'rb') as reader, open(partial, 'wb') as writer:
            while block := reader.read(BLOCK):
                if stop():
                    raise MoveStopped
                writer.write(block)
                sha.update(block)
                advance(len(block))
            writer.flush()
            os.fsync(writer.fileno())
        if _digest(partial, stop) != sha.hexdigest():
            raise MoveError(f'{target} did not read back the way it was written. The drive may be failing, so nothing was moved.')
        os.utime(partial, ns=(info.st_atime_ns, info.st_mtime_ns))
        os.replace(partial, target)
    finally:
        partial.unlink(missing_ok=True)


def _sync(source: dict[str, Path], target: dict[str, Path], *, progress=lambda done, total: None, stop=lambda: False) -> int:
    """Make ``target`` hold exactly the files of ``source``. Returns the bytes copied."""
    wanted, extra = [], []
    for name, root in source.items():
        have = dict(_files(target[name])) if target[name].is_dir() else {}
        for relative, info in _files(root):
            found = have.pop(relative, None)
            if found is None or not _same(info, found):
                wanted.append((root / relative, target[name] / relative, info))
        extra += [target[name] / relative for relative in have]
    # A file deleted since the first copy must not come back.
    for path in extra:
        path.unlink(missing_ok=True)
    total, done = sum(info.st_size for *_, info in wanted), 0

    def advance(count: int) -> None:
        nonlocal done
        done += count
        progress(done, total)

    progress(0, total)
    for old, new, info in wanted:
        try:
            _copy(old, new, info, advance, stop)
        except FileNotFoundError:
            if old.exists():
                raise
    return done


def _links(folder: Path) -> bool:
    """Whether the file system can give one file two names. Loading a model with an adapter needs that."""
    first, second = folder / '.link-a', folder / '.link-b'
    try:
        first.write_bytes(b'')
        os.link(first, second)
        return True
    except OSError as error:
        if error.errno in NO_LINKS:
            return False
        raise
    finally:
        first.unlink(missing_ok=True)
        second.unlink(missing_ok=True)


# -- a move -----------------------------------------------------------------------------------------------------------
def _new_folder(parent: Path) -> Path:
    for number in range(1, 100):
        folder = parent / (FOLDER if number == 1 else f'{FOLDER} {number}')
        try:
            folder.mkdir()
            return folder
        except FileExistsError:
            continue
    raise MoveError(f'{parent} already has too many folders named {FOLDER}.')


def reason(error: OSError) -> str:
    if error.errno == errno.ENOSPC:
        return 'There is not enough free space.'
    if error.errno == errno.EFBIG:
        return 'One of your files is larger than this drive\'s format allows. Use a drive formatted as APFS, NTFS, ext4 or exFAT.'
    return f'{error.strerror or type(error).__name__}{f" ({error.filename})" if error.filename else ""}.'


def prepare(home, chosen, *, progress: Callable[[int, int], None] = lambda done, total: None,
            stop: Callable[[], bool] = lambda: False) -> dict:
    """Copy every large file into a new folder inside ``chosen``, or back into the data folder when it is None.

    ModelAnvil can keep working meanwhile. Nothing is switched or deleted before the next start."""
    home = Path(home).resolve()
    now = location(home)
    if journal(home):
        raise MoveError('Your files are already being moved. Restart ModelAnvil to finish that first.')
    if now and not connected(now['folder']):
        raise MoveError(AWAY)
    if not now and chosen is None:
        raise MoveError('Your files are already on this computer.')
    dismiss_outcome(home)
    source = pieces(home, now and now['folder'])
    try:
        size, _ = measure(source)
        if chosen is None:
            parent, folder, identity = home, None, None
        else:
            parent = Path(chosen).resolve()
            if not parent.is_dir():
                raise MoveError(f'{parent} is not a folder that can be used.')
            inside = [home, *(root.resolve() for root in source.values()), *([Path(now['folder']).resolve()] if now else [])]
            if any(parent.is_relative_to(root) for root in inside):
                raise MoveError('That folder is inside ModelAnvil\'s own data. Choose another one.')
        free = shutil.disk_usage(parent).free
        if free < size + KEEP_FREE:
            raise MoveError(f'Your files take {size / 1e9:.1f} GB, 2 GB must stay free, and that disk has {free / 1e9:.1f} GB free.')
        if chosen is not None:
            folder, identity = _new_folder(parent), secrets.token_hex(16)
        elif any(True for root in pieces(home).values() if root.is_dir() for _ in _files(root)):
            raise MoveError('The data folder on this computer already holds model files, so nothing was moved back over them.')
        state = {'state': 'copying', 'from': now, 'to': folder and {'folder': str(folder), 'id': identity}, 'bytes': size}
        _write(home / JOURNAL, state)
    except OSError as error:
        raise MoveError(f'That folder can\'t be used: {reason(error)}') from error
    try:
        if folder:
            _write(folder / MARKER, {'id': identity, 'what': 'Model files of a ModelAnvil installation. ModelAnvil needs this folder.'})
            state['to']['links'] = _links(folder)
        target = pieces(home, folder)
        copied = _sync(source, target, progress=progress, stop=stop)
        if copied:
            _sync(source, target, stop=stop)  # what was written while the first pass ran
        state.update(state='ready', bytes=measure(target)[0])
        _write(home / JOURNAL, state)
    except BaseException as error:
        _discard(home, state)
        (home / JOURNAL).unlink(missing_ok=True)
        if isinstance(error, OSError):
            raise MoveError(f'The files could not be copied: {reason(error)} Nothing was moved.') from error
        raise
    return state


def _remove(home: Path, place: dict | None) -> bool:
    """Delete the large files of one place. False when its drive is not connected."""
    if place:
        if not _belongs(place['folder'], place['id']):
            return False
        folder = Path(place['folder'])
        for name in (*PIECES, TEMPORARY):
            if (folder / name).exists():
                shutil.rmtree(folder / name)
        (folder / MARKER).unlink()
        for left in (folder / 'starter-models', folder):
            try:
                left.rmdir()
            except OSError:
                pass  # the person keeps something else in there
        return True
    for root in pieces(home).values():
        if root.is_symlink():
            root.unlink()
        elif root.exists():
            shutil.rmtree(root)
    return True


def _discard(home: Path, state: dict) -> None:
    """Throw away a copy that is not in use."""
    try:
        if not _remove(home, state['to']):
            Path(state['to']['folder']).rmdir()  # stopped before it was marked, so it is still empty
    except OSError:
        log.warning('An unfinished copy could not be deleted from %s.', (state['to'] or {}).get('folder', home))


def cancel(home) -> bool:
    """Drop a finished copy that nothing uses yet."""
    home, state = Path(home).resolve(), journal(home)
    if not state or state['state'] != 'ready' or location(home) == state['to']:
        return False
    _discard(home, state)
    (home / JOURNAL).unlink(missing_ok=True)
    return True


def refresh(home, *, progress=lambda done, total: None, stop=lambda: False) -> None:
    """Copy what changed since the move was prepared, so the restart itself is quick."""
    home, state = Path(home).resolve(), journal(home)
    if not state or state['state'] != 'ready':
        raise MoveError('There are no copied files to switch to.')
    for place in (state['from'], state['to']):
        if place and not _belongs(place['folder'], place['id']):
            raise MoveError(AWAY)
    try:
        _sync(pieces(home, state['from'] and state['from']['folder']), pieces(home, state['to'] and state['to']['folder']), progress=progress, stop=stop)
    except OSError as error:
        raise MoveError(f'The files could not be copied: {reason(error)} Nothing was moved.') from error


def apply(home) -> None:
    """Finish a move. Call it at a start, before anything reads settings or opens a file."""
    home = Path(home).resolve()
    state = journal(home)
    if state is None:
        return
    if state['state'] == 'copying':
        _discard(home, state)
        _end(home, 'failed', reason='ModelAnvil was closed before the copy was finished. Your files are where they were.')
        return
    if state['state'] != 'ready':
        return
    if location(home) != state['to']:
        try:
            refresh(home)
        except MoveError as error:
            if str(error) == AWAY:
                return  # the old place is still in use; the next start with the drive finishes this
            log.warning('The move of the model files was not finished: %s', error)
            _discard(home, state)
            _end(home, 'failed', reason=str(error))
            return
        if state['to']:
            _write(home / LOCATION, state['to'])
        else:
            (home / LOCATION).unlink()
    _write(home / JOURNAL, {**state, 'state': 'remove'})


def remove_old(home) -> None:
    """Delete the files of the place that was left. Call it once ModelAnvil runs with the new one."""
    home = Path(home).resolve()
    state = journal(home)
    if not state or state['state'] != 'remove':
        return
    to = state['to']
    if to and not _belongs(to['folder'], to['id']):
        return  # never delete the old files while the new ones can't be seen
    try:
        removed = _remove(home, state['from'])
    except OSError as error:
        log.warning('Old model files could not be deleted: %s', error)
        removed = False
    _end(home, 'moved', bytes=state.get('bytes'), folder=to and to['folder'],
         left_behind=None if removed else (state['from'] or {}).get('folder', str(home)))


def remove_old_later(home) -> None:
    if (journal(home) or {}).get('state') == 'remove':
        threading.Thread(target=remove_old, args=(home,), name='remove-old-files', daemon=True).start()


def find_again(home, chosen) -> bool:
    """The drive came back under another name: use the folder in ``chosen`` that has this installation's mark."""
    now = location(home)
    if not now or connected(now['folder']):
        return False
    chosen = Path(chosen).resolve()
    for folder in (chosen, *sorted(chosen.glob(f'{FOLDER}*'))):
        if _belongs(folder, now['id']):
            _write(Path(home) / LOCATION, {**now, 'folder': str(folder)})
            return True
    return False


def remove_with(home) -> bool:
    """Delete the chosen folder of a workspace that is being deleted as a whole. False when its drive is not connected."""
    now = location(home)
    return now is None or _remove(Path(home), now)
