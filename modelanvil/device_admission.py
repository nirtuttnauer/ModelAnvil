"""Exclusive local device use across cooperating processes under one OS account."""
from contextlib import contextmanager
import os
from pathlib import Path
import re
import stat

from django.conf import settings


class DeviceBusy(ValueError):
    pass


def _account():
    """The OS account: its uid on POSIX, its user name on Windows (which has no getuid)."""
    if hasattr(os, 'getuid'):
        return str(os.getuid())
    import getpass
    return getpass.getuser()


def host_key():
    """Stable local coordination namespace; remote hosts/accounts require separate qualification."""
    import hashlib,socket
    value=f'{socket.gethostname()}:{_account()}:{Path(settings.MODELANVIL_DEVICE_LOCK_ROOT).resolve()}'
    return hashlib.sha256(value.encode()).hexdigest()


def device_key(selector):
    if not isinstance(selector, str):
        raise ValueError('Select an explicit supported local device.')
    # vulkan:0 is qualified only as MoltenVK on this Apple GPU, so it shares the physical Apple lease;
    # the Vulkan runtime refuses any other device before loading.
    if selector in {'mps:0', 'mlx:0', 'vulkan:0'}:
        return 'apple-0'
    if selector == 'cpu':
        return 'cpu'
    if not re.fullmatch(r'(?:cuda|rocm|xpu):(?:0|[1-9][0-9]*)', selector):
        raise ValueError('Select an explicit supported local device.')
    return selector.replace(':', '-')


@contextmanager
def device_lease(selector, *, pass_descriptor=False):
    key = device_key(selector)
    if os.name == 'nt':
        with _windows_device_lease(key, pass_descriptor) as value:
            yield value
        return
    try:
        import fcntl
    except ImportError:
        raise ValueError('This local device admission runtime requires a qualified POSIX host.') from None
    root = Path(settings.MODELANVIL_DEVICE_LOCK_ROOT)
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    info = root.stat()
    if root.is_symlink() or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise ValueError('Device admission directory must be private and owned by this OS account.')
    descriptor = os.open(root / (key + '.lock'), os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077 or info.st_nlink != 1:
            raise ValueError('Device admission file must be a private regular file.')
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise DeviceBusy('This local device is busy in another inference or training process; retry when it finishes.') from None
        yield descriptor if pass_descriptor else key
    finally:
        os.close(descriptor)  # The OS also releases the lock if a process dies.


@contextmanager
def _windows_device_lease(key, pass_descriptor):
    """Windows: a byte-range lock on a file in the per-user lock folder.

    The folder lives under the account's own profile (the desktop app uses its
    data folder), whose ACL already limits it to that account, so the POSIX
    owner and mode checks have no Windows equivalent here.
    """
    import msvcrt
    root = Path(settings.MODELANVIL_DEVICE_LOCK_ROOT)
    root.mkdir(parents=True, exist_ok=True)
    if root.is_symlink():
        raise ValueError('Device admission directory must not be a link.')
    descriptor = os.open(root / (key + '.lock'), os.O_CREAT | os.O_RDWR | getattr(os, 'O_NOINHERIT', 0) | getattr(os, 'O_BINARY', 0), 0o600)
    try:
        try:
            msvcrt.locking(descriptor, msvcrt.LK_NBLCK, 1)
        except OSError:
            raise DeviceBusy('This local device is busy in another inference or training process; retry when it finishes.') from None
        yield descriptor if pass_descriptor else key
    finally:
        os.close(descriptor)  # Closing the file, or the process ending, releases the lock.


def device_available(selector):
    try:
        with device_lease(selector):
            return True
    except DeviceBusy:
        return False
