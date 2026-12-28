"""Keep the computer from falling asleep while a model build is working.

``hold()`` asks the operating system not to sleep because nobody is typing, and ``release()`` takes that back. The
screen may still turn off, no power setting is changed, and closing a laptop's lid still puts it to sleep. On every
system the request belongs to this process: when the process dies, however it dies, the request goes with it.

- macOS: ``caffeinate -i``, told to end when this process does.
- Windows: ``SetThreadExecutionState``, which Windows drops when the calling thread ends. Hold and release from the
  same thread.
- Linux: ``systemd-inhibit``, wrapped around a command that ends when this process closes its input. While it is held,
  choosing Suspend from a menu is refused too, because desktops use the same request for both.

Nothing here may stop a build: a system without these tools gets one warning in the log and the state ``unsupported``.
"""
from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys
import time

log = logging.getLogger(__name__)
ON, UNSUPPORTED, RELEASED = 'on', 'unsupported', 'released'
CAFFEINATE = '/usr/bin/caffeinate'
REASON = 'A model build is working'
# A system that refused once is asked again after this long, not on every pass of the build runner.
RETRY_SECONDS = 300
# The tools stay running while they hold the request, so one that ends this soon was refused.
SETTLE_SECONDS = 0.3
ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001


def command(platform: str = sys.platform) -> list[str] | None:
    """The tool that holds the request on this system, or None when there is none."""
    if platform == 'darwin':
        return [CAFFEINATE, '-i', '-w', str(os.getpid())] if os.access(CAFFEINATE, os.X_OK) else None
    if platform.startswith('linux'):
        tool, wait = shutil.which('systemd-inhibit'), shutil.which('cat')
        return [tool, '--what=idle:sleep', '--who=ModelAnvil', f'--why={REASON}', '--mode=block', wait] if tool and wait else None
    return None


def _execution_state(flags: int) -> bool:
    import ctypes
    return bool(ctypes.windll.kernel32.SetThreadExecutionState(ctypes.c_uint(flags)))


class StayAwake:
    """One request for this process. ``state`` is '' until something first asks, then on, unsupported or released."""

    def __init__(self, platform: str = sys.platform):
        self.platform, self.state = platform, ''
        self._process: subprocess.Popen | None = None
        self._retry_at, self._warned = 0.0, False

    def __enter__(self) -> StayAwake:
        self.hold()
        return self

    def __exit__(self, *exc) -> None:
        self.release()

    def hold(self) -> str:
        """Ask, or check that the earlier request still stands. Safe to call again and again."""
        if self.state == ON and (self._process is None or self._process.poll() is None):
            return self.state
        if self.state == UNSUPPORTED and time.monotonic() < self._retry_at:
            return self.state
        try:
            held = _execution_state(ES_CONTINUOUS | ES_SYSTEM_REQUIRED) if self.platform == 'win32' else self._start()
        except Exception as exc:  # noqa: BLE001 - staying awake is a help, never a reason to stop a build
            log.debug('asking the system to stay awake failed: %s', exc)
            held = False
        self.state = ON if held else UNSUPPORTED
        if not held:
            self._retry_at = time.monotonic() + RETRY_SECONDS
            if not self._warned:
                self._warned = True
                log.warning('This computer cannot be kept awake from here, so a build pauses if it goes to sleep.')
        return self.state

    def _start(self) -> bool:
        arguments = command(self.platform)
        if arguments is None:
            return False
        process = subprocess.Popen(arguments, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            process.wait(SETTLE_SECONDS)
        except subprocess.TimeoutExpired:
            self._process = process
            return True
        process.stdin.close()
        return False

    def release(self) -> None:
        if not self.state:
            return
        process, self._process, was = self._process, None, self.state
        self.state = RELEASED
        try:
            if self.platform == 'win32':
                if was == ON:
                    _execution_state(ES_CONTINUOUS)
            elif process is not None:
                process.stdin.close()
                process.terminate()
                try:
                    process.wait(5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
        except Exception as exc:  # noqa: BLE001 - see hold()
            log.debug('letting the system sleep again failed: %s', exc)


# The one request of this process, held by whichever loop carries its builds.
builds = StayAwake()
