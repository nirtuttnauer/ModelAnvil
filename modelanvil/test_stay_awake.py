"""Keeping the computer awake: what each system is asked, that it is taken back, and that a crash takes it back too."""
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import skipIf, skipUnless
from unittest.mock import Mock, patch

from modelanvil import stay_awake

ROOT = Path(__file__).resolve().parent.parent
HOLD_AND_WAIT = ('import sys, time; from modelanvil import stay_awake as s; s.CAFFEINATE = sys.argv[2]; h = s.StayAwake(sys.argv[1]);'
                 'print(h.hold(), h._process.pid, flush=True); time.sleep(60)')
WINDOWS = 'modelanvil.stay_awake._execution_state'


def script(folder, name, body):
    path = Path(folder) / name
    path.write_text(f'#!/bin/sh\n{body}\n')
    path.chmod(0o755)
    return str(path)


def alive(pid):
    """Whether a process still runs. One that ended but was not collected yet (a zombie) does not."""
    state = subprocess.run(['ps', '-o', 'stat=', '-p', str(pid)], capture_output=True, text=True).stdout.strip()
    return bool(state) and not state.startswith('Z')


@skipIf(os.name == 'nt', 'shell scripts stand in for the tools')
class ToolTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name

    def linux(self, body='shift 4; exec "$@"'):
        script(self.folder, 'systemd-inhibit', body)
        path = patch.dict(os.environ, {'PATH': f'{self.folder}:{os.environ["PATH"]}'})
        path.start()
        self.addCleanup(path.stop)
        return stay_awake.StayAwake('linux')

    def test_what_each_system_is_asked(self):
        with patch.object(stay_awake, 'CAFFEINATE', script(self.folder, 'caffeinate', 'sleep 60')):
            # -i: no idle sleep, the screen may turn off. -w: end when this process does, also after a crash.
            self.assertEqual(stay_awake.command('darwin')[1:], ['-i', '-w', str(os.getpid())])
        self.linux()
        arguments = stay_awake.command('linux')
        self.assertEqual(arguments[1:5], ['--what=idle:sleep', '--who=ModelAnvil', '--why=A model build is working', '--mode=block'])
        self.assertIsNone(stay_awake.command('freebsd'))

    def test_macos_holds_one_tool_and_releases_it(self):
        with patch.object(stay_awake, 'CAFFEINATE', script(self.folder, 'caffeinate', 'exec sleep 60')):
            awake = stay_awake.StayAwake('darwin')
            with awake:
                pid = awake._process.pid
                self.assertEqual((awake.hold(), awake._process.pid), ('on', pid))  # asking again starts nothing new
                self.assertTrue(alive(pid))
                os.kill(pid, signal.SIGKILL)  # someone ended the tool: the next ask starts it again
                awake._process.wait()
                self.assertEqual(awake.hold(), 'on')
                pid = awake._process.pid
            self.assertEqual(awake.state, 'released')
            self.assertFalse(alive(pid))
            awake.release()

    def test_linux_holds_and_releases(self):
        awake = self.linux()
        self.assertEqual(awake.hold(), 'on')
        pid = awake._process.pid
        awake.release()
        self.assertFalse(alive(pid))

    def crash(self, platform, tool=''):
        child = subprocess.Popen([sys.executable, '-c', HOLD_AND_WAIT, platform, tool], cwd=ROOT, stdout=subprocess.PIPE, text=True)
        self.addCleanup(child.stdout.close)
        state, pid = child.stdout.readline().split()
        self.assertEqual(state, 'on')
        self.assertTrue(alive(pid))
        child.send_signal(signal.SIGKILL)
        child.wait()
        deadline = time.monotonic() + 10
        while alive(pid) and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertFalse(alive(pid), 'the request outlived the process that made it')

    def test_a_killed_process_leaves_nothing_behind_on_linux(self):
        self.linux()
        self.crash('linux')

    def test_a_killed_process_leaves_nothing_behind_on_macos(self):
        # Off a Mac, a script stands in that keeps caffeinate's promise for -w: it ends when that process does.
        real = sys.platform == 'darwin'
        self.crash('darwin', stay_awake.CAFFEINATE if real else script(self.folder, 'caffeinate', 'while kill -0 "$3" 2>/dev/null; do sleep 0.1; done'))

    @skipUnless(sys.platform == 'darwin', 'asks the real macOS power manager')
    def test_macos_lists_the_request_while_it_is_held(self):
        held = lambda pid: f'pid {pid}(caffeinate)' in subprocess.run(['pmset', '-g', 'assertions'], capture_output=True, text=True).stdout  # noqa: E731
        awake = stay_awake.StayAwake()
        with awake:
            pid = awake._process.pid
            self.assertTrue(held(pid))
        self.assertFalse(held(pid))

    def test_a_missing_or_refusing_tool_warns_once_and_never_raises(self):
        refused = self.linux('exit 1')
        missing = stay_awake.StayAwake('darwin')
        broken = stay_awake.StayAwake('darwin')
        broken._start = Mock(side_effect=OSError('no more processes'))
        with patch.object(stay_awake, 'CAFFEINATE', f'{self.folder}/nothing-here'):
            for awake in (refused, missing, broken, stay_awake.StayAwake('freebsd')):
                with self.subTest(platform=awake.platform), self.assertLogs(stay_awake.log, 'WARNING') as logs:
                    for _ in range(3):
                        self.assertEqual(awake.hold(), 'unsupported')
                    awake._retry_at = 0  # asked again later: still refused, still one warning
                    self.assertEqual(awake.hold(), 'unsupported')
                    awake.release()
                self.assertEqual(len(logs.records), 1)


class WindowsTests(unittest.TestCase):
    def test_windows_sets_and_clears_the_execution_state(self):
        with patch(WINDOWS, return_value=True) as call:
            awake = stay_awake.StayAwake('win32')
            with awake:
                self.assertEqual((awake.state, awake.hold()), ('on', 'on'))
        self.assertEqual([c.args[0] for c in call.call_args_list], [0x80000001, 0x80000000])  # never the flag that keeps the screen on

    def test_windows_refusing_is_reported(self):
        with patch(WINDOWS, return_value=False), self.assertLogs(stay_awake.log, 'WARNING'):
            self.assertEqual(stay_awake.StayAwake('win32').hold(), 'unsupported')
