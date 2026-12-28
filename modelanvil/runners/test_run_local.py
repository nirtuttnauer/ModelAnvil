"""run_local: one service that stops is started again and never takes the others with it."""
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
from unittest import skipIf
import urllib.request

from django.conf import settings
from django.test import SimpleTestCase

from modelanvil.runners.management.commands.run_local import HEALTHY_SECONDS, Service


class ServiceTests(SimpleTestCase):
    def test_the_delay_grows_and_starts_over_after_a_healthy_run(self):
        now, children = [0.0], []

        def start(command):
            children.append(SimpleNamespace(code=None))
            children[-1].poll = lambda child=children[-1]: child.code
            return children[-1]
        service = Service('runner', ['x'], clock=lambda: now[0], start=start)
        waits = []
        for _ in range(11):
            service.look()
            self.assertIsNone(service.look())
            children[-1].code = 1
            code, wait = service.look()
            waits.append(wait)
            started = len(children)
            now[0] += wait - 0.1
            service.look()
            self.assertEqual(len(children), started, 'not before its delay is over')
            now[0] += 0.1
        self.assertEqual(waits, [1, 2, 4, 8, 16, 32, 64, 128, 256, 300, 300])
        service.look()
        now[0] += HEALTHY_SECONDS
        children[-1].code = 0
        self.assertEqual(service.look(), (0, 1))


@skipIf(os.name == 'nt', 'uses POSIX signals')
class LocalServicesTests(SimpleTestCase):
    def test_killing_the_build_runner_leaves_the_web_server_up_and_brings_the_runner_back(self):
        with tempfile.TemporaryDirectory() as home, socket.socket() as probe:
            probe.bind(('127.0.0.1', 0))
            address = f'127.0.0.1:{probe.getsockname()[1]}'
            probe.close()
            log = Path(home) / 'log.txt'
            env = {**os.environ, 'MODELANVIL_HOME': home, 'DJANGO_DEBUG': '1', 'MODELANVIL_UPDATE_CHECK': '0', 'PYTHONUNBUFFERED': '1'}
            with log.open('w') as output:
                local = subprocess.Popen([sys.executable, str(settings.BASE_DIR / 'manage.py'), 'run_local', address, '--device', 'cpu'],
                                         env=env, stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                self.until(lambda: self.healthy(address), log, 60)
                runner = self.until(lambda: self.child(local.pid, 'run_model_builds'), log, 20)
                web = self.child(local.pid, 'runserver')
                os.kill(runner, signal.SIGKILL)
                back = self.until(lambda: (pid := self.child(local.pid, 'run_model_builds')) and pid != runner and pid, log, 30)
                self.assertNotEqual(back, runner)
                self.assertTrue(self.healthy(address))
                self.assertEqual(self.child(local.pid, 'runserver'), web, 'the web server is the same process')
                self.assertIn('The model build runner stopped (exit code -9) and starts again in 1 s. The others keep running.', log.read_text())
                local.terminate()
                local.wait(30)
                self.assertFalse(self.healthy(address))
            finally:
                if local.poll() is None:
                    os.killpg(local.pid, signal.SIGKILL)
                    local.wait()

    def until(self, answer, log, seconds):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            if value := answer():
                return value
            time.sleep(0.2)
        self.fail('Nothing after %d s. The log says:\n%s' % (seconds, log.read_text()[-3000:]))

    @staticmethod
    def healthy(address):
        try:
            with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(f'http://{address}/api/v1/health/', timeout=2) as response:
                return response.status == 200
        except OSError:
            return False

    @staticmethod
    def child(parent, command):
        rows = subprocess.run(['ps', '-axo', 'pid=,ppid=,command='], capture_output=True, text=True, check=True).stdout
        for pid, ppid, line in re.findall(r'^\s*(\d+)\s+(\d+)\s+(.*)$', rows, re.M):
            if int(ppid) == parent and f' {command}' in line:
                return int(pid)
        return None
