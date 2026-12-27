"""The check that a build on this computer reaches nothing outside it (scripts/local_only_build.py).

These tests cover the check itself. The complete build runs in CI's golden-path job, which has the training packages.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from django.conf import settings
from django.test import SimpleTestCase

from scripts import local_only_build

NOTHING = {'state': 'nothing', 'calls': [], 'downloads': []}
#: 203.0.113.0/24 is reserved for examples, so even a broken guard would reach nobody.
REACH = 'import socket\ntry:\n    socket.create_connection(({host!r}, 443), timeout=1)\nexcept OSError as error:\n    print(error)\n'


class GuardTests(SimpleTestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(); self.addCleanup(folder.cleanup)
        self.log = Path(folder.name) / 'outside.jsonl'

    def python(self, code, *flags):
        env = {**os.environ, 'PYTHONPATH': str(local_only_build.GUARD), 'MODELANVIL_OUTSIDE_LOG': str(self.log)}
        done = subprocess.run([sys.executable, *flags, '-c', code], env=env, capture_output=True, text=True, cwd=settings.BASE_DIR, timeout=60)
        self.assertEqual(done.returncode, 0, done.stderr)
        return done.stdout

    def test_an_attempt_in_a_child_process_fails_the_check_and_names_the_address_even_when_the_code_hides_it(self):
        for host in ('203.0.113.7', 'models.example'):
            with self.subTest(host=host):
                child = REACH.format(host=host)
                said = self.python(f'import subprocess, sys\nprint(subprocess.run([sys.executable, "-c", {child!r}], capture_output=True, text=True).stdout)')
                self.assertIn('Refused a connection outside this computer', said)
                with self.assertRaisesMessage(local_only_build.Failed, f'Tried to reach outside this computer: {host}:443'):
                    local_only_build.judge(self.log, NOTHING)
                self.log.unlink()

    def test_connections_inside_this_computer_pass(self):
        self.python('import socket\ns = socket.create_server(("127.0.0.1", 0))\nsocket.create_connection(("localhost", s.getsockname()[1])).close()')
        self.assertEqual(local_only_build.attempts(self.log), ([], [], 1))

    def test_a_program_the_guard_cannot_see_into_fails_the_check(self):
        self.python('import subprocess, sys\nsubprocess.run([sys.executable, "-I", "-c", "pass"])')
        with self.assertRaisesMessage(local_only_build.Failed, 'could not be watched'):
            local_only_build.judge(self.log, NOTHING)

    def test_too_few_watched_processes_or_a_recorded_call_is_not_a_pass(self):
        with self.assertRaisesMessage(local_only_build.Failed, 'Only 0 processes'):
            local_only_build.judge(self.log, NOTHING)
        self.log.write_text(''.join(json.dumps({'kind': 'watching', 'pid': n, 'program': ''}) + '\n' for n in range(4)))
        self.assertEqual(local_only_build.judge(self.log, NOTHING), 4)
        for sent in ({'state': 'sent', 'calls': [{'host': 'api.provider.example'}]}, {'state': 'not_recorded', 'calls': []}):
            with self.assertRaisesMessage(local_only_build.Failed, 'recorded calls outside'):
                local_only_build.judge(self.log, sent)
