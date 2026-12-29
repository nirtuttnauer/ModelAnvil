"""The development web server keeps a page's requests waiting instead of refusing them, however it is started."""
import os
import subprocess
import sys
import tempfile

from django.conf import settings
from django.test import SimpleTestCase


class RunserverQueueTests(SimpleTestCase):
    def queue_of(self, *command):
        """The listen queue a fresh process asks for when it starts the web server with ``command``."""
        # Stands in for the operating system: says how long a queue was asked for and stops before serving.
        code = ('import os, runpy, socket, sys\n'
                'def listen(self, size=None):\n    print("queue", size, flush=True)\n    raise SystemExit(0)\n'
                'socket.socket.listen = listen\n'
                'sys.argv = sys.argv[1:]\n'
                'sys.path.insert(0, os.path.dirname(sys.argv[0]))\n'  # as "python script.py" does
                'runpy.run_path(sys.argv[0], run_name="__main__")\n')
        with tempfile.TemporaryDirectory() as home:
            env = {**os.environ, 'MODELANVIL_HOME': home, 'DJANGO_DEBUG': '1', 'DATABASE_ENGINE': 'sqlite', 'DATABASE_NAME': 'empty.db'}
            done = subprocess.run([sys.executable, '-c', code, *command, 'runserver', '127.0.0.1:0', '--noreload', '--skip-checks'],
                                  cwd=settings.BASE_DIR, env=env, capture_output=True, text=True, timeout=120)
        lines = [line for line in done.stdout.splitlines() if line.startswith('queue ')]
        self.assertTrue(lines, done.stdout + done.stderr)
        return int(lines[-1].split()[1])

    def test_manage_py_and_other_scripts_ask_for_a_long_queue(self):
        for script in ('manage.py', 'scripts/e2e_builds.py'):
            with self.subTest(script=script):
                self.assertGreaterEqual(self.queue_of(str(settings.BASE_DIR / script)), 128)
