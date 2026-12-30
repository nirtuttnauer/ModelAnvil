"""Start the local API, managed GPU service and model build runner together with one lifecycle."""
import signal
import subprocess
import sys
import threading
import time

from django.conf import settings
from django.core.management import call_command
from django.core.management.base import BaseCommand, CommandError

from modelanvil import file_location

FIRST_DELAY, LONGEST_DELAY = 1.0, 300.0
# A service that ran this long was healthy, so its next stop is a new problem and it starts again quickly.
HEALTHY_SECONDS = 300.0


class Service:
    """One child process, started again after a growing delay whenever it stops (as desktop.py does)."""

    def __init__(self, name, command, *, clock=time.monotonic, start=subprocess.Popen):
        self.name, self.command, self.clock, self.start = name, command, clock, start
        self.delay, self.process, self.again_at, self.starts = FIRST_DELAY, None, clock(), 0

    def look(self):
        """Start the service when it is due. Returns ``(exit code, seconds until the next try)`` when it has just stopped."""
        now = self.clock()
        if self.process is None:
            if now >= self.again_at:
                self.process, self.started_at = self.start(self.command), now
                self.starts += 1
            return None
        code = self.process.poll()
        if code is None:
            return None
        if now - self.started_at >= HEALTHY_SECONDS:
            self.delay = FIRST_DELAY
        wait, self.process, self.again_at = self.delay, None, now + self.delay
        self.delay = min(self.delay * 2, LONGEST_DELAY)
        return code, wait


class Command(BaseCommand):
    help = 'Start ModelAnvil and its managed local training service; end users need only the browser.'

    def add_arguments(self, parser):
        parser.add_argument('addrport', nargs='?', default='127.0.0.1:8000')
        parser.add_argument('--device', default='mps:0')

    def handle(self, *args, **options):
        # A move of the model files takes effect now. The services below read the new place when they start.
        file_location.apply(settings.MODELANVIL_HOME)
        file_location.remove_old_later(settings.MODELANVIL_HOME)
        call_command('migrate', interactive=False, stdout=self.stdout)
        manage = str(settings.BASE_DIR / 'manage.py')
        web = Service('web server', [sys.executable, manage, 'runserver', options['addrport'], '--noreload'])
        services = [Service('training service', [sys.executable, manage, 'run_managed_training', '--device', options['device']]),
                    web, Service('model build runner', [sys.executable, manage, 'run_model_builds'])]
        if threading.current_thread() is threading.main_thread():
            # Stopped from outside (a service manager, a closed terminal): take the services down too.
            signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
        try:
            while True:
                for service in services:
                    stopped = service.look()
                    if stopped is None:
                        continue
                    code, wait = stopped
                    if service is web and service.starts == 1 and service.clock() - service.started_at < 10:
                        # A taken port or a wrong address does not get better by trying again.
                        raise CommandError('The web server could not start. See its error above.')
                    self.stderr.write(f'The {service.name} stopped (exit code {code}) and starts again in {wait:.0f} s. The others keep running.')
                time.sleep(0.5)
        except KeyboardInterrupt:
            pass
        finally:
            running = [service.process for service in services if service.process is not None]
            for process in running:
                if process.poll() is None:
                    process.terminate()
            for process in running:
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
