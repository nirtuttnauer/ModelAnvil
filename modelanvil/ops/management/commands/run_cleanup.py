"""Remove everything whose time limit has passed. Servers run it next to the API with ``--loop``."""
from __future__ import annotations

import signal
import threading
import time

from django.core.management.base import BaseCommand, CommandError
from django.db import close_old_connections

from modelanvil.ops import cleanup


class Command(BaseCommand):
    help = 'Remove data past its time limit: failures, model memory, measurements, saved answers, app feedback and unfinished uploads.'

    def add_arguments(self, parser):
        parser.add_argument('--loop', action='store_true', help='Keep running and clean up whenever it is due.')
        parser.add_argument('--interval', type=float, default=cleanup.POLL_SECONDS, help='Seconds between looks at what is due.')

    def handle(self, *args, loop=False, interval=cleanup.POLL_SECONDS, **options):
        if interval <= 0:
            raise CommandError('--interval must be positive')
        if loop and threading.current_thread() is threading.main_thread():
            # Containers are stopped with SIGTERM. The batch in hand is a transaction, so nothing is left half done.
            signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
        try:
            while True:
                try:
                    ran = cleanup.run_due(pause=0.05 if loop else 0.0)
                    if ran or not loop:
                        self.stdout.write(f'cleaned={ran}')
                except Exception as exc:  # noqa: BLE001 - a database that is restarting must not end the service
                    if not loop:
                        raise
                    self.stderr.write(f'A clean-up pass failed ({type(exc).__name__}). It tries again.')
                finally:
                    if loop:
                        close_old_connections()
                if not loop:
                    return
                time.sleep(interval)
        except KeyboardInterrupt:
            self.stdout.write('Clean-up stopped.')
