"""Carry model builds through their steps until they finish. Run it next to the training service."""
import logging
import signal
import threading
import time

from django.core.management.base import BaseCommand
from django.db import close_old_connections

from modelanvil import stay_awake
from modelanvil.builds.pipeline import run_due
from modelanvil.ops import cleanup


class Command(BaseCommand):
    help = 'Advance model builds: write examples, train, score and deploy without clicks.'

    def add_arguments(self, parser):
        parser.add_argument('--once', action='store_true', help='Advance every active build once, then exit.')
        parser.add_argument('--interval', type=float, default=5.0, help='Seconds to wait when no build has work.')

    def handle(self, *args, once=False, interval=5.0, **options):
        if threading.current_thread() is threading.main_thread():
            # Stop like Ctrl+C does, so the build in hand is released and the next start continues it at once.
            signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
        try:
            self.run(once, interval)
        except KeyboardInterrupt:
            self.stdout.write('Model build runner stopped. Unfinished builds carry on when it starts again.')
        finally:
            stay_awake.builds.release()

    def run(self, once, interval):
        if once:
            self.stdout.write(f'Advanced {run_due()} build(s).')
            return
        cleanup.start_schedule()  # `run_local` has no other process that is always there
        while True:
            try:
                worked = run_due()
            except Exception:  # noqa: BLE001 - one bad pass (a locked database, say) must not end the night
                logging.getLogger(__name__).exception('model build pass failed')
                worked = 0
            finally:
                close_old_connections()
            time.sleep(max(0.5, interval if not worked else 1.0))
