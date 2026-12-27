"""Carry model builds through their steps until they finish. Run it next to the training service."""
import logging
import time

from django.core.management.base import BaseCommand
from django.db import close_old_connections

from modelanvil.builds.pipeline import run_due


class Command(BaseCommand):
    help = 'Advance model builds: write examples, train, score and deploy without clicks.'

    def add_arguments(self, parser):
        parser.add_argument('--once', action='store_true', help='Advance every active build once, then exit.')
        parser.add_argument('--interval', type=float, default=5.0, help='Seconds to wait when no build has work.')

    def handle(self, *args, once=False, interval=5.0, **options):
        if once:
            self.stdout.write(f'Advanced {run_due()} build(s).')
            return
        while True:
            try:
                worked = run_due()
            except Exception:  # noqa: BLE001 - one bad pass (a locked database, say) must not end the night
                logging.getLogger(__name__).exception('model build pass failed')
                worked = 0
            finally:
                close_old_connections()
            time.sleep(max(0.5, interval if not worked else 1.0))
