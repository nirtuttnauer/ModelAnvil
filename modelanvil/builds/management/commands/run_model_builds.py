"""Carry model builds through their steps until they finish. Run it next to the training service."""
import time

from django.core.management.base import BaseCommand

from modelanvil.builds.pipeline import run_due


class Command(BaseCommand):
    help = 'Advance model builds: write examples, train, score and deploy without clicks.'

    def add_arguments(self, parser):
        parser.add_argument('--once', action='store_true', help='Advance every active build once, then exit.')
        parser.add_argument('--interval', type=float, default=5.0, help='Seconds to wait when no build has work.')

    def handle(self, *args, once=False, interval=5.0, **options):
        while True:
            worked = run_due()
            if once:
                self.stdout.write(f'Advanced {worked} build(s).')
                return
            time.sleep(max(0.5, interval if not worked else 1.0))
