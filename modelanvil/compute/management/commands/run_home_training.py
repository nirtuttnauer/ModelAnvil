"""Send queued training to paired computers at home (experimental)."""
from __future__ import annotations

from django.core.management.base import BaseCommand, CommandError

from modelanvil.compute import home_service


class Command(BaseCommand):
    help = "Keep paired home computers' status fresh and run their queued training jobs (experimental)."

    def add_arguments(self, parser):
        parser.add_argument("--interval", type=float, default=5.0)

    def handle(self, *args, **options):
        if not home_service.enabled():
            raise CommandError("Training on another computer is experimental. Set MODELANVIL_EXPERIMENTAL_HOME_TRAINING=1 first.")
        try:
            home_service.serve(interval=options["interval"])
        except KeyboardInterrupt:
            self.stdout.write("stopped")
