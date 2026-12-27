"""Helper mode: let paired computers at home train on this one (experimental)."""
from __future__ import annotations

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError

from modelanvil import experiments
from modelanvil.compute import home_helper, home_protocol


class Command(BaseCommand):
    help = "Run helper mode so other ModelAnvil computers on this network can send training here (experimental)."

    def add_arguments(self, parser):
        parser.add_argument("--port", type=int, default=home_protocol.DEFAULT_PORT)
        parser.add_argument("--name", help="Name other computers see. Defaults to this computer's name.")
        parser.add_argument("--host", default="0.0.0.0", help="Address to listen on. Only local-network peers are answered.")
        parser.add_argument("--no-discovery", action="store_true", help="Do not answer discovery broadcasts.")

    def handle(self, *args, **options):
        if not experiments.enabled('HOME_TRAINING'):
            raise CommandError("Training on another computer is experimental. Set MODELANVIL_EXPERIMENTAL_HOME_TRAINING=1 first.")
        try:
            home_helper.serve(settings.MODELANVIL_HOME, name=options["name"], port=options["port"], host=options["host"],
                              discovery_port=None if options["no_discovery"] else home_protocol.DISCOVERY_PORT)
        except KeyboardInterrupt:
            self.stdout.write("helper mode stopped")
