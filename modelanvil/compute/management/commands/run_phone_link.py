"""The phone link: let paired phones on this network run evaluation cases while they charge (experimental)."""
from __future__ import annotations

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError

from modelanvil.compute import phone_link, phone_service


class Command(BaseCommand):
    help = "Serve the phone page on this network and run evaluation cases on paired phones (experimental)."

    def add_arguments(self, parser):
        parser.add_argument("--port", type=int, default=phone_service.DEFAULT_PORT)
        parser.add_argument("--host", default="0.0.0.0", help="Address to listen on. Only local-network devices are answered.")

    def handle(self, *args, **options):
        if not phone_service.enabled():
            raise CommandError("Phone helpers are experimental. Set MODELANVIL_EXPERIMENTAL_PHONE_HELPER=1 first.")
        try:
            phone_link.serve(settings.MODELANVIL_HOME, port=options["port"], host=options["host"])
        except KeyboardInterrupt:
            self.stdout.write("phone link stopped")
