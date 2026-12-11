"""Serve the live channel (teammates' presence, cursors and change events).

    python manage.py live_server --host 127.0.0.1 --port 8001

Route ``/api/v1/live/socket/`` to it (WebSocket) next to the normal API. One
process holds every room, so run exactly one.
"""

from django.core.management.base import BaseCommand, CommandError


class Command(BaseCommand):
    help = "Serve the live teamwork channel over WebSocket."

    def add_arguments(self, parser):
        parser.add_argument("--host", default="127.0.0.1")
        parser.add_argument("--port", type=int, default=8001)

    def handle(self, *args, **options):
        try:
            import uvicorn
        except ImportError as exc:  # pragma: no cover - uvicorn is in requirements.txt
            raise CommandError("uvicorn is not installed: pip install -r requirements.txt") from exc
        self.stdout.write(f"Live channel on ws://{options['host']}:{options['port']}/api/v1/live/socket/")
        uvicorn.run("modelanvil.asgi:application", host=options["host"], port=options["port"],
                    ws="websockets-sansio", ws_max_size=4096, ws_ping_interval=20, ws_ping_timeout=20,
                    lifespan="off", log_level="warning", proxy_headers=True, forwarded_allow_ips="*")
