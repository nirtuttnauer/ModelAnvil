"""ASGI entry point.

HTTP goes to Django. WebSocket connections go to the live channel
(``modelanvil.live.hub``), which ``manage.py live_server`` serves.
"""

import os

from django.core.asgi import get_asgi_application

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "modelanvil.settings")

django_application = get_asgi_application()

from modelanvil.live.hub import live_app  # noqa: E402 - needs Django set up first


async def application(scope, receive, send):
    if scope["type"] == "websocket":
        return await live_app(scope, receive, send)
    return await django_application(scope, receive, send)
