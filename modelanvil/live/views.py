"""Ticket endpoint the web app calls before it opens the live channel."""

from django.conf import settings
from rest_framework import permissions
from rest_framework.response import Response
from rest_framework.views import APIView

from modelanvil.core.tenancy import get_active_project
from modelanvil.identity.models import ApiKey
from modelanvil.live.hub import SOCKET_PATH
from modelanvil.live.identity import TICKET_MAX_AGE, issue_ticket, person_for


class LiveTicket(APIView):
    """Any teammate, viewers included, may watch and be seen; changing data still needs the API's roles."""

    permission_classes = [permissions.IsAuthenticated]

    def post(self, request):
        if not getattr(settings, "MODELANVIL_LIVE_ENABLED", True) or not isinstance(request.user, ApiKey):
            response = Response({"enabled": False})
        else:
            person = person_for(request.user, request.modelanvil_role, get_active_project())
            response = Response({"enabled": True, "ticket": issue_ticket(person), "path": SOCKET_PATH,
                                 "expires_in": TICKET_MAX_AGE, "you": person.public()})
        response["Cache-Control"] = "no-store"
        return response
