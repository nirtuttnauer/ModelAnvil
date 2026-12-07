"""Live host resources (CPU, memory, artifact disk, GPU memory) for the system monitor."""
from django.conf import settings
from rest_framework.exceptions import NotFound
from rest_framework.permissions import IsAuthenticated
from rest_framework.response import Response
from rest_framework.views import APIView

from modelanvil.identity.auth import TenantRBAC
from modelanvil.identity.models import Role
from modelanvil.ops import system_monitor


class SystemResources(APIView):
    """Host metrics are infrastructure data: engineers and above, and only where enabled."""
    permission_classes = [IsAuthenticated, TenantRBAC]
    required_role = Role.ENGINEER

    def get(self, request):
        if not getattr(settings, 'MODELANVIL_SYSTEM_MONITOR', True):
            raise NotFound('The system monitor is turned off for this installation.')
        response = Response(system_monitor.cached_sample(settings.MODELANVIL['artifact_root']))
        response['Cache-Control'] = 'private, no-store'
        return response
