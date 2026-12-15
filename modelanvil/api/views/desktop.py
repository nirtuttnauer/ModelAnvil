"""Desktop-app-only endpoints. They answer 404 on server installs."""
from django.conf import settings
from django.http import Http404
from rest_framework import permissions, serializers
from rest_framework.response import Response
from rest_framework.views import APIView

from modelanvil.identity.auth import TenantRBAC
from modelanvil.identity.models import Role


class DesktopWorkers(APIView):
    """Health of the recipe and specialist workers managed by the desktop shell."""

    permission_classes = [permissions.IsAuthenticated, TenantRBAC]
    required_role = Role.VIEWER

    def initial(self, request, *args, **kwargs):
        if not settings.MODELANVIL_DESKTOP:
            raise Http404()
        super().initial(request, *args, **kwargs)

    def get(self, request):
        from modelanvil.desktop import desktop_worker_status
        return Response({'workers': desktop_worker_status()})


class DesktopTrainingRuntime(APIView):
    """Status of the optional training runtime, and a request to install it."""

    permission_classes = [permissions.IsAuthenticated, TenantRBAC]
    required_role = Role.VIEWER

    def initial(self, request, *args, **kwargs):
        if not settings.MODELANVIL_DESKTOP:
            raise Http404()
        if request.method == 'POST':
            # Installing software on the computer is the owner's decision.
            self.required_role = Role.OWNER
        super().initial(request, *args, **kwargs)

    def get(self, request):
        from modelanvil import desktop_runtime
        return Response(desktop_runtime.status())

    def post(self, request):
        from modelanvil import desktop_runtime
        try:
            return Response(desktop_runtime.start_install(), status=202)
        except ValueError as error:
            raise serializers.ValidationError(str(error)) from None
