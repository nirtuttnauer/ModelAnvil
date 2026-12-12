"""Health / readiness views for the API."""

from __future__ import annotations

from django.http import JsonResponse


def health(_request) -> JsonResponse:
    return JsonResponse({"status": "ok"}, status=200)


from rest_framework.decorators import api_view, permission_classes
from rest_framework.permissions import IsAuthenticated
from rest_framework.response import Response


@api_view(['GET'])
@permission_classes([IsAuthenticated])
def build(_request):
    from modelanvil.build_info import build_info
    return Response(build_info())


@api_view(['GET'])
@permission_classes([IsAuthenticated])
def updates(request):
    """The running version and whether a newer ModelAnvil release is published."""
    from django.conf import settings

    from modelanvil.version import update_status
    force = request.query_params.get('refresh') in ('1', 'true')
    # ?cached=1 (the workspace banner) never contacts the release feed itself.
    cached_only = not force and request.query_params.get('cached') in ('1', 'true')
    result = update_status(force=force, cached_only=cached_only)
    if getattr(settings, 'MODELANVIL_DESKTOP', False):
        from modelanvil import desktop_updates
        desktop = desktop_updates.status(settings.MODELANVIL_HOME)
        if desktop['state'] == 'ready':
            desktop['running_jobs'] = desktop_updates.running_jobs()
        result['desktop'] = desktop
    return Response(result)


@api_view(['POST'])
@permission_classes([IsAuthenticated])
def desktop_update(request):
    """Ask the desktop app to install its downloaded update, check now, or clear its notice.

    Only the desktop app serves this: a server install updates through its operator.
    """
    from django.conf import settings

    from modelanvil import desktop_updates
    if not getattr(settings, 'MODELANVIL_DESKTOP', False):
        return Response({'detail': 'Only the desktop app installs updates itself.'}, status=404)
    action = str((request.data or {}).get('action') or '')
    if action == 'dismiss':
        desktop_updates.dismiss_outcome(settings.MODELANVIL_HOME)
    elif action in desktop_updates.ACTIONS:
        state = desktop_updates.status(settings.MODELANVIL_HOME)
        if action == 'install' and state['state'] != 'ready':
            return Response({'detail': 'No update is downloaded yet.'}, status=409)
        desktop_updates.request(settings.MODELANVIL_HOME, action)
    else:
        return Response({'detail': 'Use install, check or dismiss.'}, status=400)
    return Response(desktop_updates.status(settings.MODELANVIL_HOME), status=202)
