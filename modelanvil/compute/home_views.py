"""API for training on another computer at home (experimental).

GET is open to any member (so the training page can show which computers exist); pairing,
removing and helper mode need an organization-scoped administrator, because a paired
computer receives the workspace's training data.
"""
from __future__ import annotations

from rest_framework import serializers
from rest_framework.permissions import IsAuthenticated
from rest_framework.response import Response
from rest_framework.views import APIView

from contracts import ApiError, ErrorCode
from modelanvil.compute import home_client, home_protocol, home_service
from modelanvil.compute.models import HomeComputer
from modelanvil.core.models import record_audit
from modelanvil.core.tenancy import get_active_tenant
from modelanvil.identity.models import Role, key_project_restriction, role_at_least


def _error(code, message, status):
    error = ApiError(code, message, status)
    error.request_id = None
    return Response(error.to_dict(), status=status)


def _can_manage(request):
    return (getattr(request, 'modelanvil_actor_kind', None) != 'worker_credential'
            and role_at_least(getattr(request, 'modelanvil_role', None), Role.ADMIN)
            and key_project_restriction(request) is None)


def _helper_allowed():
    """Helper mode lends this machine's hardware out, so it belongs to the person who owns the machine: the desktop app
    or an installation with a single workspace, never one workspace's admin on a shared server."""
    from django.conf import settings

    from modelanvil.identity.models import Tenant
    return bool(getattr(settings, 'MODELANVIL_DESKTOP', False)) or Tenant.objects.count() <= 1


def _guard(request, *, manage=True):
    if not home_service.enabled():
        return _error(ErrorCode.RESOURCE_NOT_FOUND, 'Training on another computer is not turned on for this installation.', 404)
    if get_active_tenant() is None:
        return _error(ErrorCode.FORBIDDEN, 'An active workspace is required.', 403)
    if manage and not _can_manage(request):
        return _error(ErrorCode.FORBIDDEN, 'Only workspace administrators can pair computers or change helper mode.', 403)
    return None


class PairRequest(serializers.Serializer):
    address = serializers.CharField(max_length=255)
    port = serializers.IntegerField(min_value=1, max_value=65535, default=home_protocol.DEFAULT_PORT)
    code = serializers.CharField(max_length=40)


class HelperRequest(serializers.Serializer):
    enabled = serializers.BooleanField(required=False)
    new_code = serializers.BooleanField(required=False, default=False)


class HomeComputers(APIView):
    permission_classes = [IsAuthenticated]

    def get(self, request):
        if not home_service.enabled():
            return Response({'enabled': False})
        denied = _guard(request, manage=False)
        if denied:
            return denied
        rows = [home_service.serialize(c) for c in HomeComputer.objects.all()]
        manage = _can_manage(request)
        return Response({'enabled': True, 'can_manage': manage, 'computers': rows,
                         'helper': home_service.helper_state() if manage and _helper_allowed() else None})


class HomeComputerDiscover(APIView):
    permission_classes = [IsAuthenticated]

    def post(self, request):
        denied = _guard(request)
        if denied:
            return denied
        paired = set(HomeComputer.objects.values_list('helper_id', flat=True))
        found = [{**row, 'paired': row['helper_id'] in paired} for row in home_client.discover()]
        own = home_service.read_own_helper_id()
        return Response({'found': [row for row in found if row['helper_id'] != own]})


class HomeComputerPair(APIView):
    permission_classes = [IsAuthenticated]

    def post(self, request):
        denied = _guard(request)
        if denied:
            return denied
        data = PairRequest(data=request.data)
        data.is_valid(raise_exception=True)
        try:
            computer = home_service.pair(tenant=get_active_tenant(), **data.validated_data)
        except (ValueError, home_client.HelperError) as exc:
            return _error(ErrorCode.VALIDATION_FAILED, str(exc), 400)
        record_audit('create', 'home_computer', str(computer.computer_id),
                     input_snapshot={'name': computer.name, 'address': computer.address, 'fingerprint': computer.fingerprint[:16]})
        return Response(home_service.serialize(computer), status=201)


class HomeComputerDetail(APIView):
    permission_classes = [IsAuthenticated]

    def _computer(self, computer_id):
        return HomeComputer.objects.filter(computer_id=computer_id).first()

    def post(self, request, computer_id):
        """Check on it now (contacts the helper and updates its row, so viewers cannot)."""
        denied = _guard(request, manage=False)
        if denied:
            return denied
        if not role_at_least(getattr(request, 'modelanvil_role', None), Role.ENGINEER):
            return _error(ErrorCode.FORBIDDEN, 'Viewers can see home computers but not contact them.', 403)
        computer = self._computer(computer_id)
        if computer is None:
            return _error(ErrorCode.RESOURCE_NOT_FOUND, 'No such computer.', 404)
        return Response(home_service.serialize(home_service.refresh(computer)))

    def delete(self, request, computer_id):
        denied = _guard(request)
        if denied:
            return denied
        computer = self._computer(computer_id)
        if computer is None:
            return _error(ErrorCode.RESOURCE_NOT_FOUND, 'No such computer.', 404)
        record_audit('delete', 'home_computer', str(computer.computer_id), input_snapshot={'name': computer.name})
        home_service.remove(computer)
        return Response(status=204)


class HomeHelperMode(APIView):
    permission_classes = [IsAuthenticated]

    def _denied(self, request):
        denied = _guard(request)
        if denied is None and not _helper_allowed():
            denied = _error(ErrorCode.FORBIDDEN, 'Helper mode is only available in the desktop app or on a single-workspace installation.', 403)
        return denied

    def get(self, request):
        denied = self._denied(request)
        if denied:
            return denied
        return Response(home_service.helper_state())

    def post(self, request):
        denied = self._denied(request)
        if denied:
            return denied
        data = HelperRequest(data=request.data)
        data.is_valid(raise_exception=True)
        try:
            if data.validated_data.get('enabled') is True:
                state = home_service.start_helper()
                record_audit('update', 'home_helper_mode', 'local', input_snapshot={'enabled': True})
            elif data.validated_data.get('enabled') is False:
                state = home_service.stop_helper()
                record_audit('update', 'home_helper_mode', 'local', input_snapshot={'enabled': False})
            else:
                state = home_service.helper_state()
            if data.validated_data.get('new_code') and state.get('running'):
                state = home_service.new_code()
        except ValueError as exc:
            return _error(ErrorCode.VALIDATION_FAILED, str(exc), 400)
        return Response(state)
