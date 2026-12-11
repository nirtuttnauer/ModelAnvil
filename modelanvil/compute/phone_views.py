"""API for phones as helpers (experimental).

GET is open to any member. Turning the phone link on, making pairing codes and removing phones
need an organization-scoped administrator. The phone link opens a server on the home network,
so like helper mode it belongs to the desktop app or a single-workspace installation.
"""
from __future__ import annotations

from rest_framework import serializers
from rest_framework.permissions import IsAuthenticated
from rest_framework.response import Response
from rest_framework.views import APIView

from contracts import ErrorCode
from modelanvil.compute import phone_service
from modelanvil.compute.home_views import _can_manage, _error, _helper_allowed
from modelanvil.compute.models import PhoneHelper
from modelanvil.core.models import record_audit
from modelanvil.core.tenancy import get_active_tenant


def _guard(request, *, manage=True, link=False):
    if not phone_service.enabled():
        return _error(ErrorCode.RESOURCE_NOT_FOUND, 'Phone helpers are not turned on for this installation.', 404)
    if get_active_tenant() is None:
        return _error(ErrorCode.FORBIDDEN, 'An active workspace is required.', 403)
    if manage and not _can_manage(request):
        return _error(ErrorCode.FORBIDDEN, 'Only workspace administrators can add phones or change the phone link.', 403)
    if link and not _helper_allowed():
        return _error(ErrorCode.FORBIDDEN, 'The phone link is only available in the desktop app or on a single-workspace installation.', 403)
    return None


def _link(manage):
    if not manage or not _helper_allowed():
        return None
    state = phone_service.link_state()
    if state.get('running'):
        state['urls'] = [f"https://{address}:{state['port']}/" for address in state.get('addresses') or []]
    return state


class LinkRequest(serializers.Serializer):
    enabled = serializers.BooleanField()


class Phones(APIView):
    permission_classes = [IsAuthenticated]

    def get(self, request):
        if not phone_service.enabled():
            return Response({'enabled': False})
        denied = _guard(request, manage=False)
        if denied:
            return denied
        manage = _can_manage(request)
        return Response({'enabled': True, 'can_manage': manage, 'phones': [phone_service.serialize(p) for p in PhoneHelper.objects.all()],
                         'link': _link(manage), 'min_battery_percent': phone_service.MIN_BATTERY_PERCENT})


class PhoneLink(APIView):
    permission_classes = [IsAuthenticated]

    def post(self, request):
        denied = _guard(request, link=True)
        if denied:
            return denied
        data = LinkRequest(data=request.data)
        data.is_valid(raise_exception=True)
        try:
            phone_service.start_link() if data.validated_data['enabled'] else phone_service.stop_link()
        except ValueError as exc:
            return _error(ErrorCode.VALIDATION_FAILED, str(exc), 400)
        record_audit('update', 'phone_link', None, input_snapshot={'enabled': data.validated_data['enabled']})
        return Response(_link(True))


class PhonePairing(APIView):
    permission_classes = [IsAuthenticated]

    def post(self, request):
        """A one-time code for a new phone; turns the phone link on if it is off."""
        denied = _guard(request, link=True)
        if denied:
            return denied
        try:
            if not phone_service.link_state()['running']:
                phone_service.start_link()
            pairing = phone_service.new_pairing(tenant=get_active_tenant())
        except ValueError as exc:
            return _error(ErrorCode.VALIDATION_FAILED, str(exc), 400)
        record_audit('create', 'phone_pairing_code', None, input_snapshot={'expires_at': pairing['expires_at']})
        link = _link(True)
        return Response({**pairing, 'link': link, 'urls': [f"{url}#code={pairing['code']}" for url in link.get('urls', [])]}, status=201)


class PhoneDetail(APIView):
    permission_classes = [IsAuthenticated]

    def delete(self, request, phone_id):
        denied = _guard(request)
        if denied:
            return denied
        phone = PhoneHelper.objects.filter(phone_id=phone_id).first()
        if phone is None:
            return _error(ErrorCode.RESOURCE_NOT_FOUND, 'No such phone.', 404)
        record_audit('delete', 'phone_helper', str(phone.phone_id), input_snapshot={'name': phone.name})
        phone_service.remove(phone)
        return Response(status=204)
