"""Describe a model in words and get back an editable spec and build plan. Changes nothing."""
from rest_framework import permissions, serializers
from rest_framework.response import Response
from rest_framework.views import APIView

from modelanvil.builds import pipeline
from modelanvil.core.tenancy import get_active_project
from modelanvil.identity.auth import TenantRBAC
from modelanvil.identity.models import Role
from modelanvil.runners import model_spec
from modelanvil.runners.training.managed import host_status


class ModelSpecDraft(APIView):
    """POST ``{"description": "..."}`` to read a paragraph, or ``{"spec": {...}}`` to re-plan an edited spec."""
    # Drafting changes nothing, but it is the first step of a build, so it needs
    # the same role as starting one; read-only teammates see builds, not drafts.
    permission_classes = [permissions.IsAuthenticated, TenantRBAC]
    required_role = Role.ENGINEER

    def post(self, request):
        data = request.data if isinstance(request.data, dict) else None
        if data is None or set(data) - {'description', 'spec'} or ('description' in data) == ('spec' in data):
            raise serializers.ValidationError('Send either a description or an edited spec.')
        try:
            if 'description' in data:
                drafted = model_spec.draft(data['description'])
            else:
                drafted = {'spec': model_spec.validate(data['spec']), 'assumptions': []}
        except ValueError as exc:
            raise serializers.ValidationError(str(exc)) from None
        compute = host_status()
        return Response({**drafted, 'plan': model_spec.plan(drafted['spec'], compute, model_spec.guided_base(), pipeline.writing_pace(get_active_project())),
                         'compute': {'available': compute['available'], 'device': compute['device']}})
