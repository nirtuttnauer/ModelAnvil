"""Describe a model in words and get back an editable spec and build plan. Changes nothing."""
from rest_framework import permissions, serializers
from rest_framework.response import Response
from rest_framework.views import APIView

from modelanvil.runners import model_spec
from modelanvil.runners.training.managed import host_status


class ModelSpecDraft(APIView):
    """POST ``{"description": "..."}`` to read a paragraph, or ``{"spec": {...}}`` to re-plan an edited spec."""
    permission_classes = [permissions.IsAuthenticated]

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
        return Response({**drafted, 'plan': model_spec.plan(drafted['spec'], compute, model_spec.guided_base()),
                         'compute': {'available': compute['available'], 'device': compute['device']}})
