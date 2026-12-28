"""Describe a model in words and get back an editable spec and build plan. Changes nothing."""
from rest_framework import permissions, serializers
from rest_framework.response import Response
from rest_framework.views import APIView

from modelanvil.builds import fixed_tests, pipeline
from modelanvil.core.tenancy import get_active_project, get_active_tenant
from modelanvil.identity.auth import TenantRBAC
from modelanvil.identity.models import Role
from modelanvil.runners import model_spec
from modelanvil.runners.training.managed import host_status


class ModelSpecDraft(APIView):
    """POST ``{"description": "..."}`` to read a paragraph, or ``{"spec": {...}}`` to re-plan an edited spec.

    ``teacher_model``, ``deploy`` and ``test_version`` are optional and mean the same as when a build starts."""
    # Drafting changes nothing, but it is the first step of a build, so it needs
    # the same role as starting one; read-only teammates see builds, not drafts.
    permission_classes = [permissions.IsAuthenticated, TenantRBAC]
    required_role = Role.ENGINEER

    def post(self, request):
        data = request.data if isinstance(request.data, dict) else None
        if data is None or set(data) - {'description', 'spec', 'teacher_model', 'deploy', 'test_version'} or ('description' in data) == ('spec' in data):
            raise serializers.ValidationError('Send either a description or an edited spec.')
        teacher, deploy = data.get('teacher_model') or '', data.get('deploy', 'if_better')
        if not isinstance(teacher, str) or len(teacher) > 128 or deploy not in ('if_better', 'never'):
            raise serializers.ValidationError('teacher_model must be a chat model id; deploy must be if_better or never.')
        try:
            if 'description' in data:
                drafted = model_spec.draft(data['description'])
            else:
                drafted = {'spec': model_spec.validate(data['spec']), 'assumptions': []}
        except ValueError as exc:
            raise serializers.ValidationError(str(exc)) from None
        compute = host_status()
        project = get_active_project()
        version = None
        if data.get('test_version') and drafted['spec']['task']:
            from modelanvil.api.views.model_builds import chosen_test, project_or_400
            version = fixed_tests.view(chosen_test(project_or_400(), data['test_version'], drafted['spec']))
        plan = model_spec.plan(drafted['spec'], compute, model_spec.guided_base(), pipeline.writing_pace(project),
                               pipeline.planned_teacher(get_active_tenant(), project, teacher), deploy, version)
        return Response({**drafted, 'plan': plan,
                         'compute': {'available': compute['available'], 'device': compute['device']}})
