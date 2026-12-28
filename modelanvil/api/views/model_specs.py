"""Describe a model in words and get back an editable spec and build plan. Changes nothing."""
from rest_framework import permissions, serializers
from rest_framework.response import Response
from rest_framework.views import APIView

from modelanvil.builds import examples, fixed_tests, own_data, pipeline, teachers
from modelanvil.core.tenancy import get_active_project, get_active_tenant
from modelanvil.identity.auth import TenantRBAC
from modelanvil.identity.models import Role
from modelanvil.runners import model_spec
from modelanvil.runners.training.managed import host_status


class ModelSpecDraft(APIView):
    """POST ``{"description": "..."}`` to read a paragraph, or ``{"spec": {...}}`` to re-plan an edited spec.

    ``teacher_model``, ``deploy`` and ``test_version`` are optional and mean the same as when a build starts. ``teachers``
    lists who may write the examples and what each one receives; the plan names a teacher only once one is chosen.
    ``dataset_revision`` plans a build from the person's own rows: the job and labels come from their answers, and
    ``examples`` reports on the rows."""
    # Drafting changes nothing, but it is the first step of a build, so it needs
    # the same role as starting one; read-only teammates see builds, not drafts.
    permission_classes = [permissions.IsAuthenticated, TenantRBAC]
    required_role = Role.ENGINEER

    def post(self, request):
        data = request.data if isinstance(request.data, dict) else None
        if data is None or set(data) - {'description', 'spec', 'teacher_model', 'deploy', 'dataset_revision', 'test_version'} or ('description' in data) == ('spec' in data):
            raise serializers.ValidationError('Send either a description or an edited spec.')
        teacher, deploy = data.get('teacher_model') or '', data.get('deploy', 'if_better')
        if not isinstance(teacher, str) or len(teacher) > 128 or deploy not in ('if_better', 'never'):
            raise serializers.ValidationError('teacher_model must be a chat model id; deploy must be if_better or never.')
        revision = examples.find_revision(data['dataset_revision']) if data.get('dataset_revision') else None
        prepared = examples.read(revision) if revision else None
        try:
            if 'description' in data:
                drafted = model_spec.draft(data['description'])
                drafted = own_data.fit_spec(drafted, prepared) if prepared else drafted
            else:
                drafted = {'spec': model_spec.validate(data['spec']), 'assumptions': []}
        except ValueError as exc:
            raise serializers.ValidationError(str(exc)) from None
        version = asked = None
        if data.get('test_version') and drafted['spec']['task']:
            from modelanvil.api.views.model_builds import chosen_test, project_or_400
            chosen = chosen_test(project_or_400(), data['test_version'], drafted['spec'])
            version, asked = fixed_tests.view(chosen), fixed_tests.asked(chosen.project, drafted['spec']['name'], chosen.pk)
        own = examples.describe(revision, prepared, drafted['spec'], asked) if revision else None
        compute = host_status()
        tenant, project = get_active_tenant(), get_active_project()
        try:
            choice = teachers.choose(tenant, project, teacher) if teacher else None
        except ValueError as exc:
            raise serializers.ValidationError({'teacher_model': str(exc)}) from None
        plan = model_spec.plan(drafted['spec'], compute, model_spec.guided_base(), pipeline.writing_pace(project),
                               teachers.in_plan(choice), deploy, own=own, fixed=version)
        return Response({**drafted, 'plan': plan, 'teachers': teachers.options(tenant, project), 'examples': own,
                         'preview_jobs': [task for task in model_spec.TASKS if model_spec.is_preview(task)],
                         'compute': {'available': compute['available'], 'device': compute['device']}})
