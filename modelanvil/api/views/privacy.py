"""Review destinations before changing project restrictions; export safe diagnostics only."""
from datetime import timedelta

from django.db import transaction
from django.db.models import Count
from django.utils import timezone
from rest_framework import serializers
from rest_framework.permissions import IsAuthenticated
from rest_framework.response import Response
from rest_framework.views import APIView

from modelanvil.api.views.activation import selected_project
from modelanvil.core.models import ActivationEvent, ProjectPrivacyPolicy, record_audit
from modelanvil.core.privacy import origin, project_policy
from modelanvil.builds import unused
from modelanvil.identity.auth import TenantRBAC
from modelanvil.identity.models import Role, role_at_least
from modelanvil.ops import stored_text

PERIOD_RANGE = (1, 365)


class PolicyInput(serializers.Serializer):
    offline = serializers.BooleanField()
    acquisition_origins = serializers.ListField(child=serializers.CharField(max_length=255), max_length=30)
    measurement_retention_days = serializers.IntegerField(min_value=1, max_value=365, required=False)
    external_generation_targets = serializers.ListField(child=serializers.UUIDField(), max_length=200, required=False)
    mcp_targets = serializers.ListField(child=serializers.UUIDField(), max_length=25, required=False)
    code_execution = serializers.BooleanField(required=False)

    def validate_mcp_targets(self, values):
        from modelanvil.runners.mcp_connections import installed_targets
        from modelanvil.core.tenancy import get_active_tenant, get_active_project
        available = {v['id'] for v in installed_targets(get_active_tenant(),get_active_project()) if v['available']}
        if any(str(v) not in available for v in values):
            raise serializers.ValidationError('Select only available installed read-only MCP targets for this project.')
        return sorted({str(v) for v in values})

    def validate_external_generation_targets(self, values):
        from modelanvil.runners.external_inference import installed_targets
        from modelanvil.core.tenancy import get_active_tenant, get_active_project
        available = {value['id'] for value in installed_targets(get_active_tenant(), get_active_project())}
        if any(str(value) not in available for value in values):
            raise serializers.ValidationError('Select only installed provider targets for this project.')
        return sorted({str(value) for value in values})

    def validate_acquisition_origins(self, values):
        from django.conf import settings
        if any(origin(value) != value or value not in settings.MODELANVIL_ACQUISITION_ORIGINS for value in values):
            raise serializers.ValidationError('Select exact origins approved by the installation owner. Paths, credentials and additional hosts cannot be granted here.')
        return sorted(set(values))

    def validate(self, attrs):
        if set(self.initial_data) - set(self.fields) or set(self.fields) - {'external_generation_targets','mcp_targets','code_execution','measurement_retention_days'} - set(self.initial_data):
            raise serializers.ValidationError('Submit offline and acquisition_origins, and optionally external_generation_targets, mcp_targets, code_execution and measurement_retention_days.')
        return attrs


def apply_period(project, days):
    """A shorter period also counts for what is stored already; a longer one never brings time back."""
    from modelanvil.annotation import feedback
    from modelanvil.runners import failure_inbox
    feedback.shorten_retention(project, days)
    failure_inbox.shorten_retention(project, days)


class ProjectPrivacy(APIView):
    permission_classes = [IsAuthenticated, TenantRBAC]

    def initial(self, request, *args, **kwargs):
        self.required_role = Role.VIEWER if request.method in ('GET', 'HEAD', 'OPTIONS') else Role.ADMIN
        return super().initial(request, *args, **kwargs)

    def get(self, request):
        project = selected_project()
        return self.response(project)

    def response(self, project):
        response = Response(project_policy(project.tenant_id, project.pk))
        response['Cache-Control'] = 'no-store'
        return response

    @transaction.atomic
    def put(self, request):
        project = selected_project()
        form = PolicyInput(data=request.data); form.is_valid(raise_exception=True)
        policy,_=ProjectPrivacyPolicy.all_objects.update_or_create(tenant_id=project.tenant_id, project=project, defaults=form.validated_data)
        apply_period(project, policy.measurement_retention_days)
        record_audit('update', 'project_privacy', project.pk, input_snapshot={'offline': form.validated_data['offline'],
            'external_target_ids':policy.external_generation_targets,
            'mcp_target_ids':policy.mcp_targets,'code_execution':policy.code_execution,
            'origin_count': len(form.validated_data['acquisition_origins']), 'measurement_retention_days': policy.measurement_retention_days})
        return self.response(project)


class PurgeMeasurements(ProjectPrivacy):
    http_method_names = ['post', 'options']
    @transaction.atomic
    def post(self, request):
        project = selected_project()
        if request.data != {'confirm': 'delete_expired_measurements'}:
            raise serializers.ValidationError('Confirm delete_expired_measurements after reviewing the retention period. Product data and decisions are retained.')
        days = project_policy(project.tenant_id, project.pk)['measurement_retention_days']
        count, _ = ActivationEvent.all_objects.filter(tenant_id=project.tenant_id, project=project,
            created_at__lt=timezone.now()-timedelta(days=days)).delete()
        record_audit('delete', 'expired_measurements', project.pk, input_snapshot={'count': count, 'retention_days': days})
        return Response({'deleted_measurements': count, 'retention_days': days})


class CleanUp(ProjectPrivacy):
    """When expired data was last removed, and whether that worked. Counts and times only."""
    http_method_names = ['get', 'head', 'options']

    def get(self, request):
        from modelanvil.ops.cleanup import status
        response = Response({'kinds': status(selected_project().tenant_id)})
        response['Cache-Control'] = 'no-store'
        return response


class LimitsInput(serializers.Serializer):
    """``agreed`` is the number of items the person was told a shorter period removes. More than that is refused."""
    period_days = serializers.IntegerField(min_value=PERIOD_RANGE[0], max_value=PERIOD_RANGE[1], required=False)
    unused_build_days = serializers.IntegerField(min_value=unused.DAYS[0], max_value=unused.DAYS[1], required=False, allow_null=True)
    agreed = serializers.IntegerField(min_value=0, required=False)

    def validate(self, attrs):
        if set(self.initial_data) - set(self.fields) or not set(attrs) - {'agreed'}:
            raise serializers.ValidationError('Send period_days, unused_build_days or both, and agreed when a shorter period removes something.')
        return attrs


class Kept(ProjectPrivacy):
    """GET lists every kind of data that holds text: where it is, how long it stays, how many there are and the last clean-up.
    With ``period_days`` or ``unused_build_days`` it also says what those limits would remove. PATCH changes them."""
    http_method_names = ['get', 'patch', 'head', 'options']

    def get(self, request):
        project = selected_project()
        asked = None
        if request.query_params:
            form = LimitsInput(data=request.query_params.dict()); form.is_valid(raise_exception=True)
            asked = self.would_remove(project, form.validated_data)
        return self.table(project, asked)

    @staticmethod
    def would_remove(project, asked):
        days, idle = asked.get('period_days'), asked.get('unused_build_days')
        return {**(stored_text.removed_by(project.tenant_id, project.pk, days) if days else {}),
                **({'builds': unused.would_go(project.pk, idle)} if idle else {})}

    def table(self, project, asked=None, status=200):
        from modelanvil.ops import cleanup
        policy = project_policy(project.tenant_id, project.pk)
        role = getattr(self.request, 'modelanvil_role', None)
        may_change, runs = role_at_least(role, Role.ADMIN), {run['kind']: run for run in cleanup.status(project.tenant_id)}
        counted = stored_text.counts(project.tenant_id, project.pk, workspace=may_change)
        limits = {'period_days': policy['measurement_retention_days'], 'period_range': PERIOD_RANGE,
                  'unused_build_days': policy['unused_build_days'], 'unused_range': unused.DAYS}
        response = Response({**limits, 'may_change': may_change, 'would_remove': asked, 'kinds': [
            {'kind': kind.name, 'stays': kind.stays, 'where': kind.where, 'count': counted[kind.name], 'delete': kind.delete,
             'runs': [{key: runs[name][key] for key in ('kind', 'state', 'finished_at', 'succeeded_at')} for name in kind.cleaned]}
            for kind in stored_text.KINDS]}, status=status)
        response['Cache-Control'] = 'no-store'
        return response

    @transaction.atomic
    def patch(self, request):
        project = selected_project()
        form = LimitsInput(data=request.data); form.is_valid(raise_exception=True)
        policy, _ = ProjectPrivacyPolicy.all_objects.select_for_update().get_or_create(
            tenant_id=project.tenant_id, project=project, defaults={'acquisition_origins': project_policy(project.tenant_id, project.pk)['acquisition_origins']})
        days = form.validated_data.get('period_days')
        if days and days < policy.measurement_retention_days:
            goes = self.would_remove(project, {'period_days': days})
            if sum(goes.values()) > form.validated_data.get('agreed', 0):
                return self.table(project, goes, status=409)
        if days and days != policy.measurement_retention_days:
            policy.measurement_retention_days = days
            policy.save(update_fields=['measurement_retention_days', 'updated_at'])
            apply_period(project, days)
        if 'unused_build_days' in form.validated_data and form.validated_data['unused_build_days'] != policy.unused_build_days:
            unused.set_limit(project, form.validated_data['unused_build_days'])
        record_audit('update', 'project_privacy', project.pk, input_snapshot={
            key: value for key, value in form.validated_data.items() if key != 'agreed'})
        return self.table(project)


class ComingRemovals(ProjectPrivacy):
    """The unused builds that go next. POST ``{"shown": [ids]}`` when an administrator has them on screen: the seven days
    start then. POST ``{"keep": id}`` starts a build's time over."""
    http_method_names = ['get', 'post', 'head', 'options']

    def get(self, request):
        return self.listed(selected_project())

    def listed(self, project):
        response = Response({'builds': unused.coming(project.pk),
                             'may_change': role_at_least(getattr(self.request, 'modelanvil_role', None), Role.ADMIN)})
        response['Cache-Control'] = 'no-store'
        return response

    def post(self, request):
        project, data = selected_project(), request.data if isinstance(request.data, dict) else {}
        if set(data) == {'shown'} and isinstance(data['shown'], list) and all(isinstance(item, str) for item in data['shown'][:1000]):
            unused.shown(project.pk, set(data['shown']))
        elif set(data) == {'keep'}:
            if not unused.keep(project.pk, serializers.UUIDField().run_validation(data['keep'])):
                raise serializers.ValidationError('This build is not in this project.')
            record_audit('model_build.keep', 'model_build', data['keep'])
        else:
            raise serializers.ValidationError('Send shown with a list of build ids, or keep with one.')
        return self.listed(project)


class Diagnostics(ProjectPrivacy):
    http_method_names = ['get', 'head', 'options']
    def get(self, request):
        from modelanvil.build_info import build_info
        from modelanvil.jobs.models import Job
        project = selected_project()
        if request.query_params:
            raise serializers.ValidationError('Diagnostic exports never include content. Remove optional parameters.')
        response = Response({'schema_version': 'modelanvil.private-diagnostics.v1', 'build': build_info(),
            'privacy': project_policy(project.tenant_id, project.pk),
            'job_counts': list(Job.all_objects.filter(tenant_id=project.tenant_id, project=project).values('status').annotate(count=Count('pk'))),
            'content_collection': False, 'retention': 'No server-side diagnostic bundle is retained. The downloaded copy is controlled by its owner.'})
        response['Cache-Control'] = 'no-store'
        response['Content-Disposition'] = 'attachment; filename="modelanvil-diagnostics.json"'
        return response

