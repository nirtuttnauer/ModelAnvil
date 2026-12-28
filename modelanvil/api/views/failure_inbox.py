"""Failure inbox API: report bad answers, then turn each into a training fix or a regression test."""
from django.core.exceptions import ValidationError as DjangoValidationError
from rest_framework import serializers
from rest_framework.decorators import action
from rest_framework.response import Response

from modelanvil.api.views.model_workspace import MAX_CHAT_EXAMPLES, MAX_TEST_CASES, MAX_TEST_SETS, selected_project
from modelanvil.api.views.registries import TenantScopedViewSet
from modelanvil.builds import corrections, names
from modelanvil.core.models import record_audit
from modelanvil.core.tenancy import get_active_tenant
from modelanvil.identity.models import get_accessible_queryset
from modelanvil.runners import failure_inbox
from modelanvil.runners.inference import validate_messages
from modelanvil.runners.models import ConversationTestSet, FailureReport, ModelDeployment, ModelVersion


class FailureSerializer(serializers.ModelSerializer):
    model_version_id = serializers.UUIDField(source='model_version.model_version_id', read_only=True, allow_null=True)
    completion_id = serializers.SerializerMethodField()
    display_name = serializers.SerializerMethodField(help_text='The model that gave the reply, as people know it: its name and version.')
    built_version = serializers.SerializerMethodField()
    answers = serializers.SerializerMethodField(help_text='For a model that sorts: its labels, and the one it gave (null when the reply is none of them). Null for other models.')

    def get_completion_id(self, row):
        return f'chatcmpl-{row.request_id.hex}' if row.request_id else None

    def get_display_name(self, row) -> str:
        return names.display_name(row.model_version) or row.model_name

    def get_built_version(self, row) -> dict | None:
        return names.built(row.model_version)

    def get_answers(self, row):
        found = self.context['view'].builds_behind
        if row.pk not in found:
            found.update({row.pk: None, **corrections.builds_for([row])})
        return corrections.answers(found[row.pk], row.reply)

    class Meta:
        model = FailureReport
        fields = ['failure_id', 'deployment_name', 'model_version_id', 'model_name', 'display_name', 'built_version', 'completion_id', 'verified', 'source',
                  'reason', 'note', 'messages', 'reply', 'answers', 'status', 'outcome', 'created_at', 'updated_at', 'expires_at']
        read_only_fields = fields


REPORT_FIELDS = {'deployment', 'model', 'completion_id', 'messages', 'reply', 'reason', 'note', 'source'}


class FailureViewSet(TenantScopedViewSet):
    """Bad answers from your models. Apps report them; you fix each one into training data or a test."""
    queryset = FailureReport.objects.select_related('model_version__model', 'deployment')
    serializer_class = FailureSerializer
    lookup_field = 'failure_id'
    http_method_names = ['get', 'post', 'head', 'options']

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.builds_behind = {}  # report pk -> the build that made its model, or None

    def paginate_queryset(self, queryset):
        rows = super().paginate_queryset(queryset)
        if rows:
            names.fill([row.model_version for row in rows])
            self.builds_behind = {**{row.pk: None for row in rows}, **corrections.builds_for(rows)}
        return rows

    def get_queryset(self):
        rows = failure_inbox.current(super().get_queryset().filter(project=selected_project()))
        params = getattr(self.request, 'query_params', {})
        status = params.get('status')
        if status in failure_inbox.STATUSES:
            rows = rows.filter(status=status)
        deployment = params.get('deployment')
        if deployment is not None:
            rows = rows.filter(deployment_name=deployment)
        return rows

    def list(self, request, *args, **kwargs):
        failure_inbox.purge_expired(selected_project())
        return super().list(request, *args, **kwargs)

    def _fail(self, exc):
        raise serializers.ValidationError(str(exc)) from None

    def create(self, request, *args, **kwargs):
        """Report a bad answer. Send ``deployment`` (or ``model``), the ``messages`` it answered and its ``reply``.

        Include the completion's ``id`` as ``completion_id`` and ModelAnvil checks the text against what it served.
        """
        data = request.data if isinstance(request.data, dict) else {}
        unknown = set(data) - REPORT_FIELDS
        if unknown:
            raise serializers.ValidationError('Unsupported failure fields: ' + ', '.join(sorted(unknown)))
        if data.get('source', 'app') not in ('app', 'chat'):
            raise serializers.ValidationError({'source': 'Source is app or chat.'})
        project = selected_project()
        deployment = version = None
        if data.get('deployment'):
            deployment = ModelDeployment.all_objects.select_related('model_version__model').filter(
                tenant_id=get_active_tenant(), project=project, name=str(data['deployment'])[:48]).first()
            if deployment is None:
                raise serializers.ValidationError({'deployment': 'No deployment with this name in the project.'})
        elif data.get('model'):
            try:
                version = get_accessible_queryset(ModelVersion).select_related('model').filter(model_version_id=data['model']).first()
            except (ValueError, DjangoValidationError):
                version = None
            if version is None:
                raise serializers.ValidationError({'model': 'Choose a model in this project.'})
        try:
            messages = validate_messages(data.get('messages'))
            row, created = failure_inbox.report(
                project=project, actor=request.user.pk, source=data.get('source', 'app'), messages=messages,
                reply=data.get('reply'), reason=data.get('reason', 'wrong'), note=data.get('note', ''),
                deployment=deployment, model_version=version, completion_id=data.get('completion_id'))
        except ValueError as exc:
            self._fail(exc)
        if created:
            record_audit('failure.report', 'failure_report', row.failure_id,
                input_snapshot={'source': row.source, 'reason': row.reason, 'deployment': str(row.deployment.deployment_id) if row.deployment else None, 'verified': row.verified})
        return Response(self.get_serializer(row).data, status=201 if created else 200)

    @action(detail=False, methods=['get'])
    def summary(self, request):
        project = selected_project()
        failure_inbox.purge_expired(project)
        return Response(failure_inbox.summary(project))

    @action(detail=True, methods=['post'])
    def train(self, request, failure_id=None):
        """Save the corrected reply as a training example."""
        data = request.data if isinstance(request.data, dict) else {}
        if set(data) - {'reply'}:
            raise serializers.ValidationError('Send only the corrected reply.')
        try:
            row = failure_inbox.train(self.get_object(), actor=request.user.pk, reply=data.get('reply'), max_examples=MAX_CHAT_EXAMPLES)
        except ValueError as exc:
            self._fail(exc)
        record_audit('failure.train', 'failure_report', row.failure_id, input_snapshot=row.outcome)
        return Response(self.get_serializer(row).data)

    @action(detail=True, methods=['post'])
    def test(self, request, failure_id=None):
        """Add the question to a regression test set (``test_set_id``), or a new one (``new_set_name``)."""
        data = request.data if isinstance(request.data, dict) else {}
        if set(data) - {'test_set_id', 'new_set_name', 'kind'}:
            raise serializers.ValidationError('Send test_set_id or new_set_name, and kind.')
        test_set = None
        if data.get('test_set_id'):
            try:
                test_set = ConversationTestSet.all_objects.filter(tenant_id=get_active_tenant(), project=selected_project(),
                                                                  set_id=data['test_set_id']).first()
            except (ValueError, DjangoValidationError):
                test_set = None
            if test_set is None:
                raise serializers.ValidationError({'test_set_id': 'Pick a test set in this project.'})
        try:
            row = failure_inbox.test(self.get_object(), actor=request.user.pk, kind=data.get('kind', 'help'), test_set=test_set,
                                     new_set_name=data.get('new_set_name', ''), max_cases=MAX_TEST_CASES, max_sets=MAX_TEST_SETS)
        except ValueError as exc:
            self._fail(exc)
        record_audit('failure.test', 'failure_report', row.failure_id,
                     input_snapshot={key: value for key, value in row.outcome.items() if key != 'test_set_name'})
        return Response(self.get_serializer(row).data)

    @action(detail=True, methods=['post'])
    def dismiss(self, request, failure_id=None):
        try:
            row = failure_inbox.dismiss(self.get_object(), actor=request.user.pk)
        except ValueError as exc:
            self._fail(exc)
        return Response(self.get_serializer(row).data)
