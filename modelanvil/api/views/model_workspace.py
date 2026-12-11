"""Model discovery, immutable acquisition and local chat completion APIs."""
from contextlib import ExitStack
from contextvars import copy_context
import json
import math
import time
import uuid
from pathlib import Path

from django.db import IntegrityError
from django.http import StreamingHttpResponse
from django.core.exceptions import ValidationError as DjangoValidationError
from rest_framework import serializers
from rest_framework.decorators import action
from rest_framework.response import Response
from rest_framework.renderers import JSONRenderer

from modelanvil.api.views.registries import TenantScopedViewSet
from modelanvil.core.models import record_audit
from modelanvil.core.tenancy import get_active_project, get_active_tenant
from modelanvil.identity.models import Project
from modelanvil.jobs.models import WorkerPool
from modelanvil.runners import model_catalog
from modelanvil.runners.inference import generate, local_session, validate_messages
from modelanvil.runners.models import CapturedExchange, ChatComparison, ChatConversation, ChatExample, ChatPreset, ConversationTestSet, InferenceRequest, ModelDeployment, ModelImport, ModelVersion, TrafficCapture
from modelanvil.runners import traffic_capture
from modelanvil.identity.models import get_accessible_queryset


def _external_inference():
    """Load the opt-in provider client only when a view calls it.

    Importing the API must not load this module. Operators enable providers
    with MODELANVIL_EXTERNAL_PROVIDERS, which defaults to empty.
    """
    from modelanvil.runners import external_inference
    return external_inference


def selected_project():
    project = Project.all_objects.filter(pk=get_active_project(), tenant_id=get_active_tenant()).first()
    if project is None:
        raise serializers.ValidationError({'project': 'Select a project before acquiring or serving models.'})
    return project


class ImportInput(serializers.Serializer):
    name = serializers.CharField(max_length=180)
    repo_id = serializers.CharField(max_length=200, required=False)
    revision = serializers.RegexField(r'^[a-f0-9]{40}$', required=False)
    format = serializers.ChoiceField(choices=['safetensors', 'gguf', 'mlx'], required=False)
    filename = serializers.CharField(max_length=180, required=False)
    pool = serializers.IntegerField(min_value=1, required=False)
    accepted_license = serializers.CharField(max_length=200)
    idempotency_key = serializers.CharField(max_length=128)
    files = serializers.JSONField(required=False)


class ImportSerializer(serializers.ModelSerializer):
    job_id = serializers.UUIDField(source='job.job_id', read_only=True, allow_null=True)
    job_status = serializers.CharField(source='job.status', read_only=True, allow_null=True)
    candidate_id = serializers.UUIDField(source='candidate.model_version_id', read_only=True, allow_null=True)

    class Meta:
        model = ModelImport
        fields = ['import_id', 'name', 'repo_id', 'revision', 'format', 'license_expression',
                  'files', 'acquired_files', 'progress', 'job_id', 'job_status', 'candidate_id', 'status', 'created_at']
        read_only_fields = fields


class ModelImportViewSet(TenantScopedViewSet):
    queryset = ModelImport.objects.select_related('job', 'candidate')
    serializer_class = ImportSerializer
    lookup_field = 'import_id'
    http_method_names = ['get', 'post', 'head', 'options']

    def _change(self, request, action_name):
        from modelanvil.runners.import_recovery import change_import
        from modelanvil.core.models import record_audit
        try:
            item = change_import(self.get_object(), action_name)
        except ValueError as exc:
            raise serializers.ValidationError(str(exc)) from exc
        record_audit(f'model_import.{action_name}', 'model_import', item.import_id,
            actor_id=request.modelanvil_actor_id, actor_kind=request.modelanvil_actor_kind,
            input_snapshot={'job_id': str(item.job.job_id), 'job_status': item.job.status, 'verified_files': len(item.acquired_files)})
        return Response(ImportSerializer(item).data)

    @action(detail=True, methods=['post'])
    def cancel(self, request, import_id=None):
        return self._change(request, 'cancel')

    @action(detail=True, methods=['post'])
    def resume(self, request, import_id=None):
        return self._change(request, 'resume')

    @action(detail=False, methods=['get'])
    def storage(self, request):
        project = selected_project()
        return Response(model_catalog.storage_status(get_active_tenant(), project.pk))

    @action(detail=False, methods=['post'], url_path='clear-partials')
    def clear_partials(self, request):
        from modelanvil.core.models import record_audit
        project = selected_project()
        result = model_catalog.clear_partial_downloads(get_active_tenant(), project.pk)
        record_audit('model_import.clear_partials', 'project', project.pk, actor_id=request.modelanvil_actor_id,
            actor_kind=request.modelanvil_actor_kind, input_snapshot=result)
        return Response(result)

    @action(detail=False, methods=['get'])
    def search(self, request):
        project = selected_project()
        try:
            filters = {key: request.query_params.get(key) for key in ('task', 'license', 'format', 'size', 'sort')}
            return Response({'results': model_catalog.search_models(request.query_params.get('q'), get_active_tenant(), project.pk, filters)})
        except ValueError as exc:
            raise serializers.ValidationError(str(exc)) from exc

    @action(detail=False, methods=['get'])
    def card(self, request):
        project = selected_project()
        try:
            return Response(model_catalog.model_card(request.query_params.get('repo_id'), get_active_tenant(), project.pk))
        except ValueError as exc:
            raise serializers.ValidationError(str(exc)) from exc

    @action(detail=False, methods=['get'], url_path='staff-picks')
    def staff_picks(self, request):
        selected_project()
        return Response(model_catalog.staff_picks())

    @action(detail=False, methods=['post'])
    def inspect(self, request):
        project = selected_project()
        try:
            plan = model_catalog.inspect_model(request.data.get('repo_id'), request.data.get('revision'),
                get_active_tenant(), project.pk, format=request.data.get('format', 'safetensors'), filename=request.data.get('filename'))
            return Response(plan)
        except ValueError as exc:
            raise serializers.ValidationError(str(exc)) from exc

    @action(detail=False, methods=['post'], url_path='upload-file')
    def upload_file(self, request):
        project = selected_project()
        file = request.data.get('file')
        if file is None or not hasattr(file, 'read') or not model_catalog.filename_allowed(file.name):
            raise serializers.ValidationError('Upload a supported model or tokenizer filename.')
        if not 0 < file.size <= model_catalog.MAX_BYTES:
            raise serializers.ValidationError('Model files must contain 1 byte–8 GiB.')
        try:
            ref = model_catalog._store(file, tenant=get_active_tenant(), project=project.pk, name=file.name, size=file.size)
            return Response({'filename': file.name, **ref}, status=201)
        except (ValueError, OSError) as exc:
            raise serializers.ValidationError(str(exc)) from exc

    def create(self, request):
        project = selected_project()
        form = ImportInput(data=request.data); form.is_valid(raise_exception=True)
        data = form.validated_data
        try:
            if 'files' in data:
                item = model_catalog.import_local(data['files'], tenant=get_active_tenant(), project=project,
                    name=data['name'], license_expression=data['accepted_license'], idempotency_key=data['idempotency_key'], format=data.get('format'))
            else:
                pool = WorkerPool.all_objects.filter(pk=data.get('pool'), tenant_id=get_active_tenant()).first()
                if pool is None:
                    raise ValueError('Select a model-import worker pool.')
                # Reinspect immutable upstream metadata; clients cannot edit the download plan.
                plan = model_catalog.inspect_model(data.get('repo_id'), data.get('revision'), get_active_tenant(), project.pk,
                    format=data.get('format', 'safetensors'), filename=data.get('filename'))
                item = model_catalog.launch_import(plan, tenant=get_active_tenant(), project=project, pool=pool,
                    name=data['name'], idempotency_key=data['idempotency_key'], accepted_license=data['accepted_license'])
            return Response(ImportSerializer(item).data, status=201)
        except (ValueError, OSError) as exc:
            raise serializers.ValidationError(str(exc)) from exc
        except IntegrityError:
            raise serializers.ValidationError('A model with this name or import key already exists.') from None


class CompletionInput(serializers.Serializer):
    model = serializers.UUIDField()
    image_artifact = serializers.UUIDField(required=False)
    messages = serializers.JSONField()
    max_tokens = serializers.IntegerField(min_value=1, max_value=256, default=128)
    temperature = serializers.FloatField(min_value=0, max_value=2, default=0)
    seed = serializers.IntegerField(min_value=0, max_value=2147483647, default=42)
    device = serializers.CharField(max_length=40, default='cpu')
    stream = serializers.BooleanField(default=False)
    prompt_format = serializers.ChoiceField(choices=['model', 'plain', 'chatml'], default='model')
    stream_options = serializers.JSONField(required=False)

    def validate_messages(self, value):
        try:
            return validate_messages(value)
        except ValueError as exc:
            raise serializers.ValidationError(str(exc)) from exc

    def validate(self, attrs):
        if not math.isfinite(attrs['temperature']):
            raise serializers.ValidationError('Temperature must be finite.')
        if attrs.get('image_artifact') is not None and (len(attrs['messages']) != 1 or attrs['messages'][0]['role'] != 'user'
                or len(attrs['messages'][0]['content']) > 512 or attrs['temperature'] != 0
                or attrs['max_tokens'] > 16 or attrs['prompt_format'] != 'model'):
            raise serializers.ValidationError('Vision chat requires one question up to 512 characters, native formatting, greedy decoding and 1–16 tokens.')
        unknown = set(self.initial_data) - set(self.fields)
        if unknown:
            raise serializers.ValidationError('Unsupported completion options: ' + ', '.join(sorted(unknown)))
        options = attrs.get('stream_options', {})
        if not isinstance(options, dict) or set(options) - {'include_usage'} or ('include_usage' in options and type(options['include_usage']) is not bool):
            raise serializers.ValidationError('stream_options supports only include_usage: true/false.')
        return attrs


class ConversationSerializer(serializers.ModelSerializer):
    class Meta:
        model = ChatConversation
        fields = ['conversation_id', 'title', 'messages', 'configuration', 'revision_no', 'created_at', 'updated_at']
        read_only_fields = ['conversation_id', 'created_at', 'updated_at']

    def validate_messages(self, value):
        try:
            if not isinstance(value, list):
                raise ValueError('Conversation messages must be a list.')
            return validate_messages(value) if value else []
        except ValueError as exc:
            raise serializers.ValidationError(str(exc)) from exc

    def validate_configuration(self, value):
        if not isinstance(value, dict):
            raise serializers.ValidationError('Conversation configuration must be an object.')
        data = {**value, 'messages': [{'role': 'user', 'content': 'validation'}]}
        data.pop('system_prompt', None)
        data.pop('compare_model', None)
        data.pop('compare_device', None)
        branches = data.pop('branches', [])
        slot = data.pop('branch_slot', len(branches) if isinstance(branches, list) else 0)
        if not isinstance(branches, list) or len(branches) > 8:
            raise serializers.ValidationError('Keep at most 8 earlier conversation versions.')
        try:
            for version in branches:
                validate_messages(version)
        except ValueError as exc:
            raise serializers.ValidationError('Earlier conversation version: ' + str(exc)) from exc
        if type(slot) is not int or not 0 <= slot <= len(branches):
            raise serializers.ValidationError('branch_slot must point inside the conversation versions.')
        serializers.ChoiceField(choices=['blind', 'base-trained']).run_validation(data.pop('comparison_mode', 'blind'))
        form = CompletionInput(data=data); form.is_valid(raise_exception=True)
        models = [value.get('model'), value.get('compare_model')]
        from modelanvil.identity.models import get_accessible_queryset
        for identifier in filter(None, models):
            try:
                identifier = serializers.UUIDField().run_validation(identifier)
                exists = get_accessible_queryset(ModelVersion).filter(model_version_id=identifier).exists()
                if not exists:
                    _external_inference().resolve(identifier, get_active_tenant(), get_active_project())
                    exists = True
            except (ValueError, TypeError, serializers.ValidationError):
                exists = False
            if not exists:
                raise serializers.ValidationError('Select an accessible model version.')
        if value.get('image_artifact'):
            from modelanvil.runners.training.vlm_data import read_image
            try: read_image(value['image_artifact'], get_active_tenant(), get_active_project())
            except ValueError as exc: raise serializers.ValidationError(str(exc)) from exc
            if value.get('system_prompt') or value.get('compare_model') or value.get('comparison_mode') == 'base-trained':
                raise serializers.ValidationError('Vision conversations support single-model visual questions without system prompts.')
        prompt = value.get('system_prompt', '')
        if not isinstance(prompt, str) or len(prompt) > 8000:
            raise serializers.ValidationError('System prompt must fit within 8,000 characters.')
        return value


class ConversationViewSet(TenantScopedViewSet):
    queryset = ChatConversation.objects.all()
    serializer_class = ConversationSerializer
    lookup_field = 'conversation_id'
    http_method_names = ['get', 'post', 'patch', 'delete', 'head', 'options']

    def get_queryset(self):
        from modelanvil.identity.models import role_at_least, Role
        queryset = super().get_queryset()
        if not role_at_least(self.request.modelanvil_role, Role.MANAGER):
            from modelanvil.annotation.models import LabelingCampaign
            formal = LabelingCampaign.all_objects.filter(tenant_id=get_active_tenant(), configuration__origin='formal_preference')
            queryset = queryset.exclude(comparisons__review_campaign__in=formal)
        return queryset

    def perform_create(self, serializer):
        serializer.save(tenant_id=get_active_tenant(), project=selected_project(), revision_no=1)

    def perform_update(self, serializer):
        from django.db import transaction
        from modelanvil.core.exceptions import WorkflowConflict
        with transaction.atomic():
            current = self.get_queryset().select_for_update().get(pk=serializer.instance.pk)
            if serializer.validated_data.get('revision_no') != current.revision_no:
                raise WorkflowConflict('This conversation changed; refresh before saving.')
            serializer.instance = current
            serializer.save(revision_no=current.revision_no + 1)


class PresetSerializer(serializers.ModelSerializer):
    name = serializers.CharField(max_length=80, trim_whitespace=True)
    system_prompt = serializers.CharField(max_length=8000, allow_blank=True, required=False, trim_whitespace=False)
    temperature = serializers.FloatField(min_value=0, max_value=2, required=False)
    max_tokens = serializers.IntegerField(min_value=1, max_value=256, required=False)
    seed = serializers.IntegerField(min_value=0, max_value=2147483647, required=False)
    prompt_format = serializers.ChoiceField(choices=['model', 'plain', 'chatml'], required=False)

    class Meta:
        model = ChatPreset
        fields = ['preset_id', 'name', 'description', 'system_prompt', 'temperature', 'max_tokens', 'seed', 'prompt_format', 'created_at', 'updated_at']
        read_only_fields = ['preset_id', 'created_at', 'updated_at']

    def validate(self, attrs):
        unknown = set(self.initial_data) - set(self.fields)
        if unknown:
            raise serializers.ValidationError('Unsupported preset fields: ' + ', '.join(sorted(unknown)))
        if 'temperature' in attrs and not math.isfinite(attrs['temperature']):
            raise serializers.ValidationError('Temperature must be finite.')
        if not attrs.get('name', getattr(self.instance, 'name', '')).strip():
            raise serializers.ValidationError('Name the preset.')
        return attrs


class PresetViewSet(TenantScopedViewSet):
    """Named chat settings shared within the active project."""
    queryset = ChatPreset.objects.all()
    serializer_class = PresetSerializer
    lookup_field = 'preset_id'
    http_method_names = ['get', 'post', 'patch', 'delete', 'head', 'options']
    pagination_class = None

    def get_queryset(self):
        return super().get_queryset().filter(project=selected_project())

    def _save(self, serializer, **extra):
        from django.db import transaction
        try:
            with transaction.atomic():
                serializer.save(**extra)
        except IntegrityError:
            raise serializers.ValidationError('A preset with this name already exists in this project.') from None

    def perform_create(self, serializer):
        if self.get_queryset().count() >= 100:
            raise serializers.ValidationError('A project can keep at most 100 chat presets.')
        self._save(serializer, tenant_id=get_active_tenant(), project=selected_project(), created_by=str(self.request.user.pk))

    def perform_update(self, serializer):
        self._save(serializer)


MAX_TEST_SETS = 50
MAX_TEST_CASES = 50
MAX_TEST_RUNS = 20
OUTCOMES = ('pass', 'fail', 'unsure')


def _clean_text(value, limit, label):
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise serializers.ValidationError(f'{label} must be text of 1 to {limit:,} characters.')
    return value.strip()


class TestSetSerializer(serializers.ModelSerializer):
    name = serializers.CharField(max_length=80, trim_whitespace=True)
    job = serializers.CharField(max_length=1500, trim_whitespace=True)
    rules = serializers.CharField(max_length=2000, allow_blank=True, required=False, trim_whitespace=True)
    cases = serializers.JSONField()

    class Meta:
        model = ConversationTestSet
        fields = ['set_id', 'name', 'job', 'rules', 'cases', 'runs', 'created_at', 'updated_at']
        read_only_fields = ['set_id', 'runs', 'created_at', 'updated_at']

    def validate_cases(self, value):
        if not isinstance(value, list) or not 1 <= len(value) <= MAX_TEST_CASES:
            raise serializers.ValidationError(f'A test set holds 1 to {MAX_TEST_CASES} conversations.')
        cases, seen = [], set()
        for item in value:
            if not isinstance(item, dict) or set(item) - {'id', 'kind', 'varied', 'turns'}:
                raise serializers.ValidationError('Each conversation has id, kind, varied and turns.')
            identifier = _clean_text(item.get('id'), 40, 'Conversation id')
            if identifier in seen:
                raise serializers.ValidationError('Conversation ids must be unique.')
            seen.add(identifier)
            turns = item.get('turns')
            if not isinstance(turns, list) or not 1 <= len(turns) <= 3:
                raise serializers.ValidationError('Each conversation has 1 to 3 user turns.')
            kind = item.get('kind', 'help')
            if kind not in ('help', 'decline'):
                raise serializers.ValidationError('Conversation kind is help or decline.')
            cases.append({'id': identifier, 'kind': kind, 'varied': str(item.get('varied', ''))[:200],
                          'turns': [_clean_text(turn, 2000, 'A user turn') for turn in turns]})
        return cases

    def validate(self, attrs):
        unknown = set(self.initial_data) - set(self.fields)
        if unknown:
            raise serializers.ValidationError('Unsupported test set fields: ' + ', '.join(sorted(unknown)))
        return attrs


class TestRunInput(serializers.Serializer):
    model_id = serializers.CharField(max_length=64)
    model_name = serializers.CharField(max_length=180)
    judge_name = serializers.CharField(max_length=180, required=False, allow_blank=True)
    results = serializers.ListField(child=serializers.DictField(), min_length=1, max_length=MAX_TEST_CASES)


class TestSetViewSet(TenantScopedViewSet):
    """Regression sets: the same simulated conversations, replayed and graded for every model version."""
    queryset = ConversationTestSet.objects.all()
    serializer_class = TestSetSerializer
    lookup_field = 'set_id'
    http_method_names = ['get', 'post', 'delete', 'head', 'options']
    pagination_class = None

    def get_queryset(self):
        return super().get_queryset().filter(project=selected_project())

    def perform_create(self, serializer):
        if self.get_queryset().count() >= MAX_TEST_SETS:
            raise serializers.ValidationError(f'A project keeps at most {MAX_TEST_SETS} test sets.')
        from django.db import transaction
        try:
            with transaction.atomic():
                serializer.save(tenant_id=get_active_tenant(), project=selected_project(), created_by=str(self.request.user.pk))
        except IntegrityError:
            raise serializers.ValidationError('A test set with this name already exists in this project.') from None

    @action(detail=True, methods=['post'])
    def runs(self, request, set_id=None):
        """Record one graded replay. Keeps the most recent runs only."""
        from django.db import transaction
        from django.utils import timezone
        from modelanvil.core.ids import uuid7
        form = TestRunInput(data=request.data); form.is_valid(raise_exception=True)
        data = form.validated_data
        with transaction.atomic():
            test_set = self.get_queryset().select_for_update().get(pk=self.get_object().pk)
            known = {case['id'] for case in test_set.cases}
            results, seen = [], set()
            for item in data['results']:
                identifier, outcome = item.get('case_id'), item.get('outcome')
                if identifier not in known or identifier in seen or outcome not in OUTCOMES:
                    raise serializers.ValidationError('Each result names a conversation in this set once, with outcome pass, fail or unsure.')
                seen.add(identifier)
                results.append({'case_id': identifier, 'outcome': outcome, 'reply': str(item.get('reply', ''))[:1000], 'reason': str(item.get('reason', ''))[:400]})
            run = {'run_id': str(uuid7()), 'model_id': data['model_id'], 'model_name': data['model_name'], 'judge_name': data.get('judge_name', ''),
                   'at': timezone.now().isoformat(), 'results': results}
            test_set.runs = [*test_set.runs, run][-MAX_TEST_RUNS:]
            test_set.save(update_fields=['runs', 'updated_at'])
        return Response(self.get_serializer(test_set).data, status=201)




def _deployment_json(item, request=None, canaries=None):
    from modelanvil.runners.deployments import previous_version_id
    version = item.model_version
    return {'deployment_id': str(item.deployment_id), 'name': item.name, 'model': item.name,
            'model_version_id': str(version.model_version_id), 'model_version': version.pk, 'model_name': version.model.name,
            'revision_no': version.revision_no, 'system_prompt': item.system_prompt, 'temperature': item.temperature,
            'max_tokens': item.max_tokens, 'history': list(reversed(item.history)), 'can_roll_back': previous_version_id(item) is not None,
            'catch_failures': item.catch_failures,
            **({'canary': canaries.get(item.pk)} if canaries is not None else {}),
            'created_at': item.created_at.isoformat(), 'updated_at': item.updated_at.isoformat()}


def _running_canaries(items):
    """{deployment pk: running canary json} in one query, or None when canaries are off (the key is left out)."""
    from modelanvil.runners import canary
    from modelanvil.runners.models import DeploymentCanary
    if not canary.feature_enabled():
        return None
    rows = DeploymentCanary.all_objects.filter(deployment__in=[i.pk for i in items], status='running').select_related('candidate_version')
    return {row.deployment_id: canary.as_json(row) for row in rows}


def _cycle_json(cycle):
    return {'cycle_id': str(cycle.cycle_id), 'trigger': cycle.trigger, 'status': cycle.status, 'fixes': len(cycle.failure_ids),
            'example_count': cycle.example_count, 'reason': cycle.reason, 'gate': cycle.gate,
            'previous_version_id': str(cycle.previous_version_id) if cycle.previous_version_id else None,
            'candidate_version_id': str(cycle.candidate_version_id) if cycle.candidate_version_id else None,
            'training_run_id': str(cycle.training_run_id) if cycle.training_run_id else None,
            'evaluation_run_id': str(cycle.evaluation_run_id) if cycle.evaluation_run_id else None,
            'created_at': cycle.created_at.isoformat(), 'finished_at': cycle.finished_at.isoformat() if cycle.finished_at else None}


def _self_improvement_json(item):
    from modelanvil.runners import self_improvement as si
    from modelanvil.runners.models import ImprovementCycle, SelfImprovementPolicy
    policy = SelfImprovementPolicy.all_objects.filter(deployment=item).first()
    cycles = ImprovementCycle.all_objects.filter(deployment=item).order_by('-created_at', '-pk')[:10]
    return {'available': si.feature_enabled(), 'flag': si.FLAG,
            'policy': {'enabled': policy.enabled, 'cadence': policy.cadence, 'hour_utc': policy.hour_utc, 'min_fixes': policy.min_fixes}
            if policy else None,
            'next_run': si.next_run(policy).isoformat() if policy and policy.enabled else None,
            'pending_fixes': len(si.pending_fixes(item)), 'has_recipe': si.lineage_run(item.model_version) is not None,
            'cycles': [_cycle_json(c) for c in cycles],
            'promoted': ImprovementCycle.all_objects.filter(deployment=item, status='promoted').count()}


class DeploymentViewSet(TenantScopedViewSet):
    """Named deployments: apps call a stable name on the chat completions route; redeploy swaps the version."""
    queryset = ModelDeployment.objects.all()
    serializer_class = None
    pagination_class = None
    http_method_names = ['get', 'post', 'delete', 'head', 'options']
    lookup_field = 'name'
    lookup_value_regex = '[a-z0-9-]{1,48}'

    def _queryset(self):
        from modelanvil.runners.models import ModelDeployment
        return ModelDeployment.all_objects.select_related('model_version__model').filter(
            tenant_id=get_active_tenant(), project=selected_project())

    def _require_engineer(self):
        from modelanvil.identity.models import role_at_least, Role
        if not role_at_least(getattr(self.request, 'modelanvil_role', None), Role.ENGINEER):
            from rest_framework.exceptions import PermissionDenied
            raise PermissionDenied('Engineer role is required to change deployments.')

    def _get(self, name):
        item = self._queryset().filter(name=name).first()
        if item is None:
            from rest_framework.exceptions import NotFound
            raise NotFound('No deployment with this name in the project.')
        return item

    def _chat_version(self, identifier):
        from modelanvil.runners.capabilities import model_capabilities
        try:
            version = get_accessible_queryset(ModelVersion).select_related('model').filter(model_version_id=identifier).first()
        except (ValueError, DjangoValidationError):
            version = None
        if version is None:
            raise serializers.ValidationError({'model_version': 'Choose a model in this project.'})
        chat = model_capabilities(version)['chat']
        if not chat['eligible']:
            raise serializers.ValidationError({'model_version': f'This model cannot answer chat requests yet: {chat["reason"]}'})
        return version

    def list(self, request):
        items = list(self._queryset())
        canaries = _running_canaries(items)
        return Response({'results': [_deployment_json(item, canaries=canaries) for item in items]})

    def retrieve(self, request, name=None):
        item = self._get(name)
        return Response(_deployment_json(item, canaries=_running_canaries([item])))

    def create(self, request):
        """Deploy in one step: create the name, or point an existing name at this version."""
        from modelanvil.runners import deployments
        self._require_engineer()
        data = request.data if isinstance(request.data, dict) else {}
        unknown = set(data) - {'name', 'model_version', 'system_prompt', 'temperature', 'max_tokens'}
        if unknown:
            raise serializers.ValidationError('Unsupported deployment fields: ' + ', '.join(sorted(unknown)))
        version = self._chat_version(data.get('model_version'))
        from modelanvil.runners.capabilities import model_capabilities
        if (data.get('system_prompt') or '').strip() and model_capabilities(version)['chat'].get('format') == 'cpu-reference':
            raise serializers.ValidationError({'system_prompt': 'This model answers one plain prompt; leave the system prompt empty.'})
        try:
            item, created = deployments.deploy(tenant=get_active_tenant(), project=selected_project(), name=data.get('name'),
                version=version, actor=request.user.pk, system_prompt=data.get('system_prompt', ''),
                temperature=data.get('temperature'), max_tokens=data.get('max_tokens'))
        except ValueError as exc:
            raise serializers.ValidationError(str(exc)) from None
        record_audit('deployment.deploy', 'model_deployment', item.deployment_id,
            input_snapshot={'name': item.name, 'model_version': str(version.model_version_id), 'created': created})
        return Response(_deployment_json(item), status=201 if created else 200)

    @action(detail=True, methods=['post'], url_path='rollback')
    def rollback(self, request, name=None):
        from modelanvil.runners import deployments
        self._require_engineer()
        item = self._get(name)
        def resolve_version(identifier):
            return get_accessible_queryset(ModelVersion).filter(model_version_id=identifier).first()
        try:
            deployments.rollback(item, actor=request.user.pk, resolve_version=resolve_version)
        except ValueError as exc:
            raise serializers.ValidationError(str(exc)) from None
        record_audit('deployment.rollback', 'model_deployment', item.deployment_id,
            input_snapshot={'name': item.name, 'model_version': str(item.model_version.model_version_id)})
        return Response(_deployment_json(self._get(name)))

    @action(detail=True, methods=['post'], url_path='catch-failures')
    def catch_failures(self, request, name=None):
        """Turn automatic failure catching on or off: empty, cut-off and looping replies go to the failure inbox."""
        self._require_engineer()
        data = request.data if isinstance(request.data, dict) else {}
        if set(data) != {'enabled'} or type(data['enabled']) is not bool:
            raise serializers.ValidationError('Send {"enabled": true} or {"enabled": false}.')
        item = self._get(name)
        item.catch_failures = data['enabled']
        item.save(update_fields=['catch_failures', 'updated_at'])
        record_audit('deployment.catch_failures', 'model_deployment', item.deployment_id,
            input_snapshot={'name': item.name, 'enabled': item.catch_failures})
        return Response(_deployment_json(item))

    @action(detail=True, methods=['get', 'post'], url_path='self-improvement')
    def self_improvement(self, request, name=None):
        """Experimental: retrain this deployment on its inbox fixes on a schedule, promoting only on a passed gate."""
        from modelanvil.runners import self_improvement as si
        item = self._get(name)
        if request.method == 'POST':
            self._require_engineer()
            data = request.data if isinstance(request.data, dict) else {}
            if set(data) - {'enabled', 'cadence', 'hour_utc', 'min_fixes'} or type(data.get('enabled')) is not bool:
                raise serializers.ValidationError('Send enabled (true or false), and optionally cadence, hour_utc and min_fixes.')
            try:
                policy = si.configure(item, actor=request.user.pk, owner=getattr(request.auth, 'created_by', None), enabled=data['enabled'],
                                      **{k: data[k] for k in ('cadence', 'hour_utc', 'min_fixes') if k in data})
            except ValueError as exc:
                raise serializers.ValidationError(str(exc)) from None
            record_audit('deployment.self_improvement', 'model_deployment', item.deployment_id,
                input_snapshot={'name': item.name, 'enabled': policy.enabled, 'cadence': policy.cadence,
                                'hour_utc': policy.hour_utc, 'min_fixes': policy.min_fixes})
        return Response(_self_improvement_json(item))

    @action(detail=True, methods=['post'], url_path='self-improvement/run')
    def self_improvement_run(self, request, name=None):
        """Start a cycle now with whatever fixes are waiting, instead of waiting for the schedule."""
        from modelanvil.runners import self_improvement as si
        from modelanvil.runners.models import SelfImprovementPolicy
        self._require_engineer()
        item = self._get(name)
        policy = SelfImprovementPolicy.all_objects.filter(deployment=item, enabled=True).first()
        try:
            if policy is None:
                si.require_feature()
                raise si.SelfImprovementError('Turn on self-improvement for this deployment first.')
            cycle = si.start(policy, trigger='manual', force=True)
        except ValueError as exc:
            raise serializers.ValidationError(str(exc)) from None
        try:
            si.advance(cycle, si.api_driver(policy))
        except ValueError as exc:
            si._finish(cycle, 'failed', str(exc))
        record_audit('deployment.self_improvement_run', 'model_deployment', item.deployment_id,
            input_snapshot={'name': item.name, 'cycle_id': str(cycle.cycle_id)})
        return Response(_self_improvement_json(item), status=201)

    @action(detail=True, methods=['get', 'post'], url_path='canary')
    def canary(self, request, name=None):
        """Experimental: send a share of traffic to a new version, then promote or roll back on what it served."""
        from modelanvil.runners import canary
        from modelanvil.runners.models import DeploymentCanary
        item = self._get(name)
        if request.method == 'POST':
            self._require_engineer()
            data = request.data if isinstance(request.data, dict) else {}
            unknown = set(data) - {'model_version', 'percent', 'min_requests', 'minutes'}
            if unknown:
                raise serializers.ValidationError('Unsupported canary fields: ' + ', '.join(sorted(unknown)))
            try:
                canary.require_feature()
                version = self._chat_version(data.get('model_version'))
                from modelanvil.runners.capabilities import model_capabilities
                if item.system_prompt and model_capabilities(version)['chat'].get('format') == 'cpu-reference':
                    raise canary.CanaryError('This model answers one plain prompt, but the deployment adds a system prompt.')
                row = canary.start(item, version, actor=request.user.pk,
                                   **{k: data.get(k) for k in ('percent', 'min_requests', 'minutes')})
            except canary.CanaryError as exc:
                raise serializers.ValidationError(str(exc)) from None
            record_audit('deployment.canary_start', 'model_deployment', item.deployment_id,
                input_snapshot={'name': item.name, 'model_version': str(version.model_version_id), 'percent': row.percent,
                                'min_requests': row.min_requests, 'minutes': row.minutes})
        rows = DeploymentCanary.all_objects.filter(deployment=item).select_related('candidate_version')[:10]
        current = next((r for r in rows if r.status == 'running'), None)
        return Response({'available': canary.feature_enabled(), 'flag': canary.FLAG,
                         'running': canary.as_json(current) if current else None,
                         'recent': [canary.as_json(r) for r in rows if r.status != 'running']},
                        status=201 if request.method == 'POST' else 200)

    def _decide_canary(self, request, name, decide, event):
        from modelanvil.runners import canary
        self._require_engineer()
        item = self._get(name)
        current = canary.running(item)
        try:
            canary.require_feature()
            if current is None:
                raise canary.CanaryError('No canary is running on this deployment.')
            row = decide(current, actor=request.user.pk)
        except canary.CanaryError as exc:
            raise serializers.ValidationError(str(exc)) from None
        record_audit(event, 'model_deployment', item.deployment_id, input_snapshot={'name': item.name, 'canary_id': str(row.canary_id),
                                                                                   'status': row.status})
        return Response({'canary': canary.as_json(row), 'deployment': _deployment_json(self._get(name))})

    @action(detail=True, methods=['post'], url_path='canary/promote')
    def canary_promote(self, request, name=None):
        from modelanvil.runners import canary
        return self._decide_canary(request, name, canary.promote_now, 'deployment.canary_promote')

    @action(detail=True, methods=['post'], url_path='canary/rollback')
    def canary_rollback(self, request, name=None):
        from modelanvil.runners import canary
        return self._decide_canary(request, name, canary.rollback_now, 'deployment.canary_rollback')

    @action(detail=True, methods=['get'], url_path='memory')
    def memory(self, request, name=None):
        """Experimental: what each version on this deployment learned and why it went live, newest first."""
        from modelanvil.runners import model_memory
        item = self._get(name)
        if not model_memory.feature_enabled():
            return Response({'available': False, 'flag': model_memory.FLAG, 'entries': []})
        return Response(model_memory.summary(item))

    def destroy(self, request, name=None):
        self._require_engineer()
        item = self._get(name)
        record_audit('deployment.remove', 'model_deployment', item.deployment_id, input_snapshot={'name': item.name})
        item.delete()
        return Response(status=204)


MAX_CHAT_EXAMPLES = 1000


class ExampleSerializer(serializers.ModelSerializer):
    conversation_id = serializers.UUIDField(required=False, allow_null=True, write_only=True)
    source_conversation_id = serializers.UUIDField(source='conversation.conversation_id', read_only=True, allow_null=True)
    model_name = serializers.CharField(max_length=180, allow_blank=True, required=False)

    class Meta:
        model = ChatExample
        fields = ['example_id', 'messages', 'conversation_id', 'source_conversation_id', 'model_name', 'edited', 'created_at']
        read_only_fields = ['example_id', 'source_conversation_id', 'created_at']

    def validate_messages(self, value):
        try:
            messages = validate_messages(value)
        except ValueError as exc:
            raise serializers.ValidationError(str(exc)) from exc
        if messages[-1]['role'] != 'assistant' or not any(m['role'] == 'user' for m in messages):
            raise serializers.ValidationError('A training example needs at least one user message and ends with the assistant reply.')
        return messages

    def validate(self, attrs):
        unknown = set(self.initial_data) - set(self.fields)
        if unknown:
            raise serializers.ValidationError('Unsupported example fields: ' + ', '.join(sorted(unknown)))
        identifier = attrs.pop('conversation_id', None)
        if identifier is not None:
            conversation = ConversationViewSet.queryset.filter(tenant_id=get_active_tenant(), project=selected_project(), conversation_id=identifier).first()
            if conversation is None:
                raise serializers.ValidationError('Select a conversation in this project.')
            attrs['conversation'] = conversation
        return attrs


class ExampleViewSet(TenantScopedViewSet):
    """Chat replies saved as training records, ready to download or fine-tune on."""
    queryset = ChatExample.objects.select_related('conversation')
    serializer_class = ExampleSerializer
    lookup_field = 'example_id'
    http_method_names = ['get', 'post', 'delete', 'head', 'options']
    pagination_class = None

    def get_queryset(self):
        return super().get_queryset().filter(project=selected_project())

    def perform_create(self, serializer):
        if self.get_queryset().count() >= MAX_CHAT_EXAMPLES:
            raise serializers.ValidationError(f'A project keeps at most {MAX_CHAT_EXAMPLES:,} saved examples. Download and remove some first.')
        serializer.save(tenant_id=get_active_tenant(), project=selected_project(), created_by=str(self.request.user.pk))

    @action(detail=False, methods=['get'])
    def export(self, request):
        """JSONL in the role-preserving {"messages": [...]} shape the fine-tuning import accepts."""
        from django.http import HttpResponse
        rows = self.get_queryset().order_by('created_at', 'pk')
        body = ''.join(json.dumps({'messages': row.messages}, ensure_ascii=False) + '\n' for row in rows)
        response = HttpResponse(body.encode(), content_type='application/x-ndjson; charset=utf-8')
        response['Content-Disposition'] = 'attachment; filename="chat-examples.jsonl"'
        return response


class CapturedExchangeSerializer(serializers.ModelSerializer):
    class Meta:
        model = CapturedExchange
        fields = ['exchange_id', 'model_ref', 'model_name', 'messages', 'reply', 'usage', 'elapsed_seconds', 'status', 'created_at']
        read_only_fields = fields


class CaptureSettingsInput(serializers.Serializer):
    enabled = serializers.BooleanField()
    model_ids = serializers.ListField(child=serializers.CharField(max_length=64), max_length=20)

    def validate(self, attrs):
        unknown = set(self.initial_data) - set(self.fields)
        if unknown:
            raise serializers.ValidationError('Unsupported capture fields: ' + ', '.join(sorted(unknown)))
        if attrs['enabled'] and not attrs['model_ids']:
            raise serializers.ValidationError('Pick at least one model to record.')
        return attrs


class KeepInput(serializers.Serializer):
    reply = serializers.CharField(required=False, max_length=20000, trim_whitespace=False)


class CapturedExchangeViewSet(TenantScopedViewSet):
    """Replies recorded from your app's traffic, reviewed one by one into training examples."""
    queryset = CapturedExchange.objects.all()
    serializer_class = CapturedExchangeSerializer
    lookup_field = 'exchange_id'
    http_method_names = ['get', 'post', 'put', 'delete', 'head', 'options']

    def get_queryset(self):
        rows = super().get_queryset().filter(project=selected_project())
        status = self.request.query_params.get('status')
        return rows.filter(status=status) if status in {'new', 'kept', 'dismissed'} else rows

    def create(self, request, *args, **kwargs):
        from rest_framework.exceptions import MethodNotAllowed
        raise MethodNotAllowed('POST')

    @action(detail=False, methods=['get', 'put'], url_path='settings')
    def capture_settings(self, request):
        project = selected_project()
        setting = TrafficCapture.objects.filter(tenant_id=get_active_tenant(), project=project).first()
        if request.method == 'PUT':
            form = CaptureSettingsInput(data=request.data); form.is_valid(raise_exception=True)
            setting, _ = TrafficCapture.objects.update_or_create(tenant_id=get_active_tenant(), project=project,
                defaults={**form.validated_data, 'updated_by': str(request.user.pk)})
        from django.db.models import Count
        counts = {row['status']: row['n'] for row in CapturedExchange.objects.filter(tenant_id=get_active_tenant(), project=project).values('status').annotate(n=Count('pk'))}
        return Response({'enabled': bool(setting and setting.enabled), 'model_ids': setting.model_ids if setting else [],
                         'counts': {key: counts.get(key, 0) for key in ('new', 'kept', 'dismissed')}, 'limit': traffic_capture.MAX_CAPTURED})

    @action(detail=True, methods=['post'])
    def keep(self, request, exchange_id=None):
        """Save as a chat training example, optionally with a corrected reply."""
        row = self.get_object()
        form = KeepInput(data=request.data); form.is_valid(raise_exception=True)
        reply = form.validated_data.get('reply', row.reply)
        example = ExampleSerializer(data={'messages': [*row.messages, {'role': 'assistant', 'content': reply}],
            'model_name': f'Captured from {row.model_name}'[:180] if row.model_name else 'Captured traffic'})
        example.is_valid(raise_exception=True)
        examples = ExampleViewSet.queryset.filter(tenant_id=get_active_tenant(), project=row.project)
        if examples.count() >= MAX_CHAT_EXAMPLES:
            raise serializers.ValidationError(f'A project keeps at most {MAX_CHAT_EXAMPLES:,} saved examples. Download and remove some first.')
        saved = example.save(tenant_id=get_active_tenant(), project=row.project, created_by=str(request.user.pk), edited=reply != row.reply)
        row.status = 'kept'; row.save(update_fields=['status', 'updated_at'])
        return Response({**self.get_serializer(row).data, 'example_id': str(saved.example_id)})

    @action(detail=True, methods=['post'])
    def dismiss(self, request, exchange_id=None):
        row = self.get_object(); row.status = 'dismissed'; row.save(update_fields=['status', 'updated_at'])
        return Response(self.get_serializer(row).data)

    @action(detail=False, methods=['post'])
    def clear(self, request):
        """Delete every recorded exchange that was not kept. Kept ones already live on as training examples."""
        deleted, _ = self.get_queryset().exclude(status='kept').delete()
        return Response({'deleted': deleted})


class ComparisonInput(serializers.Serializer):
    conversation_id = serializers.UUIDField()
    messages = serializers.JSONField()
    responses = serializers.ListField(child=serializers.DictField(), min_length=2, max_length=2)


class ComparisonSerializer(serializers.ModelSerializer):
    review_campaign_id = serializers.UUIDField(source='review_campaign.campaign_id', read_only=True, allow_null=True)
    conversation_id = serializers.UUIDField(source='conversation.conversation_id', read_only=True, allow_null=True)
    sides = serializers.SerializerMethodField()
    review_eligible = serializers.SerializerMethodField()

    def get_review_eligible(self, comparison):
        return comparison.first_request.model_version_id is not None and comparison.second_request.model_version_id is not None

    def get_sides(self, comparison):
        roles = {}
        if self.context.get('request') and self.context['request'].query_params.get('view') == 'base-trained':
            from django.db.models import Q
            from modelanvil.runners.models import TrainingRun
            first, second = comparison.first_request.model_version_id, comparison.second_request.model_version_id
            lineage = get_accessible_queryset(TrainingRun).filter(status='completed', job__status='succeeded').filter(
                Q(base_model_version_id=first, output_model_version_id=second) | Q(base_model_version_id=second, output_model_version_id=first)).first()
            if lineage and first is not None and second is not None:
                roles = {lineage.base_model_version_id: 'base', lineage.output_model_version_id: 'trained'}
        sides = []
        for label, first in (('A', comparison.first_is_a), ('B', not comparison.first_is_a)):
            request = comparison.first_request if first else comparison.second_request
            value = {'label': label, 'text': comparison.first_text if first else comparison.second_text}
            if comparison.vote or roles:
                value.update(model=str(request.model_version.model_version_id) if request.model_version_id is not None else request.provider_snapshot['id'],
                    name=request.model_version.model.name if request.model_version_id is not None else request.provider_snapshot['name'],
                    destination=request.provider_snapshot.get('endpoint', 'local execution host'), credential_id=request.provider_snapshot.get('credential_id'),
                    requested_model=request.provider_snapshot.get('model'), reported_model=request.provider_snapshot.get('reported_model'),
                    usage=request.usage, elapsed_seconds=request.elapsed_seconds, configuration=request.configuration)
            if roles:
                value['role'] = roles[request.model_version_id]
            sides.append(value)
        return sides

    class Meta:
        model = ChatComparison
        fields = ['comparison_id', 'conversation_id', 'messages', 'sides', 'vote', 'created_at', 'voted_at', 'review_campaign_id', 'review_eligible']
        read_only_fields = fields


class ComparisonViewSet(TenantScopedViewSet):
    queryset = ChatComparison.objects.select_related('conversation', 'first_request__model_version__model', 'second_request__model_version__model')
    serializer_class = ComparisonSerializer
    lookup_field = 'comparison_id'
    http_method_names = ['get', 'post', 'head', 'options']

    def get_queryset(self):
        selected_project()
        from django.db.models import Q
        versions = get_accessible_queryset(ModelVersion).values('pk')
        targets = [value['id'] for value in _external_inference().catalog(get_active_tenant(), get_active_project())]
        queryset = super().get_queryset().filter(
            Q(first_request__model_version_id__in=versions) | Q(first_request__model_version__isnull=True, first_request__provider_snapshot__id__in=targets),
            Q(second_request__model_version_id__in=versions) | Q(second_request__model_version__isnull=True, second_request__provider_snapshot__id__in=targets))
        from modelanvil.identity.models import role_at_least, Role
        if not role_at_least(self.request.modelanvil_role, Role.MANAGER):
            from modelanvil.annotation.models import LabelingCampaign
            formal = LabelingCampaign.all_objects.filter(tenant_id=get_active_tenant(), configuration__origin='formal_preference')
            queryset = queryset.exclude(Q(review_campaign__in=formal) |
                Q(conversation__comparisons__review_campaign__in=formal))
        return queryset

    def create(self, request):
        import hashlib
        import secrets
        from django.db import transaction
        from modelanvil.runners.training.runtime import digest
        project = selected_project()
        form = ComparisonInput(data=request.data); form.is_valid(raise_exception=True)
        value = form.validated_data
        try:
            messages = validate_messages(value['messages'])
            conversation = ConversationViewSet.queryset.filter(tenant_id=get_active_tenant(), project=project,
                conversation_id=value['conversation_id']).first()
            if conversation is None:
                raise ValueError('Select a conversation in this project.')
            results = []
            for response in value['responses']:
                if set(response) != {'request_id', 'text'} or not isinstance(response['text'], str) or len(response['text']) > 32000:
                    raise ValueError('Each response needs its request ID and bounded actual output text.')
                identifier = serializers.UUIDField().run_validation(response['request_id'])
                record = InferenceRequest.all_objects.filter(request_id=identifier, tenant_id=get_active_tenant(),
                    project=project, principal_id=str(request.user.pk), status='completed').first()
                if record is None or not _external_inference().accessible_request(record, get_active_tenant(), project.pk) or record.input_digest != digest(messages):
                    raise ValueError('Use your completed requests for exactly the same comparison input.')
                if record.configuration.get('image_artifact'):
                    raise ValueError('Image responses require a separate visual review workflow; text comparisons are unsupported.')
                expected = hashlib.sha256(response['text'].encode()).hexdigest() if response['text'] else ''
                if expected != record.output_digest:
                    raise ValueError('Comparison output differs from its measured inference request.')
                results.append((record, response['text']))
            (first, first_text), (second, second_text) = sorted(results, key=lambda item: str(item[0].request_id))
            identity = lambda r: str(r.model_version_id) if r.model_version_id is not None else r.provider_snapshot['id']
            if first.pk == second.pk or identity(first) == identity(second):
                raise ValueError('Compare two distinct model versions and requests.')
            from modelanvil.runners.inference import generation_configuration
            settings = lambda record: generation_configuration(record.configuration)
            if settings(first) != settings(second):
                raise ValueError('Comparison generation settings must match; devices may differ.')
            with transaction.atomic():
                comparison, created = ChatComparison.all_objects.get_or_create(first_request=first, second_request=second,
                    defaults={'tenant_id': get_active_tenant(), 'project': project, 'conversation': conversation,
                        'first_text': first_text, 'second_text': second_text, 'first_is_a': bool(secrets.randbelow(2)), 'messages': messages})
                if comparison.conversation_id != conversation.pk:
                    raise ValueError('This response pair is already saved to another conversation.')
            return Response(self.get_serializer(comparison).data, status=201 if created else 200)
        except ValueError as exc:
            raise serializers.ValidationError(str(exc)) from exc

    @action(detail=True, methods=['post'], url_path='review-batch')
    def review_batch(self, request, comparison_id=None):
        from modelanvil.annotation.arena_review import review_comparison
        from modelanvil.core.models import record_audit
        try: campaign, created = review_comparison(self.get_object())
        except ValueError as exc: raise serializers.ValidationError(str(exc)) from exc
        if created:
            record_audit('comparison.review', 'chat_comparison', self.get_object().comparison_id,
                actor_id=request.modelanvil_actor_id, actor_kind=request.modelanvil_actor_kind,
                input_snapshot={'campaign_id': str(campaign.campaign_id), 'qualification': 'awaiting_independent_human_review'})
        return Response({'campaign_id': str(campaign.campaign_id), 'status': 'awaiting_independent_human_review'}, status=201 if created else 200)

    @action(detail=False, methods=['get'])
    def leaderboard(self, request):
        """Rank models by the blind votes this person can see in the project."""
        from modelanvil.runners.arena import Battle, leaderboard
        def identity(record):
            if record.model_version_id is not None:
                version = record.model_version
                return str(version.model_version_id), f'{version.model.name} · v{version.revision_no}' if version.revision_no > 1 else version.model.name
            return record.provider_snapshot['id'], record.provider_snapshot.get('name') or record.provider_snapshot['id']
        names, battles = {}, []
        for comparison in self.get_queryset().exclude(vote='').order_by('voted_at', 'pk'):
            (first, first_name), (second, second_name) = identity(comparison.first_request), identity(comparison.second_request)
            names[first], names[second] = first_name, second_name
            vote = comparison.vote
            if vote in ('A', 'B'):
                vote = 'first' if (vote == 'A') == comparison.first_is_a else 'second'
            battles.append(Battle(first, second, vote, comparison.voted_at))
        return Response(leaderboard(battles, names))

    @action(detail=True, methods=['post'])
    def vote(self, request, *args, **kwargs):
        from django.db import transaction
        from django.utils import timezone
        from modelanvil.core.exceptions import WorkflowConflict
        choice = serializers.ChoiceField(choices=['A', 'B', 'tie', 'neither']).run_validation(request.data.get('vote'))
        with transaction.atomic():
            comparison = self.get_queryset().select_for_update(of=('self',)).get(pk=self.get_object().pk)
            if comparison.vote:
                if comparison.vote != choice or comparison.voter_id != str(request.user.pk):
                    raise WorkflowConflict('This comparison already has a recorded preference.')
            else:
                comparison.vote, comparison.voter_id, comparison.voted_at = choice, str(request.user.pk), timezone.now()
                comparison.save(update_fields=['vote', 'voter_id', 'voted_at', 'updated_at'])
        return Response(self.get_serializer(comparison).data)


class CompletionStream:
    def __init__(self, iterator, stack, on_close):
        self.iterator, self.stack, self.on_close = iterator, stack, on_close
        self.closed = False
        self.context = copy_context()

    def __iter__(self):
        try:
            while True:
                try:
                    value = self.context.run(next, self.iterator)
                except StopIteration:
                    return
                yield value
        finally:
            self.close()

    def close(self):
        if not self.closed:
            self.closed = True
            try:
                self.context.run(self.iterator.close)
            finally:
                try:
                    self.context.run(self.on_close)
                finally:
                    self.context.run(self.stack.close)


class CompletionEventRenderer(JSONRenderer):
    media_type = 'text/event-stream'
    format = 'sse'


class InferenceViewSet(TenantScopedViewSet):
    queryset = ModelVersion.objects.select_related('model', 'tokenizer')
    serializer_class = None
    http_method_names = ['get', 'post', 'head', 'options']

    def get_renderers(self):
        if getattr(self, 'action', None) == 'completions':
            return [JSONRenderer(), CompletionEventRenderer()]
        return super().get_renderers()

    def create(self, request):
        from rest_framework.exceptions import MethodNotAllowed
        raise MethodNotAllowed('POST')

    def retrieve(self, request, pk=None):
        from rest_framework.exceptions import NotFound
        raise NotFound()

    @action(detail=False, methods=['post'], url_path='upload-image')
    def upload_image(self, request):
        import io
        from modelanvil.runners.training.vlm_math import decode_image
        from modelanvil.runners.model_catalog import _store
        project = selected_project(); file = request.data.get('file')
        if file is None or not hasattr(file, 'read') or not 0 < file.size <= 2 * 1024**2:
            raise serializers.ValidationError('Choose one PNG/JPEG image of at most 2 MiB and 1024 by 1024 pixels.')
        raw = file.read(2 * 1024**2 + 1)
        media = 'image/png' if raw.startswith(b'\x89PNG\r\n\x1a\n') else 'image/jpeg'
        try:
            _, pin = decode_image(raw, media)
            ref = _store(io.BytesIO(raw), tenant=get_active_tenant(), project=project.pk, name='vision-image', size=len(raw),
                media_type=media, metadata={'kind': 'vision_image', **pin})
        except (ValueError, OSError):
            raise serializers.ValidationError('Image is malformed or exceeds the supported PNG/JPEG limits.') from None
        return Response({**ref, 'image': pin}, status=201)

    @action(detail=False, methods=['post'], url_path='extract-document')
    def extract_document(self, request):
        """Return a document's text so chat can include it in a message. Nothing is stored."""
        from modelanvil.rag import attachments
        selected_project()
        if set(request.data) - {'file'}:
            raise serializers.ValidationError('Submit only one file.')
        file = request.data.get('file')
        if file is None or not hasattr(file, 'read') or not 0 < file.size <= 1024**2:
            raise serializers.ValidationError('Attach one PDF, DOCX or UTF-8 text file of at most 1 MiB.')
        try:
            text, metadata = attachments.extract(file.read(1024**2 + 1), file.name)
        except ValueError as exc:
            raise serializers.ValidationError(str(exc)) from None
        return Response({'name': Path(file.name).name[:180], 'text': text, 'characters': len(text),
            'source_sha256': metadata['source_sha256'], 'extraction': metadata['extraction']})

    def list(self, request):
        selected_project()
        from django.db.models import Q
        from modelanvil.runners.models import TrainingRun
        from modelanvil.runners.training import hf_runtime, mlx_runtime, cpu_hf_runtime, vlm_runtime, cpu_vlm_runtime, runtime, general_runtime
        trained_runs = get_accessible_queryset(TrainingRun).filter(status='completed', job__status='succeeded',
            base_model_version__architecture_ref__in=[cpu_hf_runtime.RUNTIME_ID, hf_runtime.RUNTIME_ID, mlx_runtime.RUNTIME_ID, vlm_runtime.RUNTIME_ID, cpu_vlm_runtime.RUNTIME_ID, runtime.RUNTIME_ID, general_runtime.RUNTIME_ID]).select_related('base_model_version').order_by('-created_at', '-pk')
        lineage = {}
        for run in trained_runs:
            if run.output_model_version_id:
                lineage.setdefault(run.output_model_version_id, run)
        from modelanvil.runners.models import AlignmentRun
        aligned = get_accessible_queryset(AlignmentRun).filter(status='completed', job__status='succeeded').values('output_model_version_id')
        rows = self.get_queryset().filter(Q(metadata__imported=True) | Q(metadata__managed_local=True) | Q(pk__in=lineage) | Q(pk__in=aligned) | Q(architecture_ref__in=[runtime.RUNTIME_ID, general_runtime.RUNTIME_ID, cpu_hf_runtime.RUNTIME_ID, hf_runtime.RUNTIME_ID, mlx_runtime.RUNTIME_ID, vlm_runtime.RUNTIME_ID, cpu_vlm_runtime.RUNTIME_ID])).exclude(architecture_ref__in=['modelanvil.ocr.v1', 'modelanvil.laya.v1'])
        from modelanvil.runners.capabilities import model_capabilities
        from modelanvil.runners.inference import model_chat_template
        eligible = [(v, model_capabilities(v)['chat']) for v in rows]
        eligible_ids = {str(v.model_version_id) for v, capability in eligible if capability['eligible']}
        entries = [{'id': str(v.model_version_id), 'object': 'model',
            'created': int(v.created_at.timestamp()), 'owned_by': 'modelanvil', 'name': v.model.name,
            'format': capability.get('format', v.metadata.get('format', 'safetensors')), 'load_tested': bool(capability.get('load_tested_devices')), 'load_tested_devices': capability.get('load_tested_devices', []),
            'devices': capability['devices'], 'max_tokens': capability['max_tokens'], 'context_limit': capability['context_limit'],
            'tokenizer_kind': capability.get('tokenizer_kind'), 'modalities': capability.get('modalities', ['text']),
            'training_run_id': str(lineage[v.pk].run_id) if v.pk in lineage else None,
            'base_model_id': str(lineage[v.pk].base_model_version.model_version_id) if v.pk in lineage and str(lineage[v.pk].base_model_version.model_version_id) in eligible_ids else None,
            'has_chat_template': bool(model_chat_template(v)), 'chat_template': model_chat_template(v)} for v, capability in eligible if capability['eligible']]
        # Deployment names come first: apps should call the stable name, not a version ID.
        by_id = {entry['id']: entry for entry in entries}
        named = [{**by_id[str(item.model_version.model_version_id)], 'id': item.name, 'name': item.name,
                  'deployment': {'name': item.name, 'model_version_id': str(item.model_version.model_version_id), 'model_name': item.model_version.model.name}}
                 for item in ModelDeployment.all_objects.select_related('model_version__model').filter(tenant_id=get_active_tenant(), project=selected_project())
                 if str(item.model_version.model_version_id) in by_id]
        return Response({'object': 'list', 'data': named + entries + _external_inference().catalog(get_active_tenant(), get_active_project())})

    @action(detail=False, methods=['post'], url_path='chat/completions')
    def completions(self, request):
        project = selected_project()
        deployment, served, arm, canary = self._apply_deployment(request, project)
        request._request.modelanvil_deployment = deployment
        request._request.modelanvil_canary = (canary.canary_id, arm) if canary is not None else None
        response = self._completions(request, project)
        if deployment is not None:
            response['X-ModelAnvil-Deployment'] = (f'{deployment.name}; model={served.model_version_id}'
                                                   + ('; canary=1' if arm == 'canary' else ''))
        return response

    def _apply_deployment(self, request, project):
        """A deployment name in ``model`` becomes its version, with the deployment's prompt and defaults."""
        from modelanvil.runners import canary, deployments
        data = request.data
        if not isinstance(data, dict):
            return None, None, None, None
        deployment = deployments.resolve(data.get('model'), tenant=get_active_tenant(), project=project)
        if deployment is None:
            return None, None, None, None
        served, arm, running = canary.route(deployment, data)
        request._full_data = deployments.apply(dict(data), deployment, version=served)
        return deployment, served, arm, running

    def _completions(self, request, project):
        if 'tools' in request.data or 'tool_choice' in request.data:
            from modelanvil.api.views.tools import compatible_completion
            return compatible_completion(self,request,project)
        from modelanvil.runners import openai_compat
        try:
            body, compatibility = openai_compat.normalize(request.data)
        except ValueError as exc:
            raise serializers.ValidationError(str(exc)) from None
        response = self._completion(request, project, body)
        if compatibility:
            response['X-ModelAnvil-Compatibility'] = '; '.join(compatibility)
        return response

    def _completion(self, request, project, body):
        form = CompletionInput(data=body); form.is_valid(raise_exception=True)
        options = form.validated_data
        if request.accepted_renderer.format == 'sse' and not options['stream']:
            raise serializers.ValidationError('Accept: text/event-stream requires stream: true.')
        version = self.get_queryset().filter(model_version_id=options['model']).first()
        provider = None
        if version is None:
            try:
                provider = _external_inference().resolve(options['model'], get_active_tenant(), project.pk)
            except ValueError:
                from rest_framework.exceptions import NotFound
                raise NotFound('Model or provider is unavailable in this project.') from None
        stack = ExitStack()
        from modelanvil.runners.training.runtime import digest
        from modelanvil.runners import inference_replay
        from modelanvil.runners.inference import snapshot_guard
        tenant = get_active_tenant()
        try:
            if provider is not None:
                def guard():
                    if _external_inference().resolve(options['model'], tenant, project.pk) != provider:
                        raise ValueError('External provider configuration changed.')
                guard()
                guard.identity = digest(provider)
            else:
                guard = snapshot_guard(version, tenant, project.pk)
        except ValueError as exc:
            raise serializers.ValidationError(str(exc)) from exc
        image_id = options.get('image_artifact')
        if (guard.format == 'vision' if version is not None else False) != (image_id is not None):
            raise serializers.ValidationError('Vision chat requires one image artifact; other models accept text only.')
        if image_id is not None:
            from modelanvil.runners.training.vlm_data import read_image
            from modelanvil.runners.training.runtime import digest
            try: _, image_pin = read_image(image_id, tenant, project.pk)
            except ValueError as exc: raise serializers.ValidationError(str(exc)) from exc
            model_guard = guard
            def guard():
                model_guard()
                if read_image(image_id, tenant, project.pk)[1] != image_pin:
                    raise ValueError('Vision image inputs or current access changed.')
            guard.format = model_guard.format
            guard.identity = digest({'model': model_guard.identity, 'image': image_pin})
            # JSON persistence uses string identities; never serialize raw image bytes.
            options['image_artifact'] = str(image_id)
        replay, replayed = inference_replay.reserve(request, options, guard.identity)
        tenant = get_active_tenant()
        record = None
        runtime_evidence = {}
        if version is not None:
            from modelanvil.runners.inference import runtime_signature, runtime_input_identity, runtime_provenance
            runtime_evidence = {'format': guard.format, 'signature': runtime_signature(guard.format, options['device']),
                                'input_identity': runtime_input_identity(version), 'device': options['device'],
                                'provenance': runtime_provenance(guard.format, options['device'])}
        if not replayed:
            record = InferenceRequest.all_objects.create(tenant_id=tenant, project=project, model_version=version,
                provider_snapshot=_external_inference().public_target(str(options['model']), provider) if provider else {},
                principal_id=str(request.user.pk), input_digest=digest(options['messages']),
                configuration={**{k: v for k, v in options.items() if k not in {'messages', 'model'}},
                               **({'_runtime': runtime_evidence} if runtime_evidence else {})})
        output = ''
        measurement = {}
        session = {}

        def assert_current():
            from modelanvil.identity.auth import ApiKeyAuthentication, TenantRBAC
            principal = ApiKeyAuthentication().authenticate(request)
            if (principal is None or principal[0].pk != request.user.pk
                    or get_active_tenant() != tenant or get_active_project() != project.pk
                    or not TenantRBAC().has_permission(request, self)):
                raise ValueError('Current inference access is unavailable.')
            guard()

        if replayed:
            try:
                assert_current()
            except ValueError as exc:
                raise serializers.ValidationError('Current inference inputs changed; cached output withheld.') from exc
            body = replay.response_body
            if options['stream']:
                iterator = inference_replay.events(body, assert_current, include_usage=options.get('stream_options', {}).get('include_usage', False))
                response = StreamingHttpResponse(CompletionStream(iterator, stack, lambda: None), content_type='text/event-stream')
                response['Cache-Control'] = 'no-cache'
                response['X-Accel-Buffering'] = 'no'
            else:
                response = Response(body)
            return inference_replay.headers(response, replay, True)

        def completion_body(final):
            # Opt-in CPU fallback reports the device that actually ran, never the requested GPU.
            fallback = session.get('fallback')
            return {**base, 'object': 'chat.completion', 'choices': [{'index': 0,
                'message': {'role': 'assistant', 'content': output}, 'finish_reason': final['finish_reason']}],
                'usage': final['usage'], 'modelanvil': {'device': fallback['actual_device'] if fallback else options['device'],
                    'elapsed_seconds': final['elapsed_seconds'],
                    **({'requested_device': options['device'], 'fallback': fallback} if fallback else {}),
                    **({'runtime': runtime_evidence} if runtime_evidence else {})}}

        def record_finish(status, final=None):
            from django.utils import timezone
            import hashlib
            final = final or measurement
            provider_evidence = {'provider_snapshot': {**record.provider_snapshot, 'reported_model': final.get('provider_model')}} if provider is not None and status == 'completed' else {}
            from django.db import transaction
            if status == 'completed' and provider is None:
                from modelanvil.runners.inference import runtime_observation, runtime_provenance, runtime_signature
                runtime_evidence['observation'] = runtime_observation(session)
                if session.get('fallback'):
                    # A fallback receipt is CPU evidence; it cannot load-test the requested GPU device.
                    actual = session['fallback']['actual_device']
                    runtime_evidence.update(device=actual, requested_device=options['device'],
                        signature=runtime_signature(guard.format, actual), provenance=runtime_provenance(guard.format, actual))
                record.configuration['_runtime'] = runtime_evidence
            with transaction.atomic():
                changed = InferenceRequest.all_objects.filter(pk=record.pk, status='running').update(status=status,
                    completed_at=timezone.now(), usage=final.get('usage'), elapsed_seconds=final.get('elapsed_seconds'),
                    output_digest=hashlib.sha256(output.encode()).hexdigest() if output else '',
                    configuration=record.configuration, **provider_evidence)
                if changed:
                    inference_replay.finish(replay, completion_body(final) if status == 'completed' else None)
            if changed:
                from modelanvil.ops.inference_telemetry import record_completion
                record_completion(record, status, final, provider=provider is not None,
                                  device=(session.get('fallback') or {}).get('actual_device') or options.get('device'))
                if status == 'completed' and image_id is None:
                    from modelanvil.runners import traffic_capture
                    traffic_capture.record(request, project, model_ref=str(options['model']),
                        model_name=version.model.name if version is not None else record.provider_snapshot.get('name', ''),
                        messages=options['messages'], reply=output, usage=final.get('usage'), elapsed_seconds=final.get('elapsed_seconds'))
                if status == 'completed':
                    from modelanvil.runners import failure_inbox
                    failure_inbox.catch(request, project, record=record, messages=options['messages'], reply=output,
                                        finish_reason=final.get('finish_reason'))
                from modelanvil.runners import canary
                canary.observe(request, record=record, status=status, reply=output, finish_reason=final.get('finish_reason'))

        try:
            if provider is not None:
                parts = stack.enter_context(_external_inference().session(provider, options['messages'], max_tokens=options['max_tokens'],
                    temperature=options['temperature'], seed=options['seed'], prompt_format=options['prompt_format'], device=options['device']))
            else:
                session = stack.enter_context(local_session(version, tenant=tenant, project=project.pk, device=options['device'],
                    allow_cpu_fallback=True, keep_warm=True, **({'image_id': image_id} if image_id is not None else {})))
                measurement = session.setdefault('measurement', {})
                parts = generate(session, options['messages'], max_tokens=options['max_tokens'],
                                 temperature=options['temperature'], seed=options['seed'], prompt_format=options['prompt_format'])
            first = next(parts)
            assert_current()
        except Exception as exc:
            stack.close()
            record_finish('failed')
            message = str(exc) if isinstance(exc, ValueError) else 'Model could not load or generate; check runtime compatibility and memory.'
            raise serializers.ValidationError(message) from exc
        identifier, created = 'chatcmpl-' + record.request_id.hex, int(time.time())
        base = {'id': identifier, 'created': created, 'model': str(options['model'])}

        def events():
            nonlocal output
            from itertools import chain
            try:
                assert_current()
                yield 'data: ' + json.dumps({**base, 'object': 'chat.completion.chunk',
                    'choices': [{'index': 0, 'delta': {'role': 'assistant'}, 'finish_reason': None}]}) + '\n\n'
                for part in chain([first], parts):
                    assert_current()
                    output += part.get('text', '')
                    done = part.get('finish_reason')
                    chunk = {**base, 'object': 'chat.completion.chunk', 'choices': [{'index': 0,
                        'delta': {'content': part['text']} if 'text' in part else {}, 'finish_reason': done}]}
                    if done:
                        record_finish('completed', part)
                        chunk['modelanvil'] = completion_body(part)['modelanvil']
                    yield 'data: ' + json.dumps(chunk) + '\n\n'
                    if done and part['usage'] is not None and options.get('stream_options', {}).get('include_usage'):
                        assert_current()
                        yield 'data: ' + json.dumps({**base, 'object': 'chat.completion.chunk', 'choices': [], 'usage': part['usage']}) + '\n\n'
            except Exception:
                record_finish('failed')
                yield 'data: ' + json.dumps({'error': {'message': 'Generation failed; check the selected runtime, destination and access.', 'type': 'inference_error'}}) + '\n\n'
            finally:
                try:
                    parts.close()
                finally:
                    try:
                        record_finish('cancelled')
                    finally:
                        # Release admission before clients receive DONE.
                        stack.close()
            yield 'data: [DONE]\n\n'

        if options['stream']:
            def closed():
                try:
                    parts.close()
                finally:
                    record_finish('cancelled')
            response = StreamingHttpResponse(CompletionStream(events(), stack, closed), content_type='text/event-stream')
            response['Cache-Control'] = 'no-cache'
            response['X-Accel-Buffering'] = 'no'
            return inference_replay.headers(response, replay)
        try:
            from itertools import chain
            text, final = '', {}
            for part in chain([first], parts):
                assert_current()
                text += part.get('text', '')
                if 'finish_reason' in part:
                    final = part
            output = text
            record_finish('completed', final)
            return inference_replay.headers(Response(completion_body(final)), replay)
        except ValueError as exc:
            raise serializers.ValidationError('Model inputs or current access changed; output withheld.') from exc
        finally:
            parts.close()
            stack.close()
            record_finish('failed')
