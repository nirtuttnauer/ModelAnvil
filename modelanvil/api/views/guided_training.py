"""The guided browser path selects verified local training resources automatically."""
from functools import lru_cache

from django.conf import settings
from django.utils import timezone
from rest_framework import permissions, serializers
from rest_framework.exceptions import PermissionDenied
from rest_framework.response import Response
from rest_framework.views import APIView

from modelanvil.core.models import AuditEvent, record_audit
from modelanvil.core.tenancy import get_active_project, get_active_tenant
from modelanvil.identity.auth import TenantRBAC
from modelanvil.identity.models import Role, Project, Tenant, key_project_restriction, role_at_least
from modelanvil.runners.models import LocalTrainingHost
from modelanvil.runners.training import hf_runtime
from modelanvil.runners.training.managed import STARTER_MESSAGES, host_status, prepare_resources, verified_model_directory, recommended_source


def may_allow_starter_model(request):
    """A download to this computer is for the person who owns it: the owner in the desktop app or on an installation with one
    workspace, never one workspace's owner on a shared server. That server's operator sets MODELANVIL_PUBLIC_MODEL_DOWNLOADS."""
    return (role_at_least(getattr(request, 'modelanvil_role', None), Role.OWNER) and key_project_restriction(request) is None
            and (settings.MODELANVIL_DESKTOP or Tenant.objects.count() <= 1))


class StarterModel(APIView):
    """The owner's yes to downloading the starter model. The training service waits for it and then downloads that one model."""
    permission_classes = [permissions.IsAuthenticated, TenantRBAC]
    required_role = Role.OWNER

    def post(self, request):
        if not may_allow_starter_model(request):
            raise PermissionDenied('Only the owner of this installation can allow this download. On a shared server, its operator starts ModelAnvil with MODELANVIL_PUBLIC_MODEL_DOWNLOADS=1.')
        starter = host_status().get('starter_model')
        if starter is None:
            raise serializers.ValidationError('The training service is not waiting for a model. Refresh this page.')
        if starter['state'] in ('offline', 'blocked'):
            raise serializers.ValidationError(STARTER_MESSAGES[starter['state']])
        if LocalTrainingHost.objects.filter(name='local', starter_model_allowed_at__isnull=True).update(starter_model_allowed_at=timezone.now()):
            record_audit(AuditEvent.Action.UPDATE, 'starter_model', input_snapshot={'allowed': True, 'repo_id': starter['repo_id'], 'bytes': starter['bytes']})
        return Response({**starter, 'state': 'downloading', 'can_allow': True}, status=202)


class GuidedOptions(APIView):
    permission_classes = [permissions.IsAuthenticated]

    def get(self, request):
        from modelanvil.runners.capabilities import training_memory_requirements
        compute = host_status()
        if 'starter_model' in compute:
            compute['starter_model']['can_allow'] = may_allow_starter_model(request)
        source = recommended_source(); large = source == hf_runtime.LARGE_GUIDED_SOURCE
        return Response({'compute': compute, 'model': {'id': source['repo_id'].split('/')[-1].lower(), 'name': source['repo_id'].split('/')[-1].replace('-Instruct', ' Instruct'),
            'description': 'An instruction model selected for this computer. Training adds a light layer that adapts its answers, and the model itself stays as it is.' if large else 'A small model that already follows instructions. Training adapts its answers to your examples.',
            'parameters': 1700000000 if large else 135000000,
            'license': source['license'], 'source': source,
            'max_examples': hf_runtime.LIMITS['rows'], 'max_tokens': hf_runtime.LIMITS['sequence_tokens'],
            'memory_requirements': {'weights_bytes': None, 'training': training_memory_requirements(hf_runtime.RUNTIME_ID, source)}},
            'default_epochs': 3, 'small_adapter_epochs': 6, 'max_steps': 3000})


class GuidedSetup(APIView):
    permission_classes = [permissions.IsAuthenticated, TenantRBAC]
    required_role = Role.ENGINEER

    def post(self, request):
        selected = recommended_source()['repo_id'].split('/')[-1].lower()
        if request.data.get('model', selected) not in (selected, 'smollm2-135m' if selected == 'smollm2-135m-instruct' else selected):
            raise serializers.ValidationError('Refresh the recommended model for this computer, then choose it again.')
        project = get_active_project()
        if not project or not Project.all_objects.filter(pk=project, tenant_id=get_active_tenant()).exists():
            raise serializers.ValidationError('Select a project before preparing your model.')
        try:
            return Response({'inputs': prepare_resources(get_active_tenant(), project, allow_new_allowance=role_at_least(getattr(request, 'modelanvil_role', None), Role.ADMIN))})
        except ValueError as exc:
            raise serializers.ValidationError(str(exc)) from None


@lru_cache(maxsize=2)
def local_tokenizer(directory, build):
    return hf_runtime._tokenizer(directory)


def preview_training(raw, source_mapping=None):
    from modelanvil.data.publication import prepare_source, DatasetPreparationError
    from modelanvil.data.training_import import tokenize_blocks
    prepared, _ = prepare_source(raw, source_format='training', source_mapping=source_mapping, dedup={'exact': True, 'near': False})
    directory = verified_model_directory()
    tokenizer = local_tokenizer(str(directory), hf_runtime.CONTRACT_DIGEST)
    objectives = set()
    for number, row in enumerate(prepared['rows'], 1):
        try:
            _, tokens, labels = tokenize_blocks(row['blocks'], tokenizer)
            if not 2 <= len(tokens) <= hf_runtime.LIMITS['sequence_tokens']:
                raise ValueError(f'This example contains {len(tokens)} tokens; shorten it to 2–128 tokens. Nothing was truncated.')
        except ValueError as exc:
            raise DatasetPreparationError(f'Example {number}: {exc}') from None
        objectives.add('assistant responses' if labels != tokens else 'all text tokens')
    return {'row_count': prepared['row_count'], 'source_group_count': prepared['source_group_count'],
            'split_counts': {k: len(v) for k, v in prepared['split_manifest'].items()},
            'examples': [r['blocks'] for r in prepared['rows'][:3]], 'objectives': sorted(objectives),
            'sample_rows': [{**row, 'assigned_split': next((split for split, ids in prepared['split_manifest'].items() if row['sample_id'] in ids), None)} for row in prepared['rows'][:5]],
            'recipe_digest': prepared['recipe_digest'], 'dropped_count': len(prepared.get('dropped', [])),
            'warnings': [] if prepared['source_group_count'] >= 3 else
                        ['Fewer than three independent groups: all examples stay in training. Add more examples for held-out validation and testing.']}


class GuidedPreview(APIView):
    permission_classes = [permissions.IsAuthenticated, TenantRBAC]
    required_role = Role.ENGINEER

    def post(self, request):
        from modelanvil.data.publication import MAX_INPUT_BYTES
        file = request.data.get('file')
        if file is None or not hasattr(file, 'read') or not 0 < file.size <= MAX_INPUT_BYTES:
            raise serializers.ValidationError('Choose a nonempty JSONL, JSON or CSV file of at most 16 MiB.')
        try:
            import json
            mapping = request.data.get('source_mapping')
            if isinstance(mapping, str):
                mapping = json.loads(mapping)
            return Response(preview_training(file.read(MAX_INPUT_BYTES + 1), mapping))
        except ValueError as exc:
            raise serializers.ValidationError(str(exc)) from None


class GuidedSourceInspect(APIView):
    permission_classes = [permissions.IsAuthenticated, TenantRBAC]
    required_role = Role.ENGINEER

    def post(self, request):
        from modelanvil.data.publication import MAX_INPUT_BYTES
        from modelanvil.data.training_import import inspect_training_source
        file = request.data.get('file')
        if file is None or not hasattr(file, 'read') or not 0 < file.size <= MAX_INPUT_BYTES:
            raise serializers.ValidationError('Choose a nonempty JSONL, JSON or CSV file of at most 16 MiB.')
        try:
            import json
            mapping = request.data.get('source_mapping')
            if isinstance(mapping, str):
                mapping = json.loads(mapping)
            return Response(inspect_training_source(file.read(MAX_INPUT_BYTES + 1), mapping))
        except ValueError as exc:
            raise serializers.ValidationError(str(exc)) from None


class GuidedSourceDropRows(APIView):
    """Remove the rows a dataset health fix names and return the cleaned file to re-upload."""
    permission_classes = [permissions.IsAuthenticated, TenantRBAC]
    required_role = Role.ENGINEER

    def post(self, request):
        import json
        from modelanvil.data.publication import MAX_INPUT_BYTES
        from modelanvil.data.training_import import drop_source_rows
        file = request.data.get('file')
        if file is None or not hasattr(file, 'read') or not 0 < file.size <= MAX_INPUT_BYTES:
            raise serializers.ValidationError('Choose a nonempty JSONL, JSON or CSV file of at most 16 MiB.')
        try:
            rows = request.data.get('rows')
            rows = json.loads(rows) if isinstance(rows, str) else rows
            content, media_type = drop_source_rows(file.read(MAX_INPUT_BYTES + 1), rows)
        except ValueError as exc:
            raise serializers.ValidationError(str(exc)) from None
        return Response({'content': content, 'media_type': media_type, 'removed': len(set(rows))})
