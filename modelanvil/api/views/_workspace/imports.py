"""Model discovery and immutable import endpoints."""
from django.db import IntegrityError
from rest_framework import serializers
from rest_framework.decorators import action
from rest_framework.response import Response

from modelanvil.api.views._workspace.common import selected_project
from modelanvil.api.views.registries import TenantScopedViewSet
from modelanvil.core.models import record_audit
from modelanvil.core.tenancy import get_active_tenant
from modelanvil.jobs.models import WorkerPool
from modelanvil.runners import model_catalog
from modelanvil.runners.models import ModelImport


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
        fields = [
            'import_id', 'name', 'repo_id', 'revision', 'format', 'license_expression',
            'files', 'acquired_files', 'progress', 'job_id', 'job_status', 'candidate_id', 'status', 'created_at',
        ]
        read_only_fields = fields


class ModelImportViewSet(TenantScopedViewSet):
    queryset = ModelImport.objects.select_related('job', 'candidate')
    serializer_class = ImportSerializer
    lookup_field = 'import_id'
    http_method_names = ['get', 'post', 'head', 'options']

    def _change(self, request, action_name):
        from modelanvil.runners.import_recovery import change_import
        try:
            item = change_import(self.get_object(), action_name)
        except ValueError as exc:
            raise serializers.ValidationError(str(exc)) from exc
        record_audit(
            f'model_import.{action_name}', 'model_import', item.import_id,
            actor_id=request.modelanvil_actor_id, actor_kind=request.modelanvil_actor_kind,
            input_snapshot={
                'job_id': str(item.job.job_id),
                'job_status': item.job.status,
                'verified_files': len(item.acquired_files),
            },
        )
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
        project = selected_project()
        result = model_catalog.clear_partial_downloads(get_active_tenant(), project.pk)
        record_audit(
            'model_import.clear_partials', 'project', project.pk,
            actor_id=request.modelanvil_actor_id, actor_kind=request.modelanvil_actor_kind,
            input_snapshot=result,
        )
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
            plan = model_catalog.inspect_model(
                request.data.get('repo_id'), request.data.get('revision'),
                get_active_tenant(), project.pk,
                format=request.data.get('format', 'safetensors'), filename=request.data.get('filename'),
            )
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
        form = ImportInput(data=request.data)
        form.is_valid(raise_exception=True)
        data = form.validated_data
        try:
            if 'files' in data:
                item = model_catalog.import_local(
                    data['files'], tenant=get_active_tenant(), project=project,
                    name=data['name'], license_expression=data['accepted_license'],
                    idempotency_key=data['idempotency_key'], format=data.get('format'),
                )
            else:
                pool = WorkerPool.all_objects.filter(pk=data.get('pool'), tenant_id=get_active_tenant()).first()
                if pool is None:
                    raise ValueError('Select a model-import worker pool.')
                # Reinspect immutable upstream metadata; clients cannot edit the download plan.
                plan = model_catalog.inspect_model(
                    data.get('repo_id'), data.get('revision'), get_active_tenant(), project.pk,
                    format=data.get('format', 'safetensors'), filename=data.get('filename'),
                )
                item = model_catalog.launch_import(
                    plan, tenant=get_active_tenant(), project=project, pool=pool,
                    name=data['name'], idempotency_key=data['idempotency_key'],
                    accepted_license=data['accepted_license'],
                )
            return Response(ImportSerializer(item).data, status=201)
        except (ValueError, OSError) as exc:
            raise serializers.ValidationError(str(exc)) from exc
        except IntegrityError:
            raise serializers.ValidationError('A model with this name or import key already exists.') from None
