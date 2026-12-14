"""AlignmentRun and ComputePrice API views and serializers."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import tempfile
import uuid
import zipfile

from django.http import FileResponse
from rest_framework import permissions, serializers, status, viewsets
from rest_framework.decorators import action
from rest_framework.response import Response

from modelanvil.api.views.registries import TenantScopedViewSet
from modelanvil.artifacts.models import Artifact
from modelanvil.core.models import record_audit
from modelanvil.core.tenancy import get_active_project, get_active_tenant
from modelanvil.identity.auth import TenantRBAC
from modelanvil.identity.models import Role, get_accessible_queryset
from modelanvil.runners.evidence import evidence
from modelanvil.runners.models import AlignmentRun


class PreferencePairSerializer(serializers.Serializer):
    source_group_id = serializers.CharField(max_length=128, required=False, trim_whitespace=False)
    prompt = serializers.CharField(max_length=62, trim_whitespace=False)
    chosen = serializers.CharField(max_length=62, trim_whitespace=False)
    rejected = serializers.CharField(max_length=62, trim_whitespace=False)

    def validate(self, pair):
        if any(not value.strip() for value in pair.values()):
            raise serializers.ValidationError('Prompt, responses and any source group ID must be nonempty.')
        if pair['chosen'] == pair['rejected']:
            raise serializers.ValidationError('Chosen and rejected responses must differ.')
        if len(pair['prompt']) + max(len(pair['chosen']), len(pair['rejected'])) > 62:
            raise serializers.ValidationError('Prompt plus response must fit the 62-character CPU context bound.')
        return pair


class PreferenceRegistrationSerializer(serializers.Serializer):
    name = serializers.CharField(max_length=200)
    samples = PreferencePairSerializer(many=True, min_length=1, max_length=32)
    labels_reviewed = serializers.BooleanField(default=False)

    def validate_samples(self, pairs):
        from modelanvil.runners.alignment.execution import validate_preference_pairs
        try:
            validate_preference_pairs(pairs)
        except ValueError as exc:
            raise serializers.ValidationError(str(exc)) from exc
        return pairs


class AlignmentRunSerializer(serializers.ModelSerializer):
    train_dataset_artifact = serializers.SlugRelatedField(
        slug_field='artifact_id', required=False, allow_null=True, queryset=Artifact.objects.all(),
    )
    held_out_dataset_artifact = serializers.SlugRelatedField(
        slug_field='artifact_id', required=False, allow_null=True, queryset=Artifact.objects.all(),
    )
    regression_dataset_artifact = serializers.SlugRelatedField(
        slug_field='artifact_id', required=False, allow_null=True, queryset=Artifact.objects.all(),
    )
    job_id = serializers.UUIDField(source='job.job_id', read_only=True, default=None)
    job_status = serializers.CharField(source='job.status', read_only=True, default=None)
    execution_capabilities = serializers.SerializerMethodField()
    execution_evidence = serializers.SerializerMethodField()

    def get_execution_capabilities(self, obj):
        from modelanvil.runners.alignment.execution import alignment_capabilities
        return alignment_capabilities(obj)

    def get_execution_evidence(self, obj):
        if obj.execution_pins:
            if obj.job_id:
                description = (
                    'Bounded pretrained CPU reward/RLOO/checked-answer RL stages with separate resource budgets and independent qualification gates.'
                    if obj.algorithm in ('reward_model', 'rloo', 'grpo')
                    else 'Bounded Apple GPU DPO on pinned preference bytes and model weights; independent qualification gates apply.'
                )
            else:
                description = 'Bounded CPU character alignment on pinned preference bytes and model weights; no hardware or production qualification.'
            result = evidence('integrated_execution' if obj.current_step else 'configuration_only', description)
            result['runtime_scope'] = obj.execution_pins.get('runtime')
            return result
        if obj.current_step or obj.status in (AlignmentRun.Status.COMPLETED, AlignmentRun.Status.RUNNING):
            return evidence('simulation', 'Legacy alignment fixture metrics; no verified preference weight training.')
        return evidence('configuration_only', 'Saved alignment plan; no preference weight training has executed.')

    def validate(self, attrs):
        if self.instance and (
            self.instance.job_id
            or self.instance.status != AlignmentRun.Status.PENDING
            or self.instance.started_at
            or self.instance.current_step
        ):
            raise serializers.ValidationError('Started alignment plans are immutable; create a new run.')
        algo = attrs.get("algorithm", getattr(self.instance, "algorithm", None))
        if algo == 'grpo':
            unknown = set(self.initial_data) - set(self.fields)
            if unknown:
                raise serializers.ValidationError({'grpo_options': 'Unsupported GRPO options: ' + ', '.join(sorted(unknown))})
        total_steps = attrs.get("total_steps", getattr(self.instance, "total_steps", 100))
        if total_steps <= 0:
            raise serializers.ValidationError({"total_steps": "Total steps must be greater than 0."})

        hyp = attrs.get("hyperparameters", getattr(self.instance, "hyperparameters", {}))
        if not isinstance(hyp, dict):
            raise serializers.ValidationError({"hyperparameters": "Hyperparameters must be a JSON object."})

        train = attrs.get('train_dataset_artifact', getattr(self.instance, 'train_dataset_artifact', None))
        held = attrs.get('held_out_dataset_artifact', getattr(self.instance, 'held_out_dataset_artifact', None))
        if train or held:
            if not train or not held:
                raise serializers.ValidationError({'preference_artifacts': 'Pin both training and held-out preference artifacts.'})
            fields = {
                field: attrs.get(field, getattr(self.instance, field, None))
                for field in (
                    'algorithm', 'policy_model_version', 'reference_model_version', 'reward_model_version',
                    'train_dataset_artifact', 'held_out_dataset_artifact', 'regression_dataset_artifact', 'worker_pool',
                )
            }
            requested_project = attrs.get('project', getattr(self.instance, 'project', None))
            fields.update(
                tenant_id=get_active_tenant(),
                project_id=get_active_project() or getattr(requested_project, 'pk', None),
                total_steps=total_steps,
                hyperparameters=hyp,
                verifier_spec=attrs.get('verifier_spec', getattr(self.instance, 'verifier_spec', {})),
            )
            from modelanvil.runners.alignment.execution import validate_alignment_inputs
            try:
                prepared = validate_alignment_inputs(AlignmentRun(**fields))
            except ValueError as exc:
                raise serializers.ValidationError({'alignment_inputs': str(exc)}) from exc
            attrs['dataset_manifest_digest'] = prepared['pins']['dataset_manifest_digest']
            attrs['held_out_validation_digest'] = prepared['pins']['held_out_validation_digest']

        data_dig = attrs.get("dataset_manifest_digest", getattr(self.instance, "dataset_manifest_digest", ""))
        held_dig = attrs.get("held_out_validation_digest", getattr(self.instance, "held_out_validation_digest", ""))

        if not data_dig or len(data_dig) != 64 or not all(c in "0123456789abcdef" for c in data_dig):
            raise serializers.ValidationError({"dataset_manifest_digest": "Must be 64 lowercase hex characters."})
        if not held_dig or len(held_dig) != 64 or not all(c in "0123456789abcdef" for c in held_dig):
            raise serializers.ValidationError({"held_out_validation_digest": "Must be 64 lowercase hex characters."})
        if data_dig == held_dig:
            raise serializers.ValidationError({"held_out_validation_digest": "Held-out validation dataset cannot match training dataset."})

        if algo == "dpo":
            ref_model = attrs.get("reference_model_version", getattr(self.instance, "reference_model_version", None))
            if not ref_model:
                raise serializers.ValidationError({"reference_model_version": "DPO requires a pinned reference model version."})
        elif algo in ("ppo_rlhf", "rloo"):
            reward_model = attrs.get("reward_model_version", getattr(self.instance, "reward_model_version", None))
            if not reward_model:
                raise serializers.ValidationError({"reward_model_version": "Learned-reward RLHF requires a pinned trained reward model version."})
        elif algo == "verifier_rl":
            verifier_spec = attrs.get("verifier_spec", getattr(self.instance, "verifier_spec", {}))
            if not verifier_spec:
                raise serializers.ValidationError({"verifier_spec": "Verifier RL requires a non-empty verifier specification."})

        policy_model = attrs.get("policy_model_version", getattr(self.instance, "policy_model_version", None))
        tenant_id = get_active_tenant()
        if policy_model and tenant_id and str(policy_model.tenant_id) != str(tenant_id):
            raise serializers.ValidationError({"policy_model_version": "Policy model version must belong to the active tenant."})

        return attrs

    class Meta:
        model = AlignmentRun
        fields = (
            "execution_evidence", "execution_capabilities",
            "run_id", "project", "algorithm", "status",
            "policy_model_version", "reference_model_version", "reward_model_version",
            "train_dataset_artifact", "held_out_dataset_artifact", "execution_pins", "resource_reservation_id",
            "regression_dataset_artifact", "worker_pool", "job_id", "job_status",
            "verifier_spec", "dataset_manifest_digest", "held_out_validation_digest",
            "hyperparameters", "current_step", "total_steps", "latest_metrics",
            "metrics_history", "rollouts_log", "output_model_version", "stop_reason",
            "created_at", "updated_at", "started_at", "completed_at",
        )
        read_only_fields = (
            "run_id", "current_step", "status", "latest_metrics",
            "execution_pins", "resource_reservation_id", "stop_reason",
            "job_id", "job_status",
            "metrics_history", "rollouts_log", "output_model_version",
            "created_at", "updated_at", "started_at", "completed_at",
        )


class AlignmentRunViewSet(TenantScopedViewSet):
    queryset = AlignmentRun.objects.all()
    serializer_class = AlignmentRunSerializer
    lookup_field = 'run_id'

    def get_object(self):
        # Preserve older numeric detail URLs while durable links use run UUIDs.
        lookup = self.kwargs.get(self.lookup_field)
        if lookup and str(lookup).isdigit():
            from django.shortcuts import get_object_or_404
            obj = get_object_or_404(self.filter_queryset(self.get_queryset()), pk=lookup)
            self.check_object_permissions(self.request, obj)
            return obj
        return super().get_object()

    @action(detail=True, methods=['post'])
    def execute(self, request, run_id=None):
        from modelanvil.runners.alignment.execution import execute_alignment
        try:
            run = execute_alignment(self.get_object())
        except ValueError as exc:
            raise serializers.ValidationError({'execution': str(exc)}) from exc
        self._audit_execution(request, 'alignment.execute', run)
        return Response(self.get_serializer(run).data)

    @action(detail=True, methods=['post'])
    def resume(self, request, run_id=None):
        from modelanvil.runners.alignment.execution import execute_alignment
        try:
            run = execute_alignment(self.get_object(), resume=True)
        except ValueError as exc:
            raise serializers.ValidationError({'recovery': str(exc)}) from exc
        self._audit_execution(request, 'alignment.resume', run)
        return Response(self.get_serializer(run).data)

    @action(detail=True, methods=['post'])
    def cancel(self, request, run_id=None):
        from modelanvil.runners.alignment.execution import cancel_alignment
        try:
            run = cancel_alignment(self.get_object())
        except ValueError as exc:
            raise serializers.ValidationError({'cancellation': str(exc)}) from exc
        self._audit_execution(request, 'alignment.cancel', run)
        return Response(self.get_serializer(run).data)

    @staticmethod
    def _audit_execution(request, action_name, run):
        record_audit(
            action_name, 'alignment_run', run.run_id,
            actor_id=request.modelanvil_actor_id, actor_kind=request.modelanvil_actor_kind,
            input_snapshot={
                'status': run.status, 'algorithm': run.algorithm, 'current_step': run.current_step,
                'checkpoint_count': run.checkpoints.count(), 'runtime': run.execution_pins.get('runtime'),
                'build_digest': run.execution_pins.get('build_digest'),
                'dataset_manifest_digest': run.dataset_manifest_digest,
                'held_out_validation_digest': run.held_out_validation_digest,
                'output_model_version_id': str(run.output_model_version.model_version_id) if run.output_model_version_id else None,
            },
        )

    def perform_destroy(self, instance):
        if instance.job_id or instance.status != AlignmentRun.Status.PENDING or instance.started_at or instance.current_step:
            raise serializers.ValidationError('Started alignment plans and execution results are immutable.')
        return super().perform_destroy(instance)

    @action(detail=True, methods=['get'])
    def download(self, request, run_id=None):
        from modelanvil.runners.alignment import hf_rlhf, mps_dpo
        from modelanvil.runners.inference import snapshot
        from modelanvil.runners.training import hf_runtime
        run = self.get_object()
        if not run.job_id or run.status != 'completed' or not run.output_model_version_id:
            raise serializers.ValidationError('Complete a pretrained worker alignment run before downloading its weights.')
        stream = None
        try:
            module = hf_rlhf if run.algorithm in ('reward_model', 'rloo', 'grpo') else mps_dpo
            if module is mps_dpo:
                snapshot(run.output_model_version, run.tenant_id, run.project_id)
            bundle = module.candidate_bundle(run.output_model_version, run.tenant_id, run.project_id)
            names = ('reward_head.safetensors',) if run.algorithm == 'reward_model' else ('adapter_model.safetensors', 'adapter_config.json')
            staging = hf_rlhf.stage_files if module == hf_rlhf else hf_runtime.staged_files
            stream = tempfile.SpooledTemporaryFile(max_size=8 * 1024**2)
            with staging({name: bundle['files'][name] for name in names}, run.tenant_id, run.project_id) as directory:
                with zipfile.ZipFile(stream, 'w', compression=zipfile.ZIP_STORED) as archive:
                    for name in names:
                        archive.write(directory / name, name)
                    if run.algorithm == 'reward_model':
                        archive.writestr('reward_config.json', json.dumps(bundle['reward_config'], sort_keys=True))
                    archive.write(Path(hf_runtime.__file__).parent / 'assets/Apache-2.0.txt', 'LICENSE.txt')
                    archive.writestr('provenance.json', json.dumps({
                        **bundle,
                        'independent_evaluation': run.latest_metrics.get('independent_evaluation'),
                        'archive_scope': 'Learned head or adapter only; acquire the exact pinned base revision separately.',
                    }, sort_keys=True))
            stream.seek(0)
        except (ValueError, OSError) as exc:
            if stream is not None:
                stream.close()
            raise serializers.ValidationError({'download': str(exc)}) from exc
        return FileResponse(stream, as_attachment=True, filename=f'{run.algorithm}-{run.run_id}-weights.zip', content_type='application/zip')

    @action(detail=False, methods=['get'], url_path='preference-artifacts')
    def preference_artifacts(self, request):
        artifacts = get_accessible_queryset(Artifact).filter(
            state=Artifact.State.COMMITTED, metadata__kind='alignment_preferences',
        ).order_by('-created_at', '-id')
        page = self.paginate_queryset(artifacts)
        return self.get_paginated_response([self._preference_summary(artifact) for artifact in page])

    @staticmethod
    def _preference_summary(artifact):
        return {
            'artifact_id': str(artifact.artifact_id),
            'name': artifact.metadata.get('name', 'Preference pairs'),
            'sha256': artifact.sha256,
            'byte_size': artifact.byte_size,
            'row_count': artifact.metadata.get('row_count'),
            'state': artifact.state,
        }

    @action(detail=False, methods=['post'], url_path='register-preferences')
    def register_preferences(self, request):
        from modelanvil.artifacts.storage import artifact_storage_backend, upload_staged_artifact
        serializer = PreferenceRegistrationSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        data = serializer.validated_data
        review = {
            'method': 'owner_attestation',
            'labels_reviewed': data['labels_reviewed'],
            'actor_id': str(request.modelanvil_actor_id),
            'actor_kind': request.modelanvil_actor_kind,
        }
        payload = json.dumps(
            {'schema_version': 'modelanvil.preference-pairs.v1', 'pairs': data['samples'], 'review': review},
            sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False,
        ).encode('utf-8')
        artifact = Artifact.all_objects.create(
            tenant_id=get_active_tenant(), project_id=get_active_project(),
            storage_location_id='local', object_key=f'alignment/preferences/{uuid.uuid4()}.json',
            sha256=hashlib.sha256(payload).hexdigest(), byte_size=len(payload), media_type='application/json',
            metadata={'kind': 'alignment_preferences', 'name': data['name'], 'row_count': len(data['samples'])},
        )
        try:
            upload_staged_artifact(artifact, io.BytesIO(payload), backend=artifact_storage_backend())
        except (OSError, ValueError) as exc:
            raise serializers.ValidationError({'artifact': 'Preference bytes could not be committed.'}) from exc
        artifact.refresh_from_db()
        record_audit(
            'preferences.register', 'artifact', artifact.artifact_id,
            actor_id=request.modelanvil_actor_id, actor_kind=request.modelanvil_actor_kind,
            input_snapshot={
                'sha256': artifact.sha256, 'byte_size': artifact.byte_size,
                'row_count': len(data['samples']), 'state': artifact.state,
            },
        )
        return Response(self._preference_summary(artifact), status=status.HTTP_201_CREATED)

    def get_queryset(self):
        qs = super().get_queryset()
        project_id = self.request.query_params.get("project")
        if project_id:
            qs = qs.filter(project_id=serializers.UUIDField().run_validation(project_id))
        return qs


class ComputePriceViewSet(viewsets.ViewSet):
    """Hourly compute price per worker pool, used to cost training runs (append-only history)."""
    permission_classes = (permissions.IsAuthenticated, TenantRBAC)
    required_role = Role.VIEWER

    def initial(self, request, *args, **kwargs):
        self.required_role = Role.VIEWER if request.method in ('GET', 'HEAD', 'OPTIONS') else Role.MANAGER
        return super().initial(request, *args, **kwargs)

    def list(self, request):
        from modelanvil.jobs.models import WorkerPool
        from modelanvil.runners.training.economics import current_price, price_json
        tenant = get_active_tenant()
        pools = WorkerPool.all_objects.filter(tenant_id=tenant).order_by('name')
        return Response({
            'results': [
                {'pool': pool.pk, 'pool_name': pool.name, 'price': price_json(current_price(tenant, pool.pk))}
                for pool in pools
            ]
        })

    def create(self, request):
        from modelanvil.jobs.models import WorkerPool
        from modelanvil.runners.training.economics import price_json, set_price
        data = request.data if isinstance(request.data, dict) else {}
        unknown = set(data) - {'pool', 'price_per_hour', 'currency'}
        if unknown:
            raise serializers.ValidationError('Unsupported price fields: ' + ', '.join(sorted(unknown)))
        tenant = get_active_tenant()
        pool = WorkerPool.all_objects.filter(
            tenant_id=tenant, pk=data.get('pool') if isinstance(data.get('pool'), int) else None,
        ).first()
        if pool is None:
            raise serializers.ValidationError({'pool': 'Choose a worker pool in this workspace.'})
        try:
            rate = set_price(
                tenant=tenant, pool_id=pool.pk, price=data.get('price_per_hour'),
                currency=data.get('currency', 'USD'), actor=request.user.pk,
            )
        except ValueError as exc:
            raise serializers.ValidationError(str(exc)) from None
        record_audit(
            'compute_price.set', 'worker_pool', pool.pk,
            input_snapshot={'price_per_hour': str(rate.unit_price), 'currency': rate.currency},
        )
        return Response({'pool': pool.pk, 'pool_name': pool.name, 'price': price_json(rate)}, status=201)
