"""Serializers and checkpoint views for TrainingRuns."""
from __future__ import annotations

from rest_framework import permissions, serializers, viewsets

from modelanvil.core.tenancy import get_active_tenant
from modelanvil.identity.auth import TenantRBAC
from modelanvil.identity.models import Role, get_accessible_queryset
from modelanvil.runners.evidence import training_evidence
from modelanvil.runners.models import (
    RunnerManifest,
    TrainingCheckpoint,
    TrainingRun,
    validate_model_tokenizer_compatibility,
)


def training_export_options(run):
    if run.status != TrainingRun.Status.COMPLETED:
        return []
    from modelanvil.runners.training import (
        audio_runtime,
        cpu_hf_runtime,
        cpu_vlm_runtime,
        hf_runtime,
        mlx_runtime,
        vlm_runtime,
    )
    from modelanvil.runners.training.registry import is_worker_run, runtime_for_run
    module = runtime_for_run(run)
    transformer = is_worker_run(run) and module in (
        hf_runtime, mlx_runtime, cpu_hf_runtime, vlm_runtime, cpu_vlm_runtime, audio_runtime,
    )
    options = []
    if transformer:
        options.append({
            'format': 'native',
            'label': 'MLX snapshot (ZIP)' if module is mlx_runtime else 'Safetensors snapshot (ZIP)',
            'extension': 'zip',
            'description': 'Includes model weights, tokenizer files and provenance. Adapter runs include the base and separate adapters; weights are not merged or converted.',
        })
        if module in (hf_runtime, cpu_hf_runtime) and run.recipe_type == TrainingRun.RecipeType.LORA_ADAPTER:
            options.append({
                'format': 'adapter',
                'label': 'LoRA adapter only (ZIP)',
                'extension': 'zip',
                'description': 'Includes adapter weights, adapter configuration and base provenance. Requires the exact base model recorded in the provenance.',
            })
    if module is cpu_hf_runtime:
        from modelanvil.runners.training.cpu_exports import FORMATS, GGUF_LEVELS, export_records
        prepared = {v['cpu_export']['format'] for v in export_records(run).values_list('metadata', flat=True)}
        options.extend(
            {
                'format': name,
                'label': label,
                'extension': 'zip',
                'description': (
                    ((GGUF_LEVELS[name]['summary'] + ' ') if name in GGUF_LEVELS else '')
                    + 'Prepared immutable CPU export with verified files and load receipt. Quality and release qualification remain separate.'
                ),
            }
            for name, label in FORMATS.items() if name in prepared
        )
    options.append({
        'format': 'json',
        'label': 'Snapshot manifest (JSON)' if transformer else 'Reference bundle (JSON)',
        'extension': 'json',
        'description': (
            'Artifact references and provenance only; model weights are downloaded with the ZIP options.'
            if transformer
            else 'Includes embedded reference weights, tokenizer configuration and provenance for the ModelAnvil reference runtime.'
        ),
    })
    if not is_worker_run(run):
        options[-1].update(
            method='POST',
            description='Synthetic reference bundle. Export registers a fixture candidate; it does not establish model quality.',
        )
    return options


def latest_attempt(job):
    """Newest attempt by start time, then pk; reads prefetched attempts when present."""
    cached = getattr(job, '_prefetched_objects_cache', {}).get('attempts')
    if cached is None:
        return job.attempts.order_by('-started_at', '-pk').first()
    return max(cached, key=lambda item: (item.started_at, item.pk), default=None)


class TrainingCheckpointSerializer(serializers.ModelSerializer):
    weights_manifest = serializers.SerializerMethodField()

    def get_weights_manifest(self, obj):
        state = obj.weights_manifest or {}
        # Polling should carry tensor summaries, not every inline weight payload.
        weights = state.get('weights', state)
        return {key: value for key, value in weights.items() if key != 'data_b64'}

    class Meta:
        model = TrainingCheckpoint
        fields = (
            "checkpoint_id", "training_run", "step", "state_digest",
            "weights_manifest", "metrics", "is_valid", "created_at",
        )
        read_only_fields = ("checkpoint_id", "created_at")


class TrainingRunSerializer(serializers.ModelSerializer):
    guided_evaluation = serializers.SerializerMethodField()

    def get_guided_evaluation(self, obj):
        from modelanvil.runners.training.hf_runtime import LARGE_GUIDED_SOURCE
        eligible = (
            obj.status == 'completed'
            and bool(obj.output_model_version_id)
            and obj.recipe_type == 'lora_adapter'
            and obj.hardware_config.get('pins', {}).get('source') == LARGE_GUIDED_SOURCE
        )
        return {
            'eligible': eligible,
            'reason': (
                'Evaluate the selected Apple adapter checkpoint against its exact base.'
                if eligible
                else 'Guided classification evaluation requires a completed SmolLM2-1.7B Apple adapter run. Other models use advanced evaluation.'
            ),
        }

    recovery_parent = serializers.SlugRelatedField(slug_field='run_id', read_only=True)
    recovery_checkpoint = serializers.SlugRelatedField(slug_field='checkpoint_id', read_only=True)
    job = serializers.UUIDField(source='job.job_id', read_only=True, allow_null=True)
    execution_evidence = serializers.SerializerMethodField()
    output_model_version_uuid = serializers.UUIDField(source='output_model_version.model_version_id', read_only=True, allow_null=True)
    progress_step = serializers.SerializerMethodField()
    export_options = serializers.SerializerMethodField()
    quality_summary = serializers.SerializerMethodField()
    outcome = serializers.SerializerMethodField()
    execution_mode = serializers.ChoiceField(choices=['worker', 'simulation'], default='worker', write_only=True)
    runner_manifest = serializers.PrimaryKeyRelatedField(queryset=RunnerManifest.objects.all(), required=False, write_only=True)
    runtime = serializers.JSONField(source='hardware_config', read_only=True)
    purpose = serializers.ChoiceField(choices=['experiment', 'pilot'], default='experiment', write_only=True)
    preflight_token = serializers.CharField(write_only=True, required=False, max_length=2048)
    setup_check = serializers.BooleanField(write_only=True, required=False, default=False)
    economics = serializers.SerializerMethodField()
    checkpoints = TrainingCheckpointSerializer(many=True, read_only=True)
    budget_policy_id = serializers.UUIDField(write_only=True, required=False, allow_null=True)
    estimated_amount = serializers.DecimalField(max_digits=12, decimal_places=4, write_only=True, required=False, allow_null=True)

    def get_execution_evidence(self, obj):
        return training_evidence(obj)

    def get_progress_step(self, obj):
        attempt = latest_attempt(obj.job) if obj.job_id else None
        return max(obj.current_step, min(obj.total_steps, int(attempt.progress * obj.total_steps))) if attempt else obj.current_step

    def get_export_options(self, obj):
        return training_export_options(obj)

    def get_economics(self, obj):
        from modelanvil.runners.training.economics import run_economics
        return run_economics(obj)

    def get_outcome(self, obj):
        from modelanvil.runners.training.run_report import outcome
        return outcome(obj)

    def get_quality_summary(self, obj):
        if not obj.output_model_version_id:
            return None
        selected = obj.output_model_version.metadata.get('selected_checkpoint_step', obj.total_steps)
        # Read the prefetched checkpoints; a filter() here costs a query per listed run.
        checkpoint = next((item for item in obj.checkpoints.all() if item.step == selected), None)
        metrics = checkpoint.metrics if checkpoint else {}
        return {
            'selected_step': selected,
            'baseline_loss': metrics.get('validation_loss_before_training'),
            'validation_loss': metrics.get('validation_loss'),
            'validation_examples': metrics.get('validation_samples', 0),
        }

    def validate(self, attrs):
        self.validate_gpu_options(attrs)
        from modelanvil.runners.training.registry import is_worker_run
        if self.instance and is_worker_run(self.instance):
            raise serializers.ValidationError('Dispatched training configuration is immutable; launch a new run.')
        recipe = attrs.get("recipe_type", getattr(self.instance, "recipe_type", None))
        if recipe == TrainingRun.RecipeType.QLORA_ADAPTER and attrs.get("execution_mode", "worker") != "worker":
            raise serializers.ValidationError({"execution_mode": "QLoRA requires the native Metal worker; no simulation profile is provided."})
        base_model = attrs.get("base_model_version", getattr(self.instance, "base_model_version", None))
        tokenizer = attrs.get("tokenizer_version", getattr(self.instance, "tokenizer_version", None))
        dataset_rev = attrs.get("dataset_revision", getattr(self.instance, "dataset_revision", None))

        if recipe != TrainingRun.RecipeType.SCRATCH_PRETRAINING:
            if not base_model:
                raise serializers.ValidationError({"base_model_version": f"Recipe '{recipe}' requires a registered base model version."})
            if tokenizer:
                validate_model_tokenizer_compatibility(base_model, tokenizer)

        if dataset_rev:
            from modelanvil.artifacts.models import DatasetRevision
            if dataset_rev.state != DatasetRevision.State.PUBLISHED:
                raise serializers.ValidationError({"dataset_revision": "Dataset revision must be in 'published' state before training dispatch."})
            if not dataset_rev.manifest_digest or len(dataset_rev.manifest_digest) != 64:
                raise serializers.ValidationError({"dataset_revision": "Dataset revision must have a valid 64-character manifest digest."})
            attrs["dataset_manifest_digest"] = dataset_rev.manifest_digest

        pool = attrs.get("pool")
        if pool and getattr(pool, "status", "active") != "active":
            raise serializers.ValidationError({"pool": "Selected worker pool is inactive."})

        return attrs

    def validate_gpu_options(self, attrs):
        from modelanvil.runners.training import (
            audio_runtime,
            cpu_hf_runtime,
            cpu_vlm_runtime,
            hf_runtime,
            mlx_runtime,
            scale_runtime,
            vlm_runtime,
        )
        from modelanvil.runners.training.registry import runtime_for_architecture
        base = attrs.get('base_model_version', getattr(self.instance, 'base_model_version', None))
        module = runtime_for_architecture(base.architecture_ref) if base else None
        if module in (hf_runtime, mlx_runtime, cpu_hf_runtime, vlm_runtime, cpu_vlm_runtime, audio_runtime, scale_runtime):
            unknown = set(self.initial_data) - set(self.fields) - {'precision', 'adapter', 'quantization'}
            if unknown:
                raise serializers.ValidationError({'gpu_options': 'Unsupported training options: ' + ', '.join(sorted(unknown))})
            try:
                module.validate_options(
                    **{name: self.initial_data[name] for name in ('precision', 'adapter', 'quantization') if name in self.initial_data},
                    recipe_type=attrs.get('recipe_type', getattr(self.instance, 'recipe_type', 'full_sft')),
                )
            except ValueError as exc:
                raise serializers.ValidationError({'gpu_options': str(exc)}) from exc

    class Meta:
        model = TrainingRun
        fields = (
            "execution_evidence", "execution_mode", "runner_manifest", "runtime", "preflight_token", "setup_check", "guided_evaluation",
            "run_id", "project", "recipe_type", "base_model_version", "tokenizer_version",
            "recovery_parent", "recovery_checkpoint",
            "dataset_revision", "dataset_manifest_digest", "pool", "job",
            "budget_policy_id", "estimated_amount",
            "initialization_seed", "hyperparameters", "purpose", "total_steps", "current_step", "status",
            "latest_loss", "metrics_log", "output_model_version", "output_model_version_uuid", "progress_step",
            "export_options", "quality_summary", "outcome", "economics", "checkpoints",
            "created_at", "updated_at", "started_at", "completed_at",
        )
        read_only_fields = (
            "run_id", "current_step", "status", "latest_loss",
            "metrics_log", "output_model_version", "dataset_manifest_digest", "created_at", "updated_at",
            "started_at", "completed_at", "job",
        )


class TrainingPreflightSerializer(TrainingRunSerializer):
    # Each runtime enforces its own step limit; the any-model runtime allows long runs.
    total_steps = serializers.IntegerField(min_value=1, max_value=200_000, required=False)

    def validate(self, attrs):
        # Report compatibility failures together after scoped relation/type validation.
        self.validate_gpu_options(attrs)
        from modelanvil.runners.training import scale_runtime
        from modelanvil.runners.training.registry import runtime_for_architecture
        base = attrs.get('base_model_version')
        if attrs.get('total_steps', 0) > 3000 and (base is None or runtime_for_architecture(base.architecture_ref) is not scale_runtime):
            raise serializers.ValidationError({'total_steps': 'Ensure this value is less than or equal to 3000.'})
        return attrs


class TrainingCheckpointViewSet(viewsets.ReadOnlyModelViewSet):
    permission_classes = (permissions.IsAuthenticated, TenantRBAC)
    required_role = Role.VIEWER
    queryset = TrainingCheckpoint.objects.all()
    serializer_class = TrainingCheckpointSerializer

    def get_queryset(self):
        tenant_id = get_active_tenant()
        if not tenant_id:
            return self.queryset.none()
        qs = self.queryset.filter(tenant_id=tenant_id, training_run__in=get_accessible_queryset(TrainingRun))
        run_id = self.request.query_params.get("run_id")
        if run_id:
            qs = qs.filter(training_run_id=run_id)
        return qs
