"""Views for TrainingRuns and TrainingCheckpoints."""
from __future__ import annotations


import hashlib
import json
from datetime import timedelta
from pathlib import Path
from django.utils import timezone
from django.db import transaction
from rest_framework import serializers, status
from rest_framework.decorators import action
from rest_framework.renderers import JSONRenderer
from rest_framework.response import Response

from modelanvil.api.views._training.alignment import (
    AlignmentRunSerializer,
    AlignmentRunViewSet,
    ComputePriceViewSet,
    PreferencePairSerializer,
    PreferenceRegistrationSerializer,
)
from modelanvil.api.views._training.serializers import (
    TrainingCheckpointSerializer,
    TrainingCheckpointViewSet,
    TrainingPreflightSerializer,
    TrainingRunSerializer,
    latest_attempt,
    training_export_options,
)
from modelanvil.api.views.registries import TenantScopedViewSet
from modelanvil.builds import names
from modelanvil.core.models import IdempotencyKey, record_audit
from modelanvil.core.tenancy import get_active_project, get_active_tenant
from modelanvil.identity.callers import Caller
from modelanvil.identity.models import Role, get_accessible_queryset
from modelanvil.runners.models import (
    ModelVersion,
    TrainingCheckpoint,
    TrainingRun,
)
from modelanvil.runners.training.engine import TrainingEngine

__all__ = [
    'AlignmentRunSerializer',
    'AlignmentRunViewSet',
    'ComputePriceViewSet',
    'PreferencePairSerializer',
    'PreferenceRegistrationSerializer',
    'TrainingCheckpointSerializer',
    'TrainingCheckpointViewSet',
    'TrainingPreflightSerializer',
    'TrainingRunSerializer',
    'TrainingRunViewSet',
    'latest_attempt',
    'training_export_options',
]


class TrainingRunViewSet(TenantScopedViewSet):
    @action(detail=True, methods=['post'], url_path='prepare-evaluation')
    def prepare_evaluation(self, request, **kwargs):
        from modelanvil.runners.guided_evaluation import prepare_evaluation
        from modelanvil.api.views.models_evals import EvaluationRunSerializer, EvaluationSuiteVersionSerializer
        from modelanvil.runners.models import EvaluationSuiteVersion
        from modelanvil.identity.models import role_at_least, get_accessible_queryset
        if set(request.data) - {'suite_version'}:
            raise serializers.ValidationError('Submit only an optional protected suite version.')
        suite = None
        if request.data.get('suite_version'):
            identifier = serializers.UUIDField().run_validation(request.data['suite_version'])
            suite = get_accessible_queryset(EvaluationSuiteVersion).filter(suite_version_id=identifier).first()
            if suite is None:
                raise serializers.ValidationError('Select an accessible protected evaluation suite.')
        try:
            run, suite, launch, labels, warnings = prepare_evaluation(self.get_object(), suite=suite,
                allow_new_allowance=role_at_least(getattr(request, 'modelanvil_role', None), Role.ADMIN))
        except ValueError as exc:
            raise serializers.ValidationError(str(exc)) from None
        return Response({'evaluation': EvaluationRunSerializer(run).data, 'suite': EvaluationSuiteVersionSerializer(suite).data,
            'launch': launch, 'labels': labels, 'cases': suite.cases, 'warnings': warnings})

    queryset = TrainingRun.objects.all().select_related(
        "job", "output_model_version", "recovery_parent", "recovery_checkpoint",
    ).prefetch_related("checkpoints", "job__attempts")
    serializer_class = TrainingRunSerializer
    lookup_field = "run_id"

    def get_serializer_class(self):
        return TrainingPreflightSerializer if self.action == 'preflight' else TrainingRunSerializer

    def _preflight_report(self, attrs, *, lock_budget=False):
        from modelanvil.runners.training.launch import training_preflight
        return training_preflight(attrs, lock_budget=lock_budget)

    def get_queryset(self):
        qs = super().get_queryset()
        project_id = self.request.query_params.get("project")
        return qs.filter(project_id=serializers.UUIDField().run_validation(project_id)) if project_id else qs

    @transaction.atomic
    def create(self, request, *args, **kwargs):
        worker = request.data.get('execution_mode', 'worker') == 'worker'
        return self._idempotent(request, lambda: self._perform_launch(request), required=worker)

    def _idempotent(self, request, perform, *, required):
        """Replay a stored response for a repeated Idempotency-Key (worker launches must send one)."""
        idempotency_key_header = (request.headers.get("Idempotency-Key") or request.META.get("HTTP_IDEMPOTENCY_KEY") or '').strip()
        tenant_id = get_active_tenant()
        if required and (not idempotency_key_header or len(idempotency_key_header) > 128):
            raise serializers.ValidationError({'Idempotency-Key': 'Worker launch requires a key of 1–128 characters.'})

        if idempotency_key_header and tenant_id:
            principal = f"{getattr(request.user, 'pk', 'legacy')}:{get_active_project() or 'tenant'}"
            req_hash = hashlib.sha256(json.dumps({k: v for k, v in request.data.items() if k != "preflight_token"}, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

            cached = IdempotencyKey.objects.filter(
                tenant_id=tenant_id,
                key=idempotency_key_header,
                principal=principal,
                http_method="POST",
                path=request.path,
            ).first()
            if cached and cached.request_hash != req_hash:
                return Response({"detail": "Idempotency key already used for a different request."}, status=status.HTTP_409_CONFLICT)
            if cached and cached.response_status:
                return Response(cached.response_body, status=cached.response_status)

            idem_obj, created = IdempotencyKey.objects.select_for_update().get_or_create(
                tenant_id=tenant_id,
                key=idempotency_key_header,
                principal=principal,
                http_method="POST",
                path=request.path,
                defaults={
                    "request_hash": req_hash,
                },
            )
            if idem_obj.request_hash != req_hash:
                return Response({'detail': 'Idempotency key already used for a different request.'}, status=409)
            if not created and idem_obj.response_status:
                return Response(idem_obj.response_body, status=idem_obj.response_status)

            response = perform()
            idem_obj.response_status = response.status_code
            idem_obj.response_body = json.loads(JSONRenderer().render(response.data))
            idem_obj.completed_at = timezone.now()
            idem_obj.save(update_fields=["response_status", "response_body", "completed_at"])
            return response

        return perform()

    @action(detail=False, methods=['post'], url_path='sweep')
    @transaction.atomic
    def sweep(self, request):
        """Check, then launch, a small grid of training runs that differ in learning rate, steps or seed."""
        from modelanvil.runners.training import sweep_plan
        if set(request.data) - {'base', 'vary', 'confirm'}:
            raise serializers.ValidationError('Submit only base, vary and confirm.')
        base = request.data.get('base')
        if not isinstance(base, dict):
            raise serializers.ValidationError({'base': 'Send the launch settings shared by every trial.'})
        base = {k: v for k, v in base.items() if k not in ('preflight_token', 'purpose', 'setup_check')}
        try:
            grid = sweep_plan.expand_grid(request.data.get('vary'))
        except sweep_plan.SweepError as exc:
            raise serializers.ValidationError({'vary': str(exc)}) from None
        worker = base.get('execution_mode', 'worker') == 'worker'
        confirm = request.data.get('confirm') is True
        if not confirm:
            return Response(self._sweep_plan(base, grid, worker))
        return self._idempotent(request, lambda: self._launch_sweep(request, base, grid, worker), required=worker)

    def _sweep_trials(self, base, grid):
        from modelanvil.runners.training import sweep_plan
        for index, values in enumerate(grid):
            serializer = self.get_serializer(data=sweep_plan.trial_payload(base, values))
            yield index, values, sweep_plan.trial_label(values), serializer

    def _sweep_plan(self, base, grid, worker):
        trials = []
        for index, values, label, serializer in self._sweep_trials(base, grid):
            trial = {'index': index, 'values': values, 'label': label, 'status': 'approved', 'problems': [], 'steps': None}
            if not serializer.is_valid():
                trial.update(status='blocked', problems=[f'{field}: {" ".join(map(str, errors)) if isinstance(errors, list) else errors}'
                    for field, errors in serializer.errors.items()])
            elif worker:
                report, _ = self._preflight_report(dict(serializer.validated_data))
                trial['status'] = report['status']
                trial['problems'] = [f"{c['check']}: {c['reason']}" for c in report['checks'] if c['blocking']]
                trial['steps'] = (report.get('pins') or {}).get('steps')
            else:
                trial['steps'] = serializer.validated_data.get('total_steps', 100)
            trials.append(trial)
        known = [t['steps'] for t in trials if isinstance(t['steps'], int)]
        return {'trials': trials, 'ready': all(t['status'] == 'approved' for t in trials),
                'total_steps': sum(known) if len(known) == len(trials) else None, 'execution_mode': 'worker' if worker else 'simulation'}

    def _launch_sweep(self, request, base, grid, worker):
        from modelanvil.runners.training import launch, sweep_plan
        sweep_id = sweep_plan.new_sweep_id()
        runs, problems = [], []
        for index, values, label, serializer in self._sweep_trials(base, grid):
            if not serializer.is_valid():
                problems.append({'trial': label, 'errors': serializer.errors})
                continue
            try:
                run = launch.launch(Caller.of(request), **serializer.validated_data)
            except serializers.ValidationError as exc:
                problems.append({'trial': label, 'errors': exc.detail})
                continue
            run.hardware_config = {**run.hardware_config, 'sweep': sweep_plan.sweep_tag(sweep_id, index, values, len(grid))}
            run.save(update_fields=['hardware_config', 'updated_at'])
            runs.append(run)
        if problems:
            # All or nothing: a partial grid can't be compared fairly, so roll back every trial and reservation.
            # Raising rolls back the whole request transaction, including the stored idempotency key.
            raise serializers.ValidationError({'detail': 'No trials started. Fix these trials and check the sweep again.', 'trials': problems})
        return Response({'sweep_id': sweep_id, 'runs': self.get_serializer(runs, many=True).data}, status=201)

    def _perform_launch(self, request):
        from modelanvil.runners.training import launch
        serializer = self.get_serializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        run = launch.launch(Caller.of(request), **serializer.validated_data)
        out = self.get_serializer(run).data
        return Response(out, status=201, headers=self.get_success_headers(out))

    @action(detail=True, methods=['get', 'post'], url_path='comparison')
    def comparison(self, request, run_id=None):
        from modelanvil.api.views.models_evals import EvaluationRunSerializer
        from modelanvil.runners.guided_comparison import comparison_preview, queue_guided_comparison
        run = self.get_queryset().select_related('job', 'dataset_revision', 'output_model_version', 'base_model_version', 'pool').get(pk=self.get_object().pk)
        if request.method == 'GET':
            return Response(comparison_preview(run))
        if set(request.data) - {'confirm', 'max_tokens', 'questions', 'scorer'}:
            raise serializers.ValidationError('Submit only confirm, max_tokens, and optional questions and scorer.')
        maximum = serializers.IntegerField(min_value=1, max_value=32).run_validation(request.data.get('max_tokens', 32))
        try:
            evaluation, created = queue_guided_comparison(run, questions=request.data.get('questions'),
                confirm=request.data.get('confirm') is True, max_tokens=maximum, scorer=request.data.get('scorer'))
        except (ValueError, TypeError, KeyError) as exc:
            raise serializers.ValidationError({'comparison': str(exc)}) from exc
        return Response(EvaluationRunSerializer(evaluation, context={'request': request}).data, status=201 if created else 200)

    @action(detail=True, methods=['get'], url_path='inside')
    def inside(self, request, run_id=None):
        """What the run measured inside the model so far. ``since``, the last answer's cursor, leaves out what was sent."""
        run = self.get_object()
        rows = run.insights.order_by('updated_at')
        cursor = request.query_params.get('since') or None
        if cursor:
            # Two workers can save out of order, so the last moments are sent twice and the reader keeps one of each.
            rows = rows.filter(updated_at__gte=serializers.DateTimeField().run_validation(cursor) - timedelta(seconds=2))
        rows = list(rows)
        return Response({'run_id': str(run.run_id), 'status': run.status, 'current_step': run.current_step, 'total_steps': run.total_steps,
                         'cursor': rows[-1].updated_at if rows else cursor,
                         'rows': [{'kind': r.kind, 'step': r.step, **r.payload} for r in rows]})

    @action(detail=False, methods=['get'], url_path='runtime-contract')
    def runtime_contract(self, request):
        from modelanvil.runners.training.registry import runtime_contract
        return Response(runtime_contract(request.query_params.get('runtime')))

    @action(detail=False, methods=['post'], url_path='advice')
    def advice(self, request):
        """Recommend training settings from the model size, the device and the dataset shape. Changes nothing."""
        from modelanvil.data.prepared import prepared_manifest
        from modelanvil.artifacts.models import DatasetRevision
        from modelanvil.runners.training import advisor
        allowed = {'base_model_version', 'parameters', 'dataset_revision', 'goal', 'task', 'hardware'}
        if not isinstance(request.data, dict) or set(request.data) - allowed:
            raise serializers.ValidationError(f'Submit only {", ".join(sorted(allowed))}.')
        data = request.data
        version = None
        parameters, context_limit, model_label, config, scale = data.get('parameters'), 4096, None, None, False
        if data.get('base_model_version') not in (None, ''):
            version = get_accessible_queryset(ModelVersion).filter(pk=serializers.IntegerField().run_validation(data['base_model_version'])).select_related('model').first()
            if version is None:
                raise serializers.ValidationError({'base_model_version': 'Choose an accessible model version.'})
            parameters = parameters or version.parameters_count or (version.metadata or {}).get('parameters')
            context_limit = int((version.metadata or {}).get('max_position_embeddings') or context_limit)
            model_label = version.model.name
            from modelanvil.runners.training import scale_runtime
            from modelanvil.runners.training.registry import runtime_for_architecture
            scale = runtime_for_architecture(version.architecture_ref) is scale_runtime
            configuration = (version.metadata or {}).get('configuration')
            if isinstance(configuration, dict) and configuration.get('num_hidden_layers') or isinstance((configuration or {}).get('text_config'), dict):
                try:
                    from modelanvil.runners.training.scale import planner
                    planner.shape_from_config(configuration)
                    config = configuration
                except ValueError:
                    config = None
        if not parameters and config is None:
            raise serializers.ValidationError({'parameters': 'This model has not reported its size. Enter the parameter count.'})
        profile = {'examples': 0, 'mean_tokens': 0, 'p95_tokens': 0}
        train_examples = 0
        if data.get('dataset_revision') not in (None, ''):
            revision = get_accessible_queryset(DatasetRevision).filter(pk=serializers.IntegerField().run_validation(data['dataset_revision'])).select_related('manifest_artifact').first()
            if revision is None:
                raise serializers.ValidationError({'dataset_revision': 'Choose an accessible published dataset revision.'})
            try:
                prepared = prepared_manifest(revision)
            except ValueError as exc:
                raise serializers.ValidationError({'dataset_revision': str(exc)}) from None
            train_ids = set((prepared.get('split_manifest') or {}).get('train') or [])
            rows = [row for row in prepared['rows'] if not train_ids or row.get('sample_id') in train_ids]
            texts = ['\n'.join(block.get('text', '') for block in row.get('blocks') or [] if isinstance(block.get('text'), str)) for row in rows]
            profile = advisor.dataset_profile(texts)
            train_examples = profile['examples']
        hardware = data.get('hardware') or {}
        if not isinstance(hardware, dict) or set(hardware) - {'backend', 'memory_bytes', 'name', 'devices'}:
            raise serializers.ValidationError({'hardware': 'Send backend, memory_bytes, an optional device count and an optional name.'})
        devices = hardware.get('devices') or 1
        basis = 'reported'
        if not hardware.get('memory_bytes'):
            from modelanvil.runners.training.hardware import total_memory_bytes
            hardware = {'backend': hardware.get('backend') or 'cpu', 'memory_bytes': total_memory_bytes(), 'name': 'This computer'}
            basis = 'api_host'
        try:
            result = advisor.recommend(parameters=int(parameters) if parameters else None, backend=hardware.get('backend') or 'cpu',
                                       memory_bytes=hardware.get('memory_bytes'), examples=train_examples, mean_tokens=profile['mean_tokens'],
                                       p95_tokens=profile['p95_tokens'], goal=data.get('goal') or 'balanced', task=data.get('task') or 'chat',
                                       context_limit=context_limit, config=config, devices=devices)
        except (TypeError, ValueError) as exc:
            raise serializers.ValidationError(str(exc)) from None
        plan = result['plan']
        # This app's runtimes take one example per optimizer step, so a pass is one step per example.
        runtime_steps = min(3000, train_examples * plan['epochs']) if train_examples else None
        result['hardware'].update(name=hardware.get('name') or '', basis=basis)
        result['model'].update(name=model_label, built_version=names.built(version))
        result['dataset'].update(max_tokens=profile.get('max_tokens', 0))
        result['apply'] = {'recipe_type': {'full': 'full_sft', 'lora': 'lora_adapter', 'qlora': 'qlora_adapter'}[plan['method']],
                           'total_steps': runtime_steps, 'learning_rate': plan['learning_rate']}
        if scale:
            # The any-model runtime takes every setting: batches, accumulation, sequence length, packing, precision, adapters.
            result['apply'].update(total_steps=min(200_000, plan['steps']) if plan['steps'] else None,
                                   hyperparameters={'training': advisor.training_settings(result)})
        result['runtime'] = 'scale' if scale else 'pinned'
        return Response(result)

    @action(detail=False, methods=['post'], url_path='memory-plan')
    def memory_plan(self, request):
        """Peak memory per device for exact training settings on an imported model, with the changes that would make it fit."""
        from modelanvil.runners.training import scale_runtime
        from modelanvil.runners.training.scale import planner
        allowed = {'base_model_version', 'recipe_type', 'training', 'hardware', 'total_steps'}
        if not isinstance(request.data, dict) or set(request.data) - allowed:
            raise serializers.ValidationError(f'Submit only {", ".join(sorted(allowed))}.')
        version = get_accessible_queryset(ModelVersion).filter(pk=serializers.IntegerField().run_validation(request.data.get('base_model_version'))).first()
        if version is None:
            raise serializers.ValidationError({'base_model_version': 'Choose an accessible model version.'})
        hardware = request.data.get('hardware') or {}
        if not isinstance(hardware, dict) or set(hardware) - {'backend', 'memory_bytes', 'name', 'devices'}:
            raise serializers.ValidationError({'hardware': 'Send backend, memory_bytes, an optional device count and an optional name.'})
        backend = hardware.get('backend') or 'cpu'
        memory = hardware.get('memory_bytes')
        if not memory:
            from modelanvil.runners.training.hardware import total_memory_bytes
            memory = total_memory_bytes()
        try:
            scale_runtime.require_enabled()
            config = scale_runtime.model_config(version)
            steps = request.data.get('total_steps') or 100
            settings = scale_runtime.validate_settings(request.data.get('training') or {}, recipe_type=request.data.get('recipe_type') or 'lora_adapter',
                                                       steps=steps if type(steps) is int else 100, config=config, backend=backend)
            result = planner.check(config, scale_runtime.plan_settings(settings), backend=backend, memory_bytes=int(memory))
            shape = planner.shape_from_config(config)
            speed = planner.tokens_per_second(shape, scale_runtime.plan_settings(settings), backend, settings['devices'])
        except (TypeError, ValueError) as exc:
            raise serializers.ValidationError(str(exc)) from None
        return Response({**result, 'settings': settings, 'tokens_per_step': settings['micro_batch_size'] * settings['sequence_length']
                         * settings['gradient_accumulation_steps'] * settings['devices'], 'tokens_per_second': round(speed),
                         'effective_batch_size': settings['micro_batch_size'] * settings['gradient_accumulation_steps'] * settings['devices'],
                         'model': {'parameters': planner.parameter_counts(shape)['total'], 'layers': shape.layers, 'hidden_size': shape.hidden,
                                   'vocabulary': shape.vocab, 'context': shape.max_positions, 'model_type': shape.model_type},
                         'hardware': {'backend': backend, 'memory_bytes': int(memory), 'name': hardware.get('name') or ''}})

    @action(detail=False, methods=['post'], url_path='preflight')
    def preflight(self, request):
        """Preview encoded samples, itemized checks, an honest estimate and runtime scope (TASK-5)."""
        from modelanvil.runners.training.preflight_report import issue_token
        serializer = self.get_serializer(data=request.data, partial=True)
        serializer.is_valid(raise_exception=True)
        report, _ = self._preflight_report(serializer.validated_data)
        report['preflight_token'] = issue_token(report, request.user.pk)
        return Response(report)

    @action(detail=True, methods=['get', 'post'], url_path='resume')
    def resume(self, request, run_id=None):
        from modelanvil.runners.training.recovery import recovery_review, resume_training
        run = self.get_object()
        if request.method == 'GET':
            return Response(recovery_review(run))
        checkpoint_id = serializers.UUIDField().run_validation(request.data.get('checkpoint_id'))
        policy_id = serializers.UUIDField().run_validation(request.data.get('budget_policy_id'))
        try:
            child, created = resume_training(run, checkpoint_id=checkpoint_id, policy_id=policy_id)
        except ValueError as exc:
            raise serializers.ValidationError({'recovery': str(exc)}) from exc
        if created:
            record_audit('training.resume', 'training_run', child.run_id,
                actor_id=request.modelanvil_actor_id, actor_kind=request.modelanvil_actor_kind,
                input_snapshot={'parent_run_id': str(run.run_id), 'checkpoint_id': str(checkpoint_id),
                    'start_step': child.current_step, 'budget_policy_id': str(policy_id), 'job_id': str(child.job.job_id)})
        return Response(self.get_serializer(child).data, status=201 if created else 200)

    def _worker_bundle(self, run):
        from modelanvil.runners.training.registry import checkpoint_bundle
        if run.status != TrainingRun.Status.COMPLETED:
            raise serializers.ValidationError('Wait for successful worker completion before exporting or inferring.')
        try:
            selected_step = (run.output_model_version.metadata.get('selected_checkpoint_step', run.total_steps)
                             if run.output_model_version else run.total_steps)
            return checkpoint_bundle(run, run.checkpoints.get(step=selected_step))
        except (ValueError, TrainingCheckpoint.DoesNotExist) as exc:
            raise serializers.ValidationError(str(exc)) from exc

    @action(detail=True, methods=["post"], url_path="train-steps")
    def train_steps(self, request, *args, **kwargs):
        """Advance training by steps (interactive / simulator)."""
        run = self.get_object()
        from modelanvil.runners.training.registry import is_worker_run
        if is_worker_run(run):
            raise serializers.ValidationError('Worker runs advance only through the fenced worker executor.')
        steps = serializers.IntegerField(min_value=1, max_value=1000).run_validation(request.data.get('steps', 5))
        checkpoint_interval = serializers.IntegerField(min_value=1, max_value=1000).run_validation(request.data.get("checkpoint_interval", 1))
        engine = TrainingEngine()
        engine.train_steps(run, num_steps=steps, checkpoint_interval=checkpoint_interval)
        return Response(self.get_serializer(run).data, status=status.HTTP_200_OK)

    @action(detail=True, methods=["post"], url_path="export")
    def export(self, request, *args, **kwargs):
        """Export candidate model and return bundle with verification."""
        run = self.get_object()
        engine = TrainingEngine()
        from modelanvil.runners.training.registry import is_worker_run, verify_bundle
        if is_worker_run(run):
            mv, bundle = run.output_model_version, self._worker_bundle(run)
        else:
            mv, bundle = engine.export_candidate_model(run)
        verification = verify_bundle(bundle)
        return Response({
            "model_version_id": str(mv.model_version_id),
            "bundle": bundle,
            "verification": verification,
        }, status=status.HTTP_200_OK)

    @action(detail=True, methods=['get', 'post'], url_path='download')
    def download(self, request, *args, **kwargs):
        """Download verified native files or a JSON bundle; optimizer state stays in checkpoints."""
        from django.http import FileResponse
        from modelanvil.runners.training import hf_runtime, mlx_runtime, cpu_hf_runtime, vlm_runtime, cpu_vlm_runtime, audio_runtime
        from modelanvil.runners.training.registry import runtime_for_run, is_worker_run
        import tempfile
        import zipfile
        import shutil
        run = self.get_object()
        module = runtime_for_run(run)
        selected_format = request.query_params.get('export_format', 'native')
        if selected_format not in {option['format'] for option in training_export_options(run)}:
            raise serializers.ValidationError('Choose a supported export format from a completed training run.')
        review = None
        if request.query_params.get('evaluation_run'):
            from modelanvil.runners.models import EvaluationRun
            from modelanvil.releases.review import guided_review
            identifier = serializers.UUIDField().run_validation(request.query_params['evaluation_run'])
            evaluation = get_accessible_queryset(EvaluationRun).filter(run_id=identifier).first()
            if evaluation is None or selected_format not in ('native', 'adapter'):
                raise serializers.ValidationError('Choose an accessible reviewed comparison and a native or adapter ZIP.')
            try:
                review = guided_review(run, evaluation)
            except ValueError as exc:
                raise serializers.ValidationError(str(exc)) from None
        from modelanvil.runners.training.cpu_exports import FORMATS as CPU_EXPORT_FORMATS
        if selected_format in CPU_EXPORT_FORMATS:
            from modelanvil.runners.training.cpu_exports import open_export
            try:
                record, stream = open_export(run, selected_format)
            except (ValueError, OSError) as exc:
                raise serializers.ValidationError(str(exc)) from exc
            response = FileResponse(stream, as_attachment=True, filename=f'modelanvil-{run.run_id}-{selected_format}.zip', content_type='application/zip')
            response['ETag'] = '"' + record.sha256 + '"'
            response['X-Artifact-ID'] = str(record.artifact_id)
            return response
        if is_worker_run(run):
            bundle = self._worker_bundle(run)
        else:
            if request.method != 'POST':
                raise serializers.ValidationError('Synthetic fixture exports register a candidate and require POST.')
            _, bundle = TrainingEngine().export_candidate_model(run)
        output = tempfile.TemporaryFile()
        try:
            if selected_format == 'json':
                from modelanvil.runners.training.registry import verify_bundle
                if not is_worker_run(run) or module not in (hf_runtime, mlx_runtime, cpu_hf_runtime, vlm_runtime, cpu_vlm_runtime, audio_runtime):
                    verify_bundle(bundle)
                output.write(json.dumps(bundle, indent=2, allow_nan=False).encode())
                output.seek(0)
                return FileResponse(output, as_attachment=True, filename=f'modelanvil-{run.run_id}.json', content_type='application/json')
            files = bundle['files']
            if selected_format == 'adapter':
                wanted = {'adapter_model.safetensors', 'adapter_config.json', 'config.json', 'tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json'}
                if not wanted.issubset(files):
                    raise ValueError('The selected checkpoint does not contain a complete LoRA adapter.')
                files = {name: files[name] for name in sorted(wanted)}
            with module.staged_files(files, run.tenant_id, run.project_id) as directory:
                if selected_format == 'adapter':
                    config = json.loads((directory / 'adapter_config.json').read_text())
                    config.update(base_model_name_or_path=bundle['source']['repo_id'], revision=bundle['source']['revision'])
                    (directory / 'adapter_config.json').write_text(json.dumps(config, sort_keys=True, allow_nan=False))
                with zipfile.ZipFile(output, 'w', compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
                    for name in sorted(files):
                        with (directory / name).open('rb') as source, archive.open(zipfile.ZipInfo(name, (1980,1,1,0,0,0)), 'w', force_zip64=True) as target:
                            shutil.copyfileobj(source, target, length=1024 * 1024)
                    provenance = bundle
                    if selected_format == 'adapter':
                        from modelanvil.runners.training.cpu_exports import pin
                        provenance = {**bundle, 'export_format': selected_format, 'included_files': sorted(files),
                                      'export_files': {name: pin(directory / name) for name in sorted(files)}}
                    license_path = Path(module.__file__).parent / 'assets' / getattr(module, 'LICENSE_ASSET', 'Apache-2.0.txt')
                    archive.writestr(zipfile.ZipInfo('LICENSE.txt', (1980,1,1,0,0,0)), license_path.read_bytes())
                    archive.writestr(zipfile.ZipInfo('modelanvil-provenance.json', (1980,1,1,0,0,0)), json.dumps(provenance, sort_keys=True, allow_nan=False))
                    if review:
                        from modelanvil.releases.review import write_guided_evidence
                        from modelanvil.core.activation import evaluation_resources
                        write_guided_evidence(archive, provenance.get('export_files', files), review,
                            adapter_only=selected_format == 'adapter', resource_usage=evaluation_resources(evaluation))
            output.seek(0)
            return FileResponse(output, as_attachment=True, filename=f'modelanvil-{run.recipe_type}-{run.run_id}.zip', content_type='application/zip')
        except (ValueError, OSError) as exc:
            output.close()
            raise serializers.ValidationError(str(exc)) from exc
        except Exception:
            output.close()
            raise

    @action(detail=True, methods=["post"], url_path="cancel")
    @transaction.atomic
    def cancel(self, request, *args, **kwargs):
        """Cancel an in-progress or queued training run and signal the durable worker job."""
        run = self.get_object()
        if run.status in (TrainingRun.Status.COMPLETED, TrainingRun.Status.FAILED, TrainingRun.Status.CANCELLED):
            return Response({"detail": f"Run is already in terminal state '{run.status}'."}, status=status.HTTP_400_BAD_REQUEST)

        from modelanvil.runners.training.registry import cancel_run
        try:
            run = cancel_run(run)
        except ValueError as exc:
            raise serializers.ValidationError(str(exc)) from None

        return Response(self.get_serializer(run).data, status=status.HTTP_200_OK)

    def destroy(self, request, *args, **kwargs):
        from modelanvil.runners.training.registry import is_worker_run
        if is_worker_run(self.get_object()):
            raise serializers.ValidationError('Worker runs retain checkpoint and accounting provenance; cancel an active run instead.')
        return super().destroy(request, *args, **kwargs)

    @action(detail=True, methods=["post"], url_path="infer")
    def infer(self, request, *args, **kwargs):
        """Perform external inference test on the trained candidate model checkpoint."""
        run = self.get_object()
        prompt = serializers.CharField(max_length=4096, allow_blank=True).run_validation(request.data.get("prompt", "Hello world"))
        max_tokens = serializers.IntegerField(min_value=1, max_value=32).run_validation(request.data.get("max_tokens", 8))

        engine = TrainingEngine()
        from modelanvil.runners.training.registry import is_worker_run, verify_bundle, generate_completion
        if is_worker_run(run):
            bundle = self._worker_bundle(run)
        else:
            model_version, bundle = engine.export_candidate_model(run)
        verification = verify_bundle(bundle)
        inference = generate_completion(bundle, prompt=prompt, max_new_tokens=max_tokens)

        return Response({
            "run_id": str(run.run_id),
            "verification": verification,
            "inference": inference,
        }, status=status.HTTP_200_OK)


    # --- Frontier model creation: any size from an SLM to a Claude-sized plan ---------------

    @action(detail=False, methods=['get'], url_path='frontier-catalog')
    def frontier_catalog(self, request):
        """Tiers, accelerators, runtimes, flavors, readiness and the sizing range for from-scratch planning."""
        from modelanvil.api.views._training import frontier
        return frontier._no_store(Response(frontier.catalog_payload()))

    @action(detail=False, methods=['get'], url_path='frontier-readiness')
    def frontier_readiness(self, request):
        """What the from-scratch path can and cannot do yet."""
        from modelanvil.api.views._training import frontier
        return frontier._no_store(Response(frontier.readiness_payload()))

    @action(detail=False, methods=['post'], url_path='frontier-size-model')
    def frontier_size_model(self, request):
        """Size a valid dense or MoE architecture to any parameter target from 10M to 5T."""
        from modelanvil.api.views._training import frontier
        return frontier._no_store(Response(frontier.size_payload(request.data)))

    @action(detail=False, methods=['post'], url_path='frontier-plan')
    def frontier_plan(self, request):
        """Preview a distributed training plan and its cluster launch bundle without saving anything."""
        from modelanvil.api.views._training import frontier
        return frontier.preview(request)

    @action(detail=False, methods=['post'], url_path='frontier-capacity')
    def frontier_capacity(self, request):
        """Suggest the largest models the connected runtimes' GPUs can train."""
        from modelanvil.api.views._training import frontier
        return frontier._no_store(Response(frontier.capacity_payload(request.data)))

    @action(detail=False, methods=['get', 'post'], url_path='frontier-plans')
    def frontier_plans(self, request):
        """List saved from-scratch plans, or compute and save one."""
        from modelanvil.api.views._training import frontier
        return frontier.list_plans() if request.method == 'GET' else frontier.create_plan(request)

    @action(detail=False, methods=['get', 'delete'], url_path=r'frontier-plans/(?P<plan_id>[^/.]+)')
    def frontier_plan_detail(self, request, plan_id=None):
        from modelanvil.api.views._training import frontier
        if request.method == 'DELETE':
            return frontier.delete_plan(plan_id)
        row = frontier.plan_or_404(plan_id)
        return frontier._no_store(Response(frontier._plan_detail(row)))

    @action(detail=False, methods=['get'], url_path=r'frontier-plans/(?P<plan_id>[^/.]+)/bundle')
    def frontier_plan_bundle(self, request, plan_id=None):
        from modelanvil.api.views._training import frontier
        return frontier.plan_bundle(request, plan_id)

    @action(detail=False, methods=['post'], url_path='frontier-pilot')
    def frontier_pilot(self, request):
        """Run the bounded from-scratch CPU pretraining pilot: random init, tokenized text, AdamW, checkpoint and export."""
        from modelanvil.api.views._training import frontier
        return frontier._no_store(Response(frontier.pilot_payload(request.data)))

    @action(detail=False, methods=['post'], url_path='frontier-media-pilot')
    def frontier_media_pilot(self, request):
        """Run the bounded from-scratch CPU rectified-flow image pilot on tiny PPM images."""
        from modelanvil.api.views._training import frontier
        return frontier._no_store(Response(frontier.media_pilot_payload(request.data)))

    @action(detail=False, methods=['post'], url_path='frontier-audio-pilot')
    def frontier_audio_pilot(self, request):
        """Run the bounded from-scratch CPU rectified-flow audio/music waveform pilot on tiny WAV clips."""
        from modelanvil.api.views._training import frontier
        return frontier._no_store(Response(frontier.audio_pilot_payload(request.data)))

    @action(detail=False, methods=['post'], url_path='frontier-video-pilot')
    def frontier_video_pilot(self, request):
        """Run the bounded from-scratch CPU rectified-flow video pilot on tiny PPM frame stacks."""
        from modelanvil.api.views._training import frontier
        return frontier._no_store(Response(frontier.video_pilot_payload(request.data)))
