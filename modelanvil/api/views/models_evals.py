"""Tenant-scoped REST APIs for Model, ModelVersion, TokenizerVersion, and Evaluation registries."""
from __future__ import annotations
from modelanvil.identity.models import Role

from modelanvil.runners.evidence import evidence, model_evidence, evaluation_evidence

from django.db import IntegrityError, transaction
from django.db.models import Exists, OuterRef
from rest_framework import serializers
from rest_framework.decorators import action
from rest_framework.response import Response

from modelanvil.api.views.registries import TenantScopedViewSet
from modelanvil.builds import names
from modelanvil.builds.models import ModelBuild
from modelanvil.core.tenancy import get_active_tenant
from modelanvil.runners.models import (
    EvaluationCaseResult,
    EvaluationMetric,
    EvaluationRun,
    EvaluationSuite,
    EvaluationSuiteVersion,
    Model,
    ModelVersion,
    TokenizerVersion,
)


class TokenizerVersionSerializer(serializers.ModelSerializer):
    vocabulary_size = serializers.IntegerField(min_value=1, max_value=1000000, required=False)
    revision_no = serializers.IntegerField(min_value=1, required=False)

    def validate_special_tokens(self, value):
        if not isinstance(value, dict) or any(not isinstance(k, str) or not isinstance(v, str) for k, v in value.items()):
            raise serializers.ValidationError('Special tokens must be an object mapping names to strings.')
        return value

    def validate_compatibility(self, value):
        if not isinstance(value, dict):
            raise serializers.ValidationError('Compatibility must be a JSON object.')
        return value

    def validate(self, attrs):
        if self.instance and self.instance.compatibility.get('immutable_import'):
            raise serializers.ValidationError('Imported tokenizer snapshots are immutable; import a new version.')
        return attrs

    class Meta:
        model = TokenizerVersion
        fields = (
            "id", "tokenizer_id", "name", "revision_no", "vocabulary_size",
            "special_tokens", "chat_template", "compatibility", "configuration_digest", "artifact_manifest_id", "created_at"
        )
        read_only_fields = ("id", "tokenizer_id", "created_at")


class TokenizerVersionViewSet(TenantScopedViewSet):
    queryset = TokenizerVersion.objects.all()
    serializer_class = TokenizerVersionSerializer
    lookup_field = "tokenizer_id"

    @action(detail=False, methods=["post"], url_path="train-bpe")
    def train_bpe(self, request):
        from modelanvil.api.views._training.frontier import publish_bpe_tokenizer
        return publish_bpe_tokenizer(request)

    @action(detail=True, methods=["get"], url_path="artifact")
    def artifact(self, request, tokenizer_id=None):
        from modelanvil.api.views._training.frontier import tokenizer_artifact_payload
        return tokenizer_artifact_payload(self.get_object())


class ModelSerializer(serializers.ModelSerializer):
    # Made by a model build, so its own page (built-models) shows it with its versions, scores and live state.
    built = serializers.BooleanField(read_only=True, default=False)

    def validate_intended_tasks(self, value):
        if not isinstance(value, list) or len(value) > 50 or any(not isinstance(task, str) or not task.strip() for task in value):
            raise serializers.ValidationError('Intended tasks must be a list of up to 50 nonempty task names.')
        return value

    class Meta:
        model = Model
        fields = ("id", "model_id", "name", "description", "intended_tasks", "built", "created_at", "updated_at")
        read_only_fields = ("id", "model_id", "created_at", "updated_at")


class ModelViewSet(TenantScopedViewSet):
    queryset = Model.objects.annotate(built=Exists(ModelBuild.all_objects.filter(output_version__model=OuterRef('pk'))))
    serializer_class = ModelSerializer
    lookup_field = "model_id"


class ModelVersionSerializer(serializers.ModelSerializer):
    execution_evidence = serializers.SerializerMethodField()
    capabilities = serializers.SerializerMethodField()

    def get_capabilities(self, obj):
        from modelanvil.runners.capabilities import model_capabilities
        from modelanvil.runners.training.distillation import distillation_role
        return {**model_capabilities(obj), 'distillation': distillation_role(obj)}

    def get_execution_evidence(self, obj):
        return self._evidence(obj)

    def _evidence(self, obj):
        # Computed once per instance: both the field and the state check need it.
        if not hasattr(obj, '_model_evidence'):
            obj._model_evidence = model_evidence(obj)
        return obj._model_evidence

    def to_representation(self, instance):
        data = super().to_representation(instance)
        data["recorded_state"] = data["state"]
        if data["state"] in ("ready", "qualified") and not self._evidence(instance)["production_qualified"]:
            data["state"] = ModelVersion.State.DRAFT
        return data


    model_name = serializers.CharField(source="model.name", read_only=True)
    display_name = serializers.SerializerMethodField(help_text='The name to show: "support-sorter, version 2" for a model built here, otherwise the technical name.')
    built_version = serializers.SerializerMethodField(help_text='The name its owner gave the model and which version this is, or null when no build made it.')

    def get_display_name(self, obj) -> str:
        return names.display_name(obj)

    def get_built_version(self, obj) -> dict | None:
        return names.built(obj)

    def validate(self, attrs):
        if self.instance and (self.instance.metadata.get('imported') or self.instance.source_training_run.exists()
                or self.instance.source_alignment_run.exists()):
            raise serializers.ValidationError('Imported and trained model snapshots are immutable; create a new version.')
        if attrs.get('metadata', {}).get('imported'):
            raise serializers.ValidationError('Acquire model snapshots through the model-imports API.')
        return attrs

    def validate_state(self, value):
        if value == ModelVersion.State.QUALIFIED:
            raise serializers.ValidationError("Production qualification requires runtime evidence; metadata cannot qualify a model.")
        return value

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        from modelanvil.identity.models import get_accessible_queryset
        if "model" in self.fields:
            self.fields["model"].queryset = get_accessible_queryset(Model)
        if "tokenizer" in self.fields:
            self.fields["tokenizer"].queryset = get_accessible_queryset(TokenizerVersion)

    chat_template = serializers.SerializerMethodField()

    def get_chat_template(self, obj):
        from modelanvil.runners.inference import model_chat_template
        return model_chat_template(obj)

    class Meta:
        model = ModelVersion
        fields = (
            "execution_evidence", "capabilities", "chat_template",
            "id", "model_version_id", "project", "model", "model_name", "display_name", "built_version", "revision_no",
            "architecture_ref", "artifact_manifest_id", "tokenizer", "state", "parameters_count",
            "license_evidence", "metadata", "created_at", "updated_at"
        )
        read_only_fields = ("id", "model_version_id", "model_name", "created_at", "updated_at")


class ModelVersionViewSet(TenantScopedViewSet):
    queryset = ModelVersion.objects.select_related("model", "tokenizer")
    serializer_class = ModelVersionSerializer
    lookup_field = "model_version_id"

    def paginate_queryset(self, queryset):
        rows = super().paginate_queryset(queryset)
        names.fill([row for row in rows or [] if isinstance(row, ModelVersion)])  # actions page through other records
        return rows

    @action(detail=True, methods=['get'], url_path='lineage')
    def lineage(self, request, model_version_id=None):
        from modelanvil.api.resource_inspection import model_lineage
        return Response(model_lineage(self.get_object()))

    @action(detail=False, methods=['post'], url_path='initialize-cpu')
    def initialize_cpu(self, request):
        from modelanvil.core.tenancy import get_active_project
        from modelanvil.runners.local_execution import initialize_character_base
        name = serializers.CharField(max_length=180, allow_blank=False).run_validation(request.data.get('name'))
        seed = serializers.IntegerField(min_value=0, max_value=2147483647).run_validation(request.data.get('seed', 42))
        profile = serializers.ChoiceField(choices=['cpu-character', 'cpu-transformer']).run_validation(request.data.get('profile', 'cpu-character'))
        try:
            model, tokenizer, version = initialize_character_base(tenant=get_active_tenant(), project=get_active_project(), name=name, seed=seed, profile=profile)
        except ValueError as exc:
            raise serializers.ValidationError({'initialization': str(exc)}) from exc
        except IntegrityError as exc:
            raise serializers.ValidationError({'name': 'A model or tokenizer with this name already exists; choose a different name.'}) from exc
        return Response({'model': ModelSerializer(model).data, 'tokenizer': TokenizerVersionSerializer(tokenizer).data, 'model_version': ModelVersionSerializer(version).data, 'execution_evidence': evidence('configuration_only', f'Untrained bounded {profile} weights initialized from the recorded seed.')}, status=201)

    def perform_create(self, serializer):
        from modelanvil.identity.models import check_resource_access
        from modelanvil.core.tenancy import get_active_project
        model = serializer.validated_data["model"]
        tokenizer = serializer.validated_data.get("tokenizer")
        active_project = get_active_project() or getattr(model, "project_id", None)
        if not check_resource_access(model, active_project, get_active_tenant()):
            from rest_framework.exceptions import NotFound
            raise NotFound()
        if tokenizer and not check_resource_access(tokenizer, active_project, get_active_tenant()):
            from rest_framework.exceptions import NotFound
            raise NotFound()
        kwargs = {"tenant_id": get_active_tenant()}
        if active_project:
            kwargs["project_id"] = active_project
        serializer.save(**kwargs)

    def perform_update(self, serializer):
        from modelanvil.identity.models import check_resource_access
        from modelanvil.core.tenancy import get_active_project
        model = serializer.validated_data.get("model", serializer.instance.model)
        tokenizer = serializer.validated_data.get("tokenizer", serializer.instance.tokenizer)
        active_project = get_active_project() or getattr(serializer.instance, "project_id", None) or getattr(model, "project_id", None)
        if not check_resource_access(model, active_project, get_active_tenant()):
            from rest_framework.exceptions import NotFound
            raise NotFound()
        if tokenizer and not check_resource_access(tokenizer, active_project, get_active_tenant()):
            from rest_framework.exceptions import NotFound
            raise NotFound()
        serializer.save()


class EvaluationSuiteSerializer(serializers.ModelSerializer):
    class Meta:
        model = EvaluationSuite
        fields = ("id", "suite_id", "name", "description", "created_at", "updated_at")
        read_only_fields = ("id", "suite_id", "created_at", "updated_at")


class EvaluationSuiteViewSet(TenantScopedViewSet):
    queryset = EvaluationSuite.objects.all()
    serializer_class = EvaluationSuiteSerializer
    lookup_field = "suite_id"

    @action(detail=False, methods=['post'], url_path='register-cpu')
    @transaction.atomic
    def register_cpu(self, request):
        """Pin a bounded suite version, or the next version of a suite already in this project."""
        from modelanvil.core.tenancy import get_active_project
        from modelanvil.identity.models import check_resource_access
        from modelanvil.runners.eval_executor import validate_local_suite
        from modelanvil.identity.models import Tenant
        Tenant.objects.select_for_update().get(pk=get_active_tenant())
        from modelanvil.annotation.feedback import assert_uninspected_cases
        role = request.data.get('protected_role')
        if role not in ('protected_eval', 'development'):
            raise serializers.ValidationError({'protected_role': 'Declare this suite as protected evaluation or development before pinning it.'})
        cases = request.data.get('cases')
        scorer = request.data.get('scorer_type', 'exact_match')
        config = request.data.get('scorer_config', {})
        if scorer == 'plugin_metric' and isinstance(config, dict) and set(config) == {'plugin', 'metric'} and isinstance(config.get('metric'), str):
            from modelanvil.plugins.registry import freeze_metric
            try:
                config = freeze_metric(get_active_tenant(), get_active_project(), str(config['plugin']), config['metric'])
            except ValueError as exc:
                raise serializers.ValidationError({'scorer_config': str(exc)}) from exc
        try:
            validate_local_suite(cases, scorer, config, require_source_groups=True)
            if role == 'protected_eval':
                assert_uninspected_cases(get_active_tenant(),cases)
        except ValueError as exc:
            raise serializers.ValidationError({'cases': str(exc)}) from exc
        tenant = get_active_tenant()
        project = get_active_project()
        suite_pk = request.data.get('suite')
        try:
            with transaction.atomic():
                if suite_pk in (None, ''):
                    name = serializers.CharField(max_length=200).run_validation(request.data.get('name'))
                    suite = EvaluationSuite.objects.create(tenant_id=tenant, project_id=project, name=name)
                    version = EvaluationSuiteVersion.objects.create(
                        tenant_id=suite.tenant_id, project_id=suite.project_id, suite=suite, cases=cases,
                        scorer_type=scorer, scorer_config=config, protected_role=role)
                    created = True
                else:
                    suite_id = serializers.IntegerField(min_value=1).run_validation(suite_pk)
                    suite = EvaluationSuite.objects.select_for_update().filter(pk=suite_id, tenant_id=tenant).first()
                    if suite is None or suite.project_id != project or not check_resource_access(suite, project, tenant):
                        raise serializers.ValidationError({'suite': 'Choose a suite in this project to version.'})
                    latest = suite.versions.select_for_update().order_by('-revision_no').first()
                    if latest and latest.digest:
                        raise serializers.ValidationError({'suite': 'This is the blind test of a model build. Change it in a build, where it is approved.'})
                    if latest and latest.protected_role != role:
                        raise serializers.ValidationError({'protected_role': 'New versions keep the existing evaluation role.'})
                    same = latest and latest.cases == cases and latest.scorer_type == scorer and latest.scorer_config == config
                    if same:
                        version, created = latest, False
                    else:
                        version = EvaluationSuiteVersion.objects.create(
                            tenant_id=suite.tenant_id, project_id=suite.project_id or project, suite=suite,
                            revision_no=(latest.revision_no + 1) if latest else 1, cases=cases,
                            scorer_type=scorer, scorer_config=config, protected_role=role)
                        created = True
        except IntegrityError as exc:
            raise serializers.ValidationError({'name': 'An evaluation suite with this name already exists.'}) from exc
        return Response(EvaluationSuiteVersionSerializer(version).data, status=201 if created else 200)


class EvaluationSuiteVersionSerializer(serializers.ModelSerializer):
    cases = serializers.JSONField(write_only=True)
    revision_no = serializers.IntegerField(min_value=1, required=False)

    def validate(self, attrs):
        from modelanvil.runners.eval_executor import validate_local_suite
        try:
            validate_local_suite(attrs.get('cases', []), attrs.get('scorer_type', 'exact_match'), attrs.get('scorer_config', {}))
        except ValueError as exc:
            raise serializers.ValidationError(str(exc)) from exc
        if attrs['suite'].versions.exclude(digest='').exists():
            raise serializers.ValidationError({'suite': 'This is the blind test of a model build. Change it in a build, where it is approved.'})
        from modelanvil.annotation.feedback import assert_uninspected_cases, DEVELOPMENT_ROLES
        if attrs.get('protected_role','protected_eval') not in DEVELOPMENT_ROLES:
            try:assert_uninspected_cases(get_active_tenant(),attrs.get('cases',[]))
            except ValueError as exc:raise serializers.ValidationError(str(exc)) from exc
        return attrs

    suite_name = serializers.CharField(source="suite.name", read_only=True)
    source_group_count = serializers.SerializerMethodField()
    blind_test = serializers.SerializerMethodField()  # an approved test of a model build, which only a build can change

    def get_blind_test(self, obj) -> bool:
        return bool(obj.digest)

    def get_source_group_count(self, obj):
        groups = {case.get('source_group_id') for case in (obj.cases or []) if isinstance(case, dict) and isinstance(case.get('source_group_id'), str) and case['source_group_id'].strip()}
        return len(groups) if groups else None

    class Meta:
        model = EvaluationSuiteVersion
        fields = ("id", "suite_version_id", "suite", "suite_name", "revision_no", "cases", "cases_count", "source_group_count", "blind_test", "scorer_type", "scorer_config", "protected_role", "created_at")
        read_only_fields = ("id", "suite_version_id", "suite_name", "cases_count", "source_group_count", "created_at")


class EvaluationSuiteVersionViewSet(TenantScopedViewSet):
    @transaction.atomic
    def create(self,request,*args,**kwargs):
        from modelanvil.identity.models import Tenant
        Tenant.objects.select_for_update().get(pk=get_active_tenant())
        return super().create(request,*args,**kwargs)
    queryset = EvaluationSuiteVersion.objects.select_related("suite")
    serializer_class = EvaluationSuiteVersionSerializer
    lookup_field = "suite_version_id"
    http_method_names = ["get", "post", "head", "options"]

    def perform_create(self, serializer):
        from modelanvil.core.tenancy import get_active_project
        suite = serializer.validated_data["suite"]
        serializer.save(tenant_id=get_active_tenant(), project_id=get_active_project() or suite.project_id)


class EvaluationMetricSerializer(serializers.ModelSerializer):
    class Meta:
        model = EvaluationMetric
        fields = ("key", "slice_name", "value", "sample_count", "uncertainty_interval")


class EvaluationRunSerializer(serializers.ModelSerializer):
    candidate_name = serializers.CharField(source='candidate_model_version.model.name', read_only=True)
    baseline_name = serializers.CharField(source='baseline_model_version.model.name', read_only=True, default=None)
    candidate_display_name = serializers.SerializerMethodField()
    baseline_display_name = serializers.SerializerMethodField()
    candidate_built_version = serializers.SerializerMethodField()
    baseline_built_version = serializers.SerializerMethodField()

    def get_candidate_display_name(self, obj) -> str:
        return names.display_name(obj.candidate_model_version)

    def get_baseline_display_name(self, obj) -> str | None:
        return names.display_name(obj.baseline_model_version) or None

    def get_candidate_built_version(self, obj) -> dict | None:
        return names.built(obj.candidate_model_version)

    def get_baseline_built_version(self, obj) -> dict | None:
        return names.built(obj.baseline_model_version)

    decision_report = serializers.SerializerMethodField()

    def get_decision_report(self, obj):
        from modelanvil.runners.guided_evaluation import decision_report
        from modelanvil.core.activation import evaluation_resources
        report = decision_report(obj)
        if report is not None:
            report['resource_evidence'] = {**report['resource_evidence'], **evaluation_resources(obj)}
        return report

    improvement_decision = serializers.SerializerMethodField()

    def get_improvement_decision(self, obj):
        from modelanvil.core.models import ImprovementDecision
        from modelanvil.core.tenancy import get_active_project
        project = get_active_project() or obj.project_id
        cached = getattr(obj, 'prefetched_decisions', None)
        if cached is None:
            decision = ImprovementDecision.all_objects.filter(tenant_id=obj.tenant_id, project_id=project, evaluation=obj).first()
        else:
            decision = next((item for item in cached if item.tenant_id == obj.tenant_id and item.project_id == project), None)
        return {'outcome': decision.outcome, 'decision_id': str(decision.decision_id)} if decision else None

    job = serializers.UUIDField(source='job.job_id', read_only=True, default=None)
    baseline_metrics = serializers.JSONField(source='protocol_ref.baseline_metrics', read_only=True, default=list)
    protocol_ref = serializers.JSONField(read_only=True)

    def validate(self, attrs):
        if self.instance:
            if self.instance.status != EvaluationRun.Status.PENDING or self.instance.job_id:
                raise serializers.ValidationError('Executed evaluation records are immutable; create a new run.')
            from modelanvil.identity.models import check_resource_access
            project = self.instance.project_id
            for field in ('suite_version', 'candidate_model_version', 'baseline_model_version'):
                resource = attrs.get(field, getattr(self.instance, field))
                if resource and not check_resource_access(resource, project, get_active_tenant()):
                    raise serializers.ValidationError({field: 'Resource is unavailable in the evaluation project.'})
            if 'project' in attrs and getattr(attrs['project'], 'pk', None) != project:
                raise serializers.ValidationError({'project': 'An evaluation cannot move between projects.'})
        return attrs

    execution_evidence = serializers.SerializerMethodField()
    case_coverage = serializers.SerializerMethodField()
    comparison = serializers.SerializerMethodField()

    def get_execution_evidence(self, obj):
        return evaluation_evidence(obj)

    def get_case_coverage(self, obj):
        from modelanvil.runners.eval_executor import case_coverage
        return case_coverage(obj)

    def get_comparison(self, obj):
        from modelanvil.runners.eval_executor import frozen_comparison
        return frozen_comparison(obj)

    metrics = EvaluationMetricSerializer(many=True, read_only=True)
    # EvaluationRun currently records creation and completion, not execution start.
    started_at = serializers.DateTimeField(read_only=True, default=None)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        from modelanvil.identity.models import get_accessible_queryset
        if "suite_version" in self.fields:
            self.fields["suite_version"].queryset = get_accessible_queryset(EvaluationSuiteVersion)
        if "candidate_model_version" in self.fields:
            self.fields["candidate_model_version"].queryset = get_accessible_queryset(ModelVersion)
        if "baseline_model_version" in self.fields:
            self.fields["baseline_model_version"].queryset = get_accessible_queryset(ModelVersion)

    class Meta:
        model = EvaluationRun
        fields = (
            "improvement_decision", "candidate_name", "baseline_name", "candidate_display_name", "baseline_display_name",
            "candidate_built_version", "baseline_built_version", "decision_report",
            "execution_evidence", "case_coverage", "comparison",
            "run_id", "job", "project", "suite_version", "candidate_model_version",
            "baseline_model_version", "status", "metrics", "baseline_metrics", "protocol_ref", "created_at", "started_at", "completed_at"
        )
        read_only_fields = ("run_id", "status", "metrics", "created_at", "started_at", "completed_at")


class EvaluationRunViewSet(TenantScopedViewSet):
    action_write_roles = {"record_decision": Role.REVIEWER}
    queryset = EvaluationRun.objects.select_related(
        "suite_version", "job", "candidate_model_version__model", "baseline_model_version__model",
    )

    def paginate_queryset(self, queryset):
        rows = super().paginate_queryset(queryset)
        names.fill([version for run in rows or [] if isinstance(run, EvaluationRun)
                    for version in (run.candidate_model_version, run.baseline_model_version)])
        return rows

    def get_queryset(self):
        from django.db.models import Count, IntegerField, OuterRef, Prefetch, Subquery
        from django.db.models.functions import Coalesce
        from modelanvil.core.models import ImprovementDecision
        from modelanvil.runners.models import EvaluationCaseResult

        def case_count(**filters):
            counts = (EvaluationCaseResult.all_objects.filter(run=OuterRef('pk'), **filters).order_by()
                      .values('run').annotate(total=Count('pk')).values('total'))
            return Coalesce(Subquery(counts, output_field=IntegerField()), 0)

        queryset = super().get_queryset().prefetch_related("metrics")
        if self.action != 'list':
            return queryset  # actions may change cases or decisions after loading the run
        # Coverage counts and decisions load per page, not per listed run.
        return queryset.annotate(
            case_completed=case_count(), case_failed=case_count(passed=False),
        ).prefetch_related(
            Prefetch("improvementdecision_set", queryset=ImprovementDecision.all_objects.all(),
                     to_attr="prefetched_decisions"),
        )
    serializer_class = EvaluationRunSerializer
    lookup_field = "run_id"

    @action(detail=True, methods=['post'], url_path='record-decision')
    def record_decision(self, request, run_id=None):
        from modelanvil.api.views.activation import selected_project
        from modelanvil.core.activation import record_decision
        if set(request.data) != {'outcome'}:
            raise serializers.ValidationError('Submit only an accept or reject outcome.')
        outcome = serializers.ChoiceField(choices=['accept', 'reject']).run_validation(request.data.get('outcome'))
        try:
            decision, created = record_decision(self.get_object(), selected_project(), outcome, request.user.pk)
        except (ValueError, KeyError, TypeError) as exc:
            raise serializers.ValidationError(str(exc)) from exc
        return Response({'decision_id': str(decision.decision_id), 'outcome': decision.outcome,
            'accepted_improvement': decision.accepted_improvement, 'production_qualified': False}, status=201 if created else 200)

    @action(detail=True, methods=['get'], url_path='decision-report')
    def decision_report(self, request, run_id=None):
        from modelanvil.core.decision_report import report_for_run
        return Response(report_for_run(self.get_object()))

    @action(detail=True, methods=['post'], url_path='development-handoff')
    def development_handoff(self, request, run_id=None):
        from modelanvil.runners.development_cycle import handoff_failed_cases
        if set(request.data) != {'corrections', 'dataset_name'}:
            raise serializers.ValidationError('Submit only corrections and a dataset name.')
        try:
            result = handoff_failed_cases(run=self.get_object(), corrections=request.data.get('corrections'),
                dataset_name=request.data.get('dataset_name'))
        except (ValueError, TypeError) as exc:
            raise serializers.ValidationError(str(exc)) from exc
        return Response(result, status=201)

    def perform_create(self, serializer):
        from modelanvil.identity.models import check_resource_access
        from modelanvil.core.tenancy import get_active_project
        suite_version = serializer.validated_data["suite_version"]
        cand = serializer.validated_data["candidate_model_version"]
        base = serializer.validated_data.get("baseline_model_version")
        active_project = get_active_project() or getattr(serializer.validated_data.get("project"), "pk", None) or getattr(cand, "project_id", None)
        if not check_resource_access(suite_version, active_project, get_active_tenant()):
            from rest_framework.exceptions import NotFound
            raise NotFound()
        if not check_resource_access(cand, active_project, get_active_tenant()):
            from rest_framework.exceptions import NotFound
            raise NotFound()
        if base and not check_resource_access(base, active_project, get_active_tenant()):
            from rest_framework.exceptions import NotFound
            raise NotFound()
        kwargs = {"tenant_id": get_active_tenant()}
        if active_project:
            kwargs["project_id"] = active_project
        serializer.save(**kwargs)

    @action(detail=True, methods=['post'])
    @transaction.atomic
    def execute(self, request, run_id=None):
        from modelanvil.core.tenancy import get_active_project
        from modelanvil.runners.eval_executor import execute_local_character
        run = self.get_queryset().select_for_update(of=('self',)).get(pk=self.get_object().pk)
        if request.data.get('profile', run.protocol_ref.get('profile')) != run.protocol_ref.get('profile'):
            raise serializers.ValidationError('The requested evaluation profile does not match this prepared run.')
        if 'pool' in request.data or 'budget_policy_id' in request.data or run.job_id:
            from modelanvil.jobs.models import WorkerPool
            from modelanvil.budgets.models import BudgetPolicy
            from modelanvil.runners.eval_worker import queue_evaluation
            from rest_framework.exceptions import NotFound
            pool_id = serializers.IntegerField(min_value=1).run_validation(request.data.get('pool'))
            policy_id = serializers.UUIDField().run_validation(request.data.get('budget_policy_id'))
            maximum = serializers.IntegerField(min_value=1, max_value=32).run_validation(request.data.get('max_tokens', 8))
            from modelanvil.runners.eval_worker import MAX_EVALUATION_SHARDS
            shard_count = serializers.IntegerField(min_value=1, max_value=MAX_EVALUATION_SHARDS).run_validation(request.data.get('shard_count', 1))
            seed = serializers.IntegerField(min_value=0, max_value=2147483647).run_validation(request.data.get('seed', 0))
            pool = WorkerPool.all_objects.filter(pk=pool_id, tenant_id=run.tenant_id).first()
            policy = BudgetPolicy.all_objects.filter(policy_id=policy_id, tenant_id=run.tenant_id).first()
            if not pool or not policy:
                raise NotFound()
            existing = bool(run.job_id)
            try:
                queue_evaluation(run, pool=pool, policy=policy, max_tokens=maximum, shard_count=shard_count, seed=seed)
            except (ValueError, TypeError, KeyError) as exc:
                raise serializers.ValidationError({'execution': str(exc)}) from exc
            return Response(self.get_serializer(run).data, status=200 if existing else 202)
        if run.status == EvaluationRun.Status.COMPLETED:
            return Response(self.get_serializer(run).data)
        if run.status != EvaluationRun.Status.PENDING:
            raise serializers.ValidationError('Only a pending evaluation can be executed.')
        max_tokens = serializers.IntegerField(min_value=1, max_value=32).run_validation(request.data.get('max_tokens', 8))
        try:
            execute_local_character(run, tenant=get_active_tenant(), project=get_active_project() or run.project_id, max_tokens=max_tokens)
        except (ValueError, TypeError, KeyError) as exc:
            raise serializers.ValidationError({'execution': str(exc)}) from exc
        run.refresh_from_db()
        return Response(self.get_serializer(run).data)

    def destroy(self, request, *args, **kwargs):
        if self.get_object().status != EvaluationRun.Status.PENDING or self.get_object().job_id:
            raise serializers.ValidationError('Executed evaluation records retain their case and artifact provenance.')
        return super().destroy(request, *args, **kwargs)

    @action(detail=True, methods=['post'])
    @transaction.atomic
    def cancel(self, request, run_id=None):
        from modelanvil.jobs.models import Job
        from modelanvil.runners.eval_worker import finalize_evaluation
        # Job -> run lock order matches fenced publication and terminal commit.
        selected = self.get_object()
        if not selected.job_id:
            raise serializers.ValidationError('This evaluation has no worker job to cancel.')
        job = Job.all_objects.select_for_update().get(pk=selected.job_id, tenant_id=selected.tenant_id)
        run = self.get_queryset().select_for_update(of=('self',)).get(pk=selected.pk)
        plan = run.protocol_ref.get('shard_plan') or {}
        if job.status == Job.Status.SUCCEEDED or job.status == Job.Status.FAILED:
            return Response({'detail': 'This evaluation job is already terminal.'}, status=409)
        jobs = [job]
        if plan.get('shard_count', 1) > 1:
            jobs.extend(Job.all_objects.select_for_update().filter(tenant_id=run.tenant_id,
                payload__type='qualified_evaluation', payload__run_id=str(run.run_id)).exclude(pk=job.pk).order_by('pk'))
        was_queued = job.status == Job.Status.QUEUED
        for selected_job in jobs:
            if selected_job.status not in (Job.Status.QUEUED, Job.Status.RUNNING):
                continue
            selected_job.desired_action = Job.DesiredAction.CANCEL
            if selected_job.status == Job.Status.QUEUED:
                selected_job.status = Job.Status.CANCELLED
            selected_job.save(update_fields=['status', 'desired_action', 'updated_at'])
        if was_queued or plan.get('shard_count', 1) > 1:
            finalize_evaluation(job, 'cancelled')
        run.refresh_from_db()
        running = any(selected_job.status == Job.Status.RUNNING for selected_job in jobs)
        return Response(self.get_serializer(run).data, status=202 if running else 200)

    @action(detail=True, methods=["get"])
    def cases(self, request, run_id=None):
        results = self.get_object().case_results.filter(tenant_id=get_active_tenant()).select_related('run')
        page = self.paginate_queryset(results)
        return self.get_paginated_response(EvaluationCaseResultSerializer(page, many=True).data)

    @action(detail=False, methods=["get"])
    def leaderboard(self, request):
        """Aggregate model performance leaderboard across completed runs."""
        runs = self.get_queryset().filter(status=EvaluationRun.Status.COMPLETED)
        leaderboard_data = []
        for r in runs:
            metrics_summary = {m.key: m.value for m in r.metrics.filter(slice_name="all")}
            leaderboard_data.append({
                "run_id": str(r.run_id),
                "model_version_id": str(r.candidate_model_version_id),
                "metrics": metrics_summary,
                "completed_at": r.completed_at.isoformat() if r.completed_at else None,
            })
        return Response({"leaderboard": leaderboard_data})


class EvaluationCaseResultSerializer(serializers.ModelSerializer):
    baseline_output = serializers.SerializerMethodField()
    baseline_score = serializers.SerializerMethodField()

    def _baseline(self, obj):
        return next((result for result in obj.run.protocol_ref.get('baseline_results', []) if result['case_id'] == obj.case_id), {})

    def get_baseline_output(self, obj):
        return self._baseline(obj).get('candidate_output')

    def get_baseline_score(self, obj):
        return self._baseline(obj).get('score')

    class Meta:
        model = EvaluationCaseResult
        fields = ("result_id", "case_id", "input_prompt", "candidate_output", "expected_output", "score", "passed", "failure_reason", "slice_name", "baseline_output", "baseline_score")
