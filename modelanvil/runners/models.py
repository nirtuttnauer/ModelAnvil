"""Versioned runner, adapter, model, tokenizer, and evaluation registry (WP-07, WP-08, WP-11)."""
from __future__ import annotations

from typing import Any

from django.core.exceptions import ValidationError
from django.db import models

from modelanvil.core.ids import uuid7
from modelanvil.core.models import TenantContextModel


class RunnerManifest(TenantContextModel):
    manifest_id = models.UUIDField(default=uuid7, unique=True, editable=False)
    name = models.CharField(max_length=200)
    version = models.CharField(max_length=64)
    digest = models.CharField(max_length=64)
    manifest = models.JSONField(default=dict)
    enabled = models.BooleanField(default=True)
    compatibility = models.JSONField(default=dict, blank=True)

    class Meta:
        constraints = [models.UniqueConstraint(fields=("tenant_id", "name", "version"), name="runner_manifest_version_uniq")]

    def clean(self) -> None:
        if len(self.digest) != 64 or any(c not in "0123456789abcdef" for c in self.digest):
            raise ValidationError({"digest": "Must be lowercase SHA-256 hex."})
        from contracts.validate import validate_adapter_manifest
        try:
            validate_adapter_manifest(self.manifest)
        except Exception as exc:
            raise ValidationError({"manifest": str(exc)}) from exc

    def save(self, *args: Any, **kwargs: Any) -> None:
        self.full_clean()
        super().save(*args, **kwargs)


class AdapterRegistryEntry(TenantContextModel):
    entry_id = models.UUIDField(default=uuid7, unique=True, editable=False)
    name = models.CharField(max_length=200)
    version = models.CharField(max_length=64)
    manifest_digest = models.CharField(max_length=64)
    manifest = models.JSONField(default=dict)
    enabled = models.BooleanField(default=True)
    compatibility = models.JSONField(default=dict, blank=True)

    class Meta:
        constraints = [models.UniqueConstraint(fields=("tenant_id", "name", "version"), name="adapter_registry_version_uniq")]

    def clean(self) -> None:
        if len(self.manifest_digest) != 64 or any(c not in "0123456789abcdef" for c in self.manifest_digest):
            raise ValidationError({"manifest_digest": "Must be lowercase SHA-256 hex."})
        from contracts.validate import validate_adapter_manifest
        try:
            validate_adapter_manifest(self.manifest)
        except Exception as exc:
            raise ValidationError({"manifest": str(exc)}) from exc

    def save(self, *args: Any, **kwargs: Any) -> None:
        self.full_clean()
        super().save(*args, **kwargs)


def compatible(entry: RunnerManifest | AdapterRegistryEntry, requirements: dict[str, Any]) -> bool:
    """Fail closed unless each requested compatibility key matches."""
    declared = entry.compatibility
    return all(declared.get(key) == value for key, value in requirements.items())


# ---------------------------------------------------------------------------
# Model & Tokenizer Registry (WP-07 / TECH-015)
# ---------------------------------------------------------------------------

class Model(TenantContextModel):
    """Logical registered model."""

    model_id = models.UUIDField(default=uuid7, unique=True, editable=False)
    project = models.ForeignKey(
        "identity.Project", on_delete=models.SET_NULL, null=True, blank=True, related_name="models"
    )
    name = models.CharField(max_length=200)
    description = models.TextField(blank=True)
    intended_tasks = models.JSONField(default=list, blank=True)

    class Meta:
        constraints = [models.UniqueConstraint(fields=("tenant_id", "name"), name="model_tenant_name_uniq")]

    def __str__(self) -> str:
        return f"{self.name} ({self.tenant_id})"


class TokenizerVersion(TenantContextModel):
    """Exact tokenizer artifact with vocabulary and special token constraints."""

    tokenizer_id = models.UUIDField(default=uuid7, unique=True, editable=False)
    project = models.ForeignKey(
        "identity.Project", on_delete=models.SET_NULL, null=True, blank=True, related_name="tokenizer_versions"
    )
    name = models.CharField(max_length=200)
    revision_no = models.PositiveIntegerField(default=1)
    artifact_manifest_id = models.CharField(max_length=128, blank=True)
    configuration_digest = models.CharField(max_length=64, blank=True)
    vocabulary_size = models.PositiveIntegerField(default=32000)
    special_tokens = models.JSONField(default=dict, blank=True)
    chat_template = models.TextField(blank=True)
    compatibility = models.JSONField(default=dict, blank=True)

    class Meta:
        constraints = [models.UniqueConstraint(fields=("tenant_id", "name", "revision_no"), name="tokenizer_version_uniq")]

    def save(self, *args: Any, **kwargs: Any) -> None:
        if self.pk:
            previous = type(self).all_objects.filter(pk=self.pk).first()
            if previous and previous.compatibility.get('immutable_import'):
                fields = ('tenant_id', 'project_id', 'configuration_digest', 'vocabulary_size',
                          'chat_template', 'special_tokens', 'compatibility', 'artifact_manifest_id')
                if any(getattr(previous, f) != getattr(self, f) for f in fields):
                    raise ValidationError('Imported tokenizer snapshots are immutable; import a new version.')
        super().save(*args, **kwargs)

    def __str__(self) -> str:
        return f"{self.name} r{self.revision_no}"


class ProcessorVersion(TenantContextModel):
    """Multimodal or specialized preprocessor."""

    processor_id = models.UUIDField(default=uuid7, unique=True, editable=False)
    name = models.CharField(max_length=200)
    revision_no = models.PositiveIntegerField(default=1)
    processor_type = models.CharField(max_length=64, default="multimodal")
    configuration_digest = models.CharField(max_length=64, blank=True)
    metadata = models.JSONField(default=dict, blank=True)

    class Meta:
        constraints = [models.UniqueConstraint(fields=("tenant_id", "name", "revision_no"), name="processor_version_uniq")]

    def __str__(self) -> str:
        return f"{self.name} r{self.revision_no} ({self.processor_type})"


class ModelVersion(TenantContextModel):
    """Immutable model weight/adapter version with pinned tokenizer."""

    class State(models.TextChoices):
        DRAFT = "draft", "Draft"
        QUALIFIED = "qualified", "Qualified"
        REJECTED = "rejected", "Rejected"
        ARCHIVED = "archived", "Archived"

    model_version_id = models.UUIDField(default=uuid7, unique=True, editable=False)
    project = models.ForeignKey(
        "identity.Project", on_delete=models.SET_NULL, null=True, blank=True, related_name="model_versions"
    )
    model = models.ForeignKey(Model, on_delete=models.CASCADE, related_name="versions")
    revision_no = models.PositiveIntegerField(default=1)
    architecture_ref = models.CharField(max_length=128)
    artifact_manifest_id = models.CharField(max_length=128, blank=True)
    tokenizer = models.ForeignKey(TokenizerVersion, on_delete=models.PROTECT, related_name="model_versions")
    processor = models.ForeignKey(ProcessorVersion, on_delete=models.SET_NULL, null=True, blank=True, related_name="model_versions")
    license_evidence = models.CharField(max_length=64, default="apache-2.0")
    parameters_count = models.PositiveBigIntegerField(null=True, blank=True)
    state = models.CharField(max_length=16, choices=State.choices, default=State.DRAFT)
    producing_job_id = models.UUIDField(null=True, blank=True)
    metadata = models.JSONField(default=dict, blank=True)

    class Meta:
        constraints = [models.UniqueConstraint(fields=("model", "revision_no"), name="model_version_revision_uniq")]

    def clean(self) -> None:
        if self.model_id and str(self.model.tenant_id) != str(self.tenant_id):
            raise ValidationError("Model version and model must share a tenant.")
        if self.tokenizer_id and str(self.tokenizer.tenant_id) != str(self.tenant_id):
            raise ValidationError("Model version and tokenizer must share a tenant.")
        if self.model_id and self.project_id and self.model.project_id and str(self.model.project_id) != str(self.project_id):
            from modelanvil.identity.models import check_resource_access
            if not check_resource_access(self.model, self.project_id, self.tenant_id):
                raise ValidationError("Model version and model must share the same project.")

    def save(self, *args: Any, **kwargs: Any) -> None:
        if not self.project_id and self.model_id and self.model.project_id:
            self.project = self.model.project
        if self.pk:
            previous = type(self).all_objects.filter(pk=self.pk).first()
            if previous and (previous.metadata.get('imported') or previous.source_training_run.exists()):
                fields = ('tenant_id', 'project_id', 'model_id', 'tokenizer_id', 'processor_id',
                          'revision_no', 'architecture_ref', 'artifact_manifest_id', 'metadata', 'license_evidence')
                if any(getattr(previous, f) != getattr(self, f) for f in fields):
                    raise ValidationError('Imported and trained model snapshots are immutable; create a new version.')
        self.clean()
        super().save(*args, **kwargs)

    def __str__(self) -> str:
        return f"{self.model.name} r{self.revision_no} [{self.state}]"


class InferenceRequest(TenantContextModel):
    request_id = models.UUIDField(default=uuid7, unique=True, editable=False)
    project = models.ForeignKey('identity.Project', on_delete=models.PROTECT, related_name='inference_requests')
    model_version = models.ForeignKey(ModelVersion, on_delete=models.PROTECT, related_name='inference_requests', null=True)
    provider_snapshot = models.JSONField(default=dict)
    principal_id = models.CharField(max_length=128)
    input_digest = models.CharField(max_length=64)
    configuration = models.JSONField(default=dict)
    status = models.CharField(max_length=20, default='running')
    usage = models.JSONField(null=True)
    elapsed_seconds = models.FloatField(null=True)
    output_digest = models.CharField(max_length=64, blank=True)
    completed_at = models.DateTimeField(null=True)


class ToolApprovalRule(TenantContextModel):
    """A person's standing "always approve" for one tool in one project.

    ``binding`` is ``python`` for the sandbox, ``plugin:<id>`` for a plugin's tools,
    or the installed MCP target UUID.
    Rules apply only to that person's tool runs; deleting one restores asking.
    """
    project = models.ForeignKey('identity.Project', on_delete=models.CASCADE, related_name='tool_approval_rules')
    principal_id = models.CharField(max_length=128)
    binding = models.CharField(max_length=64)
    tool_name = models.CharField(max_length=128)

    class Meta:
        constraints = [models.UniqueConstraint(fields=('tenant_id', 'project', 'principal_id', 'binding', 'tool_name'),
                                               name='tool_approval_rule_unique')]
        ordering = ('tool_name',)


class ChatConversation(TenantContextModel):
    conversation_id = models.UUIDField(default=uuid7, unique=True, editable=False)
    project = models.ForeignKey('identity.Project', on_delete=models.PROTECT, related_name='chat_conversations')
    title = models.CharField(max_length=180)
    messages = models.JSONField(default=list)
    configuration = models.JSONField(default=dict)
    revision_no = models.PositiveIntegerField(default=1)


class ChatReplyRating(TenantContextModel):
    """A thumbs up or down on one assistant reply. The digest ties it to the text that was rated,
    so an edited turn or another version of the reply starts without a rating."""

    class Rating(models.TextChoices):
        UP = 'up', 'Good answer'
        DOWN = 'down', 'Bad answer'

    conversation = models.ForeignKey(ChatConversation, on_delete=models.CASCADE, related_name='reply_ratings')
    message_index = models.PositiveIntegerField()
    reply_digest = models.CharField(max_length=64)
    rating = models.CharField(max_length=8, choices=Rating.choices)
    recorded_by = models.CharField(max_length=128, blank=True)

    class Meta:
        constraints = [models.UniqueConstraint(fields=('conversation', 'message_index', 'reply_digest'), name='chat_reply_rating_unique')]


class ChatPreset(TenantContextModel):
    """A named system prompt and generation settings that anyone in the project can reuse in chat."""
    preset_id = models.UUIDField(default=uuid7, unique=True, editable=False)
    project = models.ForeignKey('identity.Project', on_delete=models.PROTECT, related_name='chat_presets')
    name = models.CharField(max_length=80)
    description = models.CharField(max_length=240, blank=True)
    system_prompt = models.TextField(blank=True)
    temperature = models.FloatField(default=0)
    max_tokens = models.PositiveIntegerField(default=128)
    seed = models.PositiveIntegerField(default=42)
    prompt_format = models.CharField(max_length=16, default='model')
    created_by = models.CharField(max_length=128, blank=True)

    class Meta:
        constraints = [models.UniqueConstraint(fields=('project', 'name'), name='chat_preset_name_unique')]
        ordering = ('name',)


class TrafficCapture(TenantContextModel):
    """A project's opt-in to keep the text of chat completions so they can become training examples.

    Off by default: the inference log stores only digests. ``model_ids`` lists model or provider ids to record;
    a request sent with ``X-ModelAnvil-Capture: off`` is never recorded.
    """
    project = models.OneToOneField('identity.Project', on_delete=models.CASCADE, related_name='traffic_capture')
    enabled = models.BooleanField(default=False)
    model_ids = models.JSONField(default=list)
    updated_by = models.CharField(max_length=128, blank=True)


class CapturedExchange(TenantContextModel):
    """One recorded request and reply, waiting to be kept as a training example or dismissed."""
    exchange_id = models.UUIDField(default=uuid7, unique=True, editable=False)
    project = models.ForeignKey('identity.Project', on_delete=models.CASCADE, related_name='captured_exchanges')
    model_ref = models.CharField(max_length=64)
    model_name = models.CharField(max_length=180, blank=True)
    messages = models.JSONField(default=list)
    reply = models.TextField()
    usage = models.JSONField(null=True)
    elapsed_seconds = models.FloatField(null=True)
    status = models.CharField(max_length=12, default='new')

    class Meta:
        ordering = ('-created_at', '-pk')


class ConversationTestSet(TenantContextModel):
    """Saved simulated-user conversations replayed against each new model version to catch regressions.

    ``cases`` holds the user turns of each conversation; ``runs`` keeps the most recent graded replays.
    """
    set_id = models.UUIDField(default=uuid7, unique=True, editable=False)
    project = models.ForeignKey('identity.Project', on_delete=models.CASCADE, related_name='conversation_test_sets')
    name = models.CharField(max_length=80)
    job = models.TextField(max_length=1500)
    rules = models.TextField(max_length=2000, blank=True)
    cases = models.JSONField(default=list)
    runs = models.JSONField(default=list)
    created_by = models.CharField(max_length=128, blank=True)

    class Meta:
        constraints = [models.UniqueConstraint(fields=('project', 'name'), name='conversation_test_set_name_unique')]
        ordering = ('name',)


class ChatExample(TenantContextModel):
    """A chat turn someone marked as a good answer, kept as a role-preserving training record."""
    example_id = models.UUIDField(default=uuid7, unique=True, editable=False)
    project = models.ForeignKey('identity.Project', on_delete=models.PROTECT, related_name='chat_examples')
    messages = models.JSONField(default=list)
    conversation = models.ForeignKey(ChatConversation, on_delete=models.SET_NULL, null=True, blank=True, related_name='examples')
    model_name = models.CharField(max_length=180, blank=True)
    edited = models.BooleanField(default=False)
    created_by = models.CharField(max_length=128, blank=True)

    class Meta:
        ordering = ('-created_at',)


class ChatComparison(TenantContextModel):
    review_campaign = models.ForeignKey('annotation.LabelingCampaign', on_delete=models.PROTECT,
        null=True, blank=True, related_name='arena_comparisons')
    comparison_id = models.UUIDField(default=uuid7, unique=True, editable=False)
    project = models.ForeignKey('identity.Project', on_delete=models.PROTECT, related_name='chat_comparisons')
    conversation = models.ForeignKey(ChatConversation, on_delete=models.SET_NULL, null=True, related_name='comparisons')
    first_request = models.ForeignKey(InferenceRequest, on_delete=models.PROTECT, related_name='first_comparisons')
    second_request = models.ForeignKey(InferenceRequest, on_delete=models.PROTECT, related_name='second_comparisons')
    first_text = models.TextField()
    second_text = models.TextField()
    first_is_a = models.BooleanField()
    messages = models.JSONField(default=list)
    vote = models.CharField(max_length=8, blank=True)
    voter_id = models.CharField(max_length=128, blank=True)
    voted_at = models.DateTimeField(null=True)

    class Meta:
        constraints = [models.UniqueConstraint(fields=('first_request', 'second_request'), name='chat_comparison_pair_unique')]
        ordering = ('-created_at',)


class ModelImport(TenantContextModel):
    """Pinned acquisition; only a live job fence may publish its candidate."""

    import_id = models.UUIDField(default=uuid7, unique=True, editable=False)
    project = models.ForeignKey("identity.Project", on_delete=models.PROTECT, related_name="model_imports")
    name = models.CharField(max_length=180)
    repo_id = models.CharField(max_length=200)
    revision = models.CharField(max_length=40)
    format = models.CharField(max_length=20, default="safetensors")
    license_expression = models.CharField(max_length=200)
    files = models.JSONField(default=dict)
    acquired_files = models.JSONField(default=dict)
    # Display-only transfer progress (bytes per file, rate); never trusted for publication.
    progress = models.JSONField(default=dict, blank=True)
    job = models.OneToOneField("jobs.Job", on_delete=models.PROTECT, null=True, related_name="model_import")
    candidate = models.ForeignKey(ModelVersion, on_delete=models.PROTECT, null=True, related_name="imports")
    status = models.CharField(max_length=20, default="queued")
    input_digest = models.CharField(max_length=64)
    idempotency_key = models.CharField(max_length=128)

    class Meta:
        constraints = [models.UniqueConstraint(fields=("tenant_id", "project", "idempotency_key"), name="model_import_idempotency")]


class HubCredential(TenantContextModel):
    """One project's Hugging Face access token, encrypted at rest and never returned by the API."""

    project = models.OneToOneField("identity.Project", on_delete=models.CASCADE, related_name="hub_credential")
    token_ciphertext = models.TextField()
    token_hint = models.CharField(max_length=8, blank=True)
    username = models.CharField(max_length=120, blank=True)
    token_name = models.CharField(max_length=120, blank=True)
    token_role = models.CharField(max_length=40, blank=True)
    organizations = models.JSONField(default=list, blank=True)
    connected_by = models.CharField(max_length=200, blank=True)
    verified_at = models.DateTimeField(null=True)


class OpenCodeCredential(TenantContextModel):
    """One project's OpenCode API key, encrypted at rest and never returned by the API."""

    project = models.OneToOneField("identity.Project", on_delete=models.CASCADE, related_name="opencode_credential")
    key_ciphertext = models.TextField()
    key_hint = models.CharField(max_length=8, blank=True)
    covers_go = models.BooleanField(default=False)
    connected_by = models.CharField(max_length=200, blank=True)
    verified_at = models.DateTimeField(null=True)


def validate_model_tokenizer_compatibility(model_version: ModelVersion, tokenizer_version: TokenizerVersion) -> None:
    """Validate compatibility between a ModelVersion and a TokenizerVersion."""
    model_vocab = (model_version.metadata or {}).get("vocab_size")
    if model_vocab and tokenizer_version.vocabulary_size and model_vocab != tokenizer_version.vocabulary_size:
        raise ValidationError({"tokenizer_version": f"Vocabulary size mismatch: model expects {model_vocab}, tokenizer has {tokenizer_version.vocabulary_size}."})


# ---------------------------------------------------------------------------
# Evaluation Registry & Executor (WP-07 / TECH-020)
# ---------------------------------------------------------------------------

class EvaluationSuite(TenantContextModel):
    """Logical suite of evaluation test cases."""

    suite_id = models.UUIDField(default=uuid7, unique=True, editable=False)
    project = models.ForeignKey(
        "identity.Project", on_delete=models.SET_NULL, null=True, blank=True, related_name="evaluation_suites"
    )
    name = models.CharField(max_length=200)
    description = models.TextField(blank=True)

    class Meta:
        constraints = [models.UniqueConstraint(fields=("tenant_id", "name"), name="eval_suite_tenant_name_uniq")]

    def __str__(self) -> str:
        return f"{self.name} ({self.tenant_id})"


class EvaluationSuiteVersion(TenantContextModel):
    """Pinned evaluation test cases, scorers, and judge configurations."""

    suite_version_id = models.UUIDField(default=uuid7, unique=True, editable=False)
    project = models.ForeignKey(
        "identity.Project", on_delete=models.SET_NULL, null=True, blank=True, related_name="evaluation_suite_versions"
    )
    suite = models.ForeignKey(EvaluationSuite, on_delete=models.CASCADE, related_name="versions")
    revision_no = models.PositiveIntegerField(default=1)
    cases = models.JSONField(default=list)
    cases_count = models.PositiveIntegerField(default=0)
    schema_id = models.CharField(max_length=64, default="eval_case_v1")
    scorer_type = models.CharField(max_length=64, default="exact_match")
    scorer_config = models.JSONField(default=dict, blank=True)
    judge_config = models.JSONField(default=dict, blank=True)
    protected_role = models.CharField(max_length=64, default="protected_eval")
    # Set on approved blind tests of model builds (modelanvil/builds/fixed_tests.py), whose cases never change again.
    digest = models.CharField(max_length=71, blank=True, default="")
    origin = models.JSONField(default=dict, blank=True)  # the model, job and approval the test came from

    class Meta:
        constraints = [models.UniqueConstraint(fields=("suite", "revision_no"), name="eval_suite_version_uniq")]

    def save(self, *args: Any, **kwargs: Any) -> None:
        if not self.project_id and self.suite_id and self.suite.project_id:
            self.project = self.suite.project
        if isinstance(self.cases, list):
            self.cases_count = len(self.cases)
        saved = type(self).all_objects.filter(pk=self.pk).exclude(digest="").first() if self.pk else None
        if saved and any(getattr(saved, name) != getattr(self, name) for name in ("cases", "digest", "origin", "scorer_type", "scorer_config", "suite_id", "revision_no")):
            raise ValidationError("An approved blind test does not change. Approve the edited test as a new version.")
        super().save(*args, **kwargs)

    def __str__(self) -> str:
        return f"{self.suite.name} r{self.revision_no}"


class EvaluationRun(TenantContextModel):
    """Execution of an evaluation suite on a candidate model version."""

    class Status(models.TextChoices):
        PENDING = "pending", "Pending"
        RUNNING = "running", "Running"
        COMPLETED = "completed", "Completed"
        FAILED = "failed", "Failed"
        CANCELLED = "cancelled", "Cancelled"

    run_id = models.UUIDField(default=uuid7, unique=True, editable=False)
    project = models.ForeignKey(
        "identity.Project", on_delete=models.SET_NULL, null=True, blank=True, related_name="evaluation_runs"
    )
    suite_version = models.ForeignKey(EvaluationSuiteVersion, on_delete=models.PROTECT, related_name="runs")
    candidate_model_version = models.ForeignKey(ModelVersion, on_delete=models.PROTECT, related_name="evaluation_runs")
    baseline_model_version = models.ForeignKey(ModelVersion, on_delete=models.SET_NULL, null=True, blank=True, related_name="baseline_runs")
    protocol_ref = models.JSONField(default=dict, blank=True)
    job = models.ForeignKey('jobs.Job', on_delete=models.PROTECT, null=True, blank=True, related_name='evaluation_runs')
    started_at = models.DateTimeField(null=True, blank=True)
    status = models.CharField(max_length=16, choices=Status.choices, default=Status.PENDING)
    completed_at = models.DateTimeField(null=True, blank=True)

    def __str__(self) -> str:
        return f"EvalRun {self.run_id} ({self.status})"


class EvaluationCaseResult(TenantContextModel):
    """Case-level execution result with prediction, score, and failure diagnostics."""

    result_id = models.UUIDField(default=uuid7, unique=True, editable=False)
    run = models.ForeignKey(EvaluationRun, on_delete=models.CASCADE, related_name="case_results")
    case_id = models.CharField(max_length=128)
    input_prompt = models.TextField(blank=True)
    candidate_output = models.TextField(blank=True)
    expected_output = models.TextField(blank=True)
    score = models.FloatField(null=True, blank=True)
    passed = models.BooleanField(default=False)
    failure_reason = models.TextField(blank=True)
    slice_name = models.CharField(max_length=64, default="all")

    class Meta:
        constraints = [models.UniqueConstraint(fields=("run", "case_id"), name="eval_case_run_case_uniq")]


class EvaluationMetric(TenantContextModel):
    """Aggregate metric per slice with uncertainty / confidence intervals."""

    metric_id = models.UUIDField(default=uuid7, unique=True, editable=False)
    run = models.ForeignKey(EvaluationRun, on_delete=models.CASCADE, related_name="metrics")
    key = models.CharField(max_length=64)
    slice_name = models.CharField(max_length=64, default="all")
    value = models.FloatField(null=True, blank=True)
    sample_count = models.PositiveIntegerField(default=0)
    uncertainty_interval = models.JSONField(default=dict, blank=True)

    class Meta:
        constraints = [models.UniqueConstraint(fields=("run", "key", "slice_name"), name="eval_metric_run_key_slice_uniq")]


class JudgeCalibration(TenantContextModel):
    """Calibration record establishing judge agreement with verified human evaluations."""

    calibration_id = models.UUIDField(default=uuid7, unique=True, editable=False)
    judge_model_version = models.ForeignKey(ModelVersion, on_delete=models.PROTECT, related_name="calibrations")
    human_sample_ref = models.CharField(max_length=128)
    agreement_score = models.FloatField(default=0.0)
    status = models.CharField(max_length=16, default="qualified")
    metadata = models.JSONField(default=dict, blank=True)


# ---------------------------------------------------------------------------
# Training Run & Checkpoint Registry (WP-08 / TECH-016, TECH-017)
# ---------------------------------------------------------------------------

class TrainingRun(TenantContextModel):
    """Orchestrated training run across scratch pretraining, fine-tuning, or adapter recipes."""

    class RecipeType(models.TextChoices):
        SCRATCH_PRETRAINING = "scratch_pretraining", "Scratch Pretraining"
        CONTINUED_PRETRAINING = "continued_pretraining", "Continued Pretraining"
        FULL_SFT = "full_sft", "Full Parameter SFT"
        LORA_ADAPTER = "lora_adapter", "LoRA Adapter"
        QLORA_ADAPTER = "qlora_adapter", "Quantized LoRA Adapter"
        TTS_OUTPUT_HEAD = "tts_output_head", "Speech Output Head"

    class Status(models.TextChoices):
        PENDING = "pending", "Pending"
        RUNNING = "running", "Running"
        COMPLETED = "completed", "Completed"
        FAILED = "failed", "Failed"
        CANCELLED = "cancelled", "Cancelled"

    run_id = models.UUIDField(default=uuid7, unique=True, editable=False)
    recovery_parent = models.OneToOneField('self', on_delete=models.PROTECT, null=True, blank=True,
        related_name='recovery_execution')
    recovery_checkpoint = models.ForeignKey('TrainingCheckpoint', on_delete=models.PROTECT, null=True,
        blank=True, related_name='recovery_executions')
    project = models.ForeignKey(
        "identity.Project", on_delete=models.SET_NULL, null=True, blank=True, related_name="training_runs"
    )
    recipe_type = models.CharField(max_length=32, choices=RecipeType.choices)
    status = models.CharField(max_length=16, choices=Status.choices, default=Status.PENDING)
    base_model_version = models.ForeignKey(
        ModelVersion, on_delete=models.SET_NULL, null=True, blank=True, related_name="downstream_training_runs"
    )
    tokenizer_version = models.ForeignKey(
        TokenizerVersion, on_delete=models.PROTECT, related_name="training_runs"
    )
    dataset_revision = models.ForeignKey(
        "artifacts.DatasetRevision", on_delete=models.SET_NULL, null=True, blank=True, related_name="training_runs"
    )
    dataset_manifest_digest = models.CharField(max_length=64, blank=True)
    pool = models.ForeignKey(
        "jobs.WorkerPool", on_delete=models.SET_NULL, null=True, blank=True, related_name="training_runs"
    )
    job = models.ForeignKey(
        "jobs.Job", on_delete=models.SET_NULL, null=True, blank=True, related_name="training_runs"
    )
    hyperparameters = models.JSONField(default=dict, blank=True)
    hardware_config = models.JSONField(default=dict, blank=True)
    resource_reservation_id = models.UUIDField(null=True, blank=True)
    initialization_seed = models.PositiveIntegerField(default=42)
    current_step = models.PositiveIntegerField(default=0)
    total_steps = models.PositiveIntegerField(default=100)
    latest_loss = models.FloatField(null=True, blank=True)
    metrics_log = models.JSONField(default=list, blank=True)
    output_model_version = models.ForeignKey(
        ModelVersion, on_delete=models.SET_NULL, null=True, blank=True, related_name="source_training_run"
    )
    started_at = models.DateTimeField(null=True, blank=True)
    completed_at = models.DateTimeField(null=True, blank=True)

    def clean(self) -> None:
        if self.base_model_version_id and str(self.base_model_version.tenant_id) != str(self.tenant_id):
            raise ValidationError("Base model version and training run must share a tenant.")
        if self.tokenizer_version_id and str(self.tokenizer_version.tenant_id) != str(self.tenant_id):
            raise ValidationError("Tokenizer version and training run must share a tenant.")
        if self.dataset_revision_id and str(self.dataset_revision.tenant_id) != str(self.tenant_id):
            raise ValidationError("Dataset revision and training run must share a tenant.")
        if self.pool_id and str(self.pool.tenant_id) != str(self.tenant_id):
            raise ValidationError("Worker pool and training run must share a tenant.")
        if self.job_id and str(self.job.tenant_id) != str(self.tenant_id):
            raise ValidationError("Job and training run must share a tenant.")

    def save(self, *args: Any, **kwargs: Any) -> None:
        self.clean()
        super().save(*args, **kwargs)

    def __str__(self) -> str:
        return f"TrainingRun {self.run_id} [{self.recipe_type}] ({self.status})"


class TrainingCheckpoint(TenantContextModel):
    """Deterministic, inspectable checkpoint of training weights and state."""

    checkpoint_id = models.UUIDField(default=uuid7, unique=True, editable=False)
    training_run = models.ForeignKey(
        TrainingRun, on_delete=models.CASCADE, related_name="checkpoints"
    )
    step = models.PositiveIntegerField()
    state_digest = models.CharField(max_length=64)
    is_valid = models.BooleanField(default=True)
    metrics = models.JSONField(default=dict, blank=True)
    weights_manifest = models.JSONField(default=dict, blank=True)

    class Meta:
        constraints = [
            models.UniqueConstraint(fields=("training_run", "step"), name="training_checkpoint_run_step_uniq")
        ]

    def __str__(self) -> str:
        return f"Checkpoint {self.training_run_id} step {self.step}"


class TrainingInsight(TenantContextModel):
    """What a training run measured about its model on the way; see ``runners/training/inside.py``.

    Only numbers and the names of layers. A run is complete without them, and they go when it goes.
    """

    class Kind(models.TextChoices):
        START = "start", "Start"
        LAYERS = "layers", "Layers"
        TREND = "trend", "Trend"
        LOOK = "look", "Look"

    training_run = models.ForeignKey(TrainingRun, on_delete=models.CASCADE, related_name="insights")
    kind = models.CharField(max_length=8, choices=Kind.choices)
    step = models.PositiveIntegerField()
    payload = models.JSONField(default=dict, blank=True)

    class Meta:
        constraints = [
            models.UniqueConstraint(fields=("training_run", "kind", "step"), name="training_insight_run_kind_step_uniq")
        ]


# ---------------------------------------------------------------------------
# Alignment Run & Checkpoint Registry (WP-11 / TECH-018, TECH-019)
# ---------------------------------------------------------------------------

class AlignmentRun(TenantContextModel):
    """Orchestrated preference, reward model, RLHF, and verifier RL runs (WP-11 / TECH-018-019)."""

    class Algorithm(models.TextChoices):
        DPO = "dpo", "Direct Preference Optimization"
        REWARD_MODEL = "reward_model", "Bradley-Terry Reward Model"
        PPO_RLHF = "ppo_rlhf", "Learned-Reward PPO RLHF"
        RLOO = "rloo", "Learned-Reward RLOO RLHF"
        VERIFIER_RL = "verifier_rl", "Verifier Rule-Guided RL"
        # Removed in 0.3 (alignment/removed.py); the value stays so that old runs open.
        GRPO = "grpo", "Group Relative Policy Optimization"

    class Status(models.TextChoices):
        PENDING = "pending", "Pending"
        RUNNING = "running", "Running"
        INTERRUPTED = "interrupted", "Interrupted"
        COMPLETED = "completed", "Completed"
        FAILED = "failed", "Failed"
        CANCELLED = "cancelled", "Cancelled"

    run_id = models.UUIDField(default=uuid7, unique=True, editable=False)
    project = models.ForeignKey(
        "identity.Project", on_delete=models.SET_NULL, null=True, blank=True, related_name="alignment_runs"
    )
    algorithm = models.CharField(max_length=32, choices=Algorithm.choices)
    status = models.CharField(max_length=16, choices=Status.choices, default=Status.PENDING)
    policy_model_version = models.ForeignKey(
        ModelVersion, on_delete=models.CASCADE, related_name="policy_alignment_runs"
    )
    reference_model_version = models.ForeignKey(
        ModelVersion, on_delete=models.SET_NULL, null=True, blank=True, related_name="reference_alignment_runs"
    )
    reward_model_version = models.ForeignKey(
        ModelVersion, on_delete=models.SET_NULL, null=True, blank=True, related_name="reward_alignment_runs"
    )
    verifier_spec = models.JSONField(default=dict, blank=True)
    dataset_manifest_digest = models.CharField(max_length=64, blank=True)
    held_out_validation_digest = models.CharField(max_length=64, blank=True)
    hyperparameters = models.JSONField(default=dict, blank=True)
    train_dataset_artifact = models.ForeignKey(
        "artifacts.Artifact", on_delete=models.PROTECT, null=True, blank=True,
        related_name="alignment_training_runs",
    )
    held_out_dataset_artifact = models.ForeignKey(
        "artifacts.Artifact", on_delete=models.PROTECT, null=True, blank=True,
        related_name="alignment_validation_runs",
    )
    regression_dataset_artifact = models.ForeignKey(
        "artifacts.Artifact", on_delete=models.PROTECT, null=True, blank=True,
        related_name="alignment_regression_runs",
    )
    worker_pool = models.ForeignKey(
        "jobs.WorkerPool", on_delete=models.PROTECT, null=True, blank=True,
        related_name="alignment_runs",
    )
    job = models.OneToOneField(
        "jobs.Job", on_delete=models.PROTECT, null=True, blank=True,
        related_name="alignment_run", editable=False,
    )
    execution_pins = models.JSONField(default=dict, blank=True)
    execution_token = models.UUIDField(null=True, blank=True, editable=False)
    resource_reservation_id = models.UUIDField(null=True, blank=True, editable=False)
    current_step = models.PositiveIntegerField(default=0)
    total_steps = models.PositiveIntegerField(default=100)
    latest_metrics = models.JSONField(default=dict, blank=True)
    metrics_history = models.JSONField(default=list, blank=True)
    rollouts_log = models.JSONField(default=list, blank=True)
    output_model_version = models.ForeignKey(
        ModelVersion, on_delete=models.SET_NULL, null=True, blank=True, related_name="source_alignment_run"
    )
    stop_reason = models.CharField(max_length=64, blank=True)
    started_at = models.DateTimeField(null=True, blank=True)
    completed_at = models.DateTimeField(null=True, blank=True)

    def __str__(self) -> str:
        return f"AlignmentRun {self.run_id} [{self.algorithm}] ({self.status})"


class AlignmentCheckpoint(TenantContextModel):
    """Deterministic, inspectable checkpoint of alignment policy/reward state."""

    checkpoint_id = models.UUIDField(default=uuid7, unique=True, editable=False)
    alignment_run = models.ForeignKey(
        AlignmentRun, on_delete=models.CASCADE, related_name="checkpoints"
    )
    step = models.PositiveIntegerField()
    state_digest = models.CharField(max_length=64)
    policy_state = models.JSONField(default=dict, blank=True)
    metrics = models.JSONField(default=dict, blank=True)
    is_valid = models.BooleanField(default=True)

    class Meta:
        constraints = [
            models.UniqueConstraint(fields=("alignment_run", "step"), name="alignment_checkpoint_run_step_uniq")
        ]

    def __str__(self) -> str:
        return f"AlignmentCheckpoint {self.alignment_run_id} step {self.step}"


class AlignmentStageAttempt(TenantContextModel):
    """One fenced CPU stage: measured work or an explicit interrupted-work upper bound."""
    receipt_id = models.UUIDField(default=uuid7, unique=True, editable=False)
    alignment_run = models.ForeignKey(AlignmentRun, on_delete=models.PROTECT, related_name='stage_attempts')
    job_attempt = models.ForeignKey('jobs.JobAttempt', on_delete=models.PROTECT, related_name='alignment_stages')
    sequence = models.PositiveIntegerField()
    phase = models.CharField(max_length=24, choices=[(name, name) for name in
        ('reward_update', 'rollout', 'score', 'policy_update', 'evaluation')])
    input_digest = models.CharField(max_length=64)
    upper_units = models.JSONField()
    actual_units = models.JSONField(null=True, blank=True)
    observations = models.JSONField(default=dict, blank=True)
    status = models.CharField(max_length=16, default='started', choices=[(name, name) for name in
        ('started', 'committed', 'measured_aborted', 'uncertain', 'unavailable')])
    checkpoint = models.OneToOneField(AlignmentCheckpoint, on_delete=models.PROTECT, null=True, blank=True,
        related_name='stage_receipt')

    class Meta:
        constraints = [models.UniqueConstraint(fields=('alignment_run', 'job_attempt', 'sequence'),
            name='alignment_stage_attempt_sequence_uniq')]

    def clean(self):
        super().clean()
        units = {'training_steps', 'generated_tokens', 'alignment_scores'}
        if (not isinstance(self.upper_units, dict) or set(self.upper_units) != units
                or any(type(value) is not int or not 0 <= value <= 100000 for value in self.upper_units.values())
                or not any(self.upper_units.values())):
            raise ValidationError('Stage bounds require three finite nonnegative integer unit counts and nonzero work.')
        measured = self.status in ('committed', 'measured_aborted')
        if measured:
            if (not isinstance(self.actual_units, dict) or set(self.actual_units) != units
                    or any(type(value) is not int or not 0 <= value <= self.upper_units[key]
                           for key, value in self.actual_units.items())):
                raise ValidationError('Measured stage units must fit their declared bounds.')
        elif self.actual_units is not None:
            raise ValidationError('Uncertain or started work has no measured actual count.')
        if bool(self.checkpoint_id) != (self.status in ('committed', 'unavailable')) or (self.status == 'unavailable' and self.phase != 'evaluation'):
            raise ValidationError('A measured stage or explicitly unavailable evaluation must own its completion checkpoint.')
        if (self.alignment_run.tenant_id != self.tenant_id or self.job_attempt.tenant_id != self.tenant_id
                or self.alignment_run.job_id != self.job_attempt.job_id):
            raise ValidationError('Stage receipt must belong to the alignment run and its same-tenant worker attempt.')
        if self.checkpoint_id and (self.checkpoint.alignment_run_id != self.alignment_run_id
                or self.checkpoint.tenant_id != self.tenant_id or self.checkpoint.step != self.sequence):
            raise ValidationError('Stage checkpoint scope or sequence differs.')
        if len(self.input_digest) != 64 or any(char not in '0123456789abcdef' for char in self.input_digest):
            raise ValidationError('Stage input digest must be a SHA-256 digest.')
        if not 1 <= self.sequence <= 301:
            raise ValidationError('Stage sequence exceeds the bounded CPU profile.')

    def save(self, *args, **kwargs):
        if self.pk:
            previous = type(self).all_objects.get(pk=self.pk)
            immutable = ('tenant_id', 'alignment_run_id', 'job_attempt_id', 'sequence', 'phase', 'input_digest', 'upper_units')
            if any(getattr(previous, field) != getattr(self, field) for field in immutable):
                raise ValueError('Stage attempt identity and bounds are immutable.')
            if previous.status != 'started':
                terminal = ('status', 'actual_units', 'observations', 'checkpoint_id')
                if any(getattr(previous, field) != getattr(self, field) for field in terminal):
                    raise ValueError('Completed or uncertain stage receipts are immutable.')
        self.full_clean()
        return super().save(*args, **kwargs)


class LocalTrainingHost(models.Model):
    """Observed managed service state; no tenant data or host credentials."""
    name = models.CharField(max_length=32, unique=True, default="local")
    status = models.CharField(max_length=20, default="starting")
    device = models.CharField(max_length=32, blank=True)
    memory_bytes = models.PositiveBigIntegerField(default=0)
    error = models.CharField(max_length=400, blank=True)
    build_digest = models.CharField(max_length=64, blank=True)
    last_heartbeat_at = models.DateTimeField(null=True)
    # When the owner allowed the download of the starter model. Nothing else is allowed by it.
    starter_model_allowed_at = models.DateTimeField(null=True, blank=True)


class ModelDeployment(TenantContextModel):
    """A stable name apps call instead of a model ID; redeploying points it at a newer version."""
    deployment_id = models.UUIDField(default=uuid7, unique=True, editable=False)
    project = models.ForeignKey('identity.Project', on_delete=models.PROTECT, related_name='model_deployments')
    name = models.CharField(max_length=48)
    model_version = models.ForeignKey(ModelVersion, on_delete=models.PROTECT, related_name='deployments')
    system_prompt = models.TextField(blank=True)
    temperature = models.FloatField(null=True, blank=True)
    max_tokens = models.PositiveIntegerField(null=True, blank=True)
    history = models.JSONField(default=list, blank=True)
    created_by = models.CharField(max_length=128, blank=True)
    # Off by default: when on, replies that come back empty, cut off or looping land in the failure inbox.
    catch_failures = models.BooleanField(default=False)

    class Meta:
        constraints = [models.UniqueConstraint(fields=('project', 'name'), name='model_deployment_name_unique')]
        ordering = ('name',)


class ExchangeListing(TenantContextModel):
    """A trained model a project shares with the rest of its organization, with the passport frozen at listing time."""

    listing_id = models.UUIDField(default=uuid7, unique=True, editable=False)
    project = models.ForeignKey('identity.Project', on_delete=models.CASCADE, related_name='exchange_listings')
    model_version = models.ForeignKey(ModelVersion, on_delete=models.CASCADE, related_name='exchange_listings')
    training_run = models.ForeignKey(TrainingRun, on_delete=models.SET_NULL, null=True, blank=True, related_name='exchange_listings')
    summary = models.CharField(max_length=280, blank=True)
    passport = models.JSONField(default=dict)
    digest = models.CharField(max_length=80)
    listed_by = models.CharField(max_length=128, blank=True)
    withdrawn_at = models.DateTimeField(null=True, blank=True)
    #: Experimental public listing: a copy of the passport without failure details or cost, signed again, shown to anyone.
    published_at = models.DateTimeField(null=True, blank=True)
    public_passport = models.JSONField(default=dict, blank=True)

    class Meta:
        constraints = [models.UniqueConstraint(fields=('tenant_id', 'model_version'), condition=models.Q(withdrawn_at__isnull=True),
                                               name='exchange_listing_active_uniq')]

    def __str__(self) -> str:
        return f"Listing {self.model_version_id} from {self.project_id}"


class ExchangeAdoption(TenantContextModel):
    """A project that took a listed model into use instead of training its own."""

    adoption_id = models.UUIDField(default=uuid7, unique=True, editable=False)
    listing = models.ForeignKey(ExchangeListing, on_delete=models.CASCADE, related_name='adoptions')
    project = models.ForeignKey('identity.Project', on_delete=models.CASCADE, related_name='exchange_adoptions')
    adopted_by = models.CharField(max_length=128, blank=True)
    #: Ids of the project grants this adoption created, so stopping removes those and nothing an admin granted by hand.
    grants = models.JSONField(default=list, blank=True)

    class Meta:
        constraints = [models.UniqueConstraint(fields=('listing', 'project'), name='exchange_adoption_uniq')]


class ScoreCheck(TenantContextModel):
    """ModelAnvil re-running one evaluation a public listing claims, to see whether the score holds.

    ``claimed`` holds the passport's metrics; ``observed`` the re-run's. See ``modelanvil.runners.exchange``.
    """

    class Status(models.TextChoices):
        QUEUED = 'queued', 'Queued'
        REPRODUCED = 'reproduced', 'Reproduced'
        DIFFERS = 'differs', 'Differs'
        FAILED = 'failed', 'Failed'
        UNAVAILABLE = 'unavailable', 'Unavailable'

    check_id = models.UUIDField(default=uuid7, unique=True, editable=False)
    listing = models.ForeignKey(ExchangeListing, on_delete=models.CASCADE, related_name='score_checks')
    claimed_run_id = models.UUIDField()
    suite = models.CharField(max_length=255, blank=True)
    claimed = models.JSONField(default=list, blank=True)
    observed = models.JSONField(default=list, blank=True)
    rerun = models.ForeignKey(EvaluationRun, on_delete=models.SET_NULL, null=True, blank=True, related_name='score_checks')
    status = models.CharField(max_length=16, choices=Status.choices, default=Status.QUEUED)
    reason = models.CharField(max_length=500, blank=True)
    checked_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        constraints = [models.UniqueConstraint(fields=('listing', 'claimed_run_id'), name='score_check_listing_run_uniq')]
class SelfImprovementPolicy(TenantContextModel):
    """Experimental: retrain a deployment on its failure-inbox fixes on a schedule, promoting only on a passed gate.

    See ``modelanvil.runners.self_improvement``. ``api_key`` is a project-scoped engineer key made for this policy;
    its secret is sealed in ``sealed_key`` and the key is deactivated when the policy is turned off.
    """
    deployment = models.OneToOneField(ModelDeployment, on_delete=models.CASCADE, related_name='self_improvement')
    project = models.ForeignKey('identity.Project', on_delete=models.CASCADE, related_name='self_improvement_policies')
    enabled = models.BooleanField(default=False)
    cadence = models.CharField(max_length=8, default='nightly')
    hour_utc = models.PositiveSmallIntegerField(default=2)
    min_fixes = models.PositiveSmallIntegerField(default=5)
    api_key = models.ForeignKey('identity.ApiKey', on_delete=models.SET_NULL, null=True, blank=True, related_name='+')
    sealed_key = models.TextField(blank=True)
    updated_by = models.CharField(max_length=128, blank=True)


class ImprovementCycle(TenantContextModel):
    """One retrain-evaluate-gate attempt for a deployment, with the reason it was promoted or held."""
    cycle_id = models.UUIDField(default=uuid7, unique=True, editable=False)
    project = models.ForeignKey('identity.Project', on_delete=models.CASCADE, related_name='improvement_cycles')
    deployment = models.ForeignKey(ModelDeployment, on_delete=models.SET_NULL, null=True, blank=True, related_name='improvement_cycles')
    deployment_name = models.CharField(max_length=48)
    trigger = models.CharField(max_length=8, default='schedule')
    status = models.CharField(max_length=12, default='preparing')
    failure_ids = models.JSONField(default=list, blank=True)
    example_count = models.PositiveIntegerField(default=0)
    previous_version_id = models.UUIDField(null=True, blank=True)
    dataset_revision = models.PositiveIntegerField(null=True, blank=True)
    training_run_id = models.UUIDField(null=True, blank=True)
    candidate_version_id = models.UUIDField(null=True, blank=True)
    evaluation_run_id = models.UUIDField(null=True, blank=True)
    gate = models.JSONField(default=dict, blank=True)
    canary_id = models.UUIDField(null=True, blank=True)
    reason = models.TextField(blank=True)
    finished_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        ordering = ('-created_at', '-pk')


class DeploymentCanary(TenantContextModel):
    """A new version serving a small share of a deployment's traffic, promoted or rolled back on what it served.

    See ``modelanvil.runners.canary``. Counters are per arm: ``stable`` is the version that was live when the
    canary started, ``canary`` the candidate. ``bad_request_ids`` keeps which requests already counted as bad,
    so a user report on an answer the server already flagged is not counted twice.
    """
    canary_id = models.UUIDField(default=uuid7, unique=True, editable=False)
    project = models.ForeignKey('identity.Project', on_delete=models.CASCADE, related_name='deployment_canaries')
    deployment = models.ForeignKey(ModelDeployment, on_delete=models.CASCADE, related_name='canaries')
    stable_version = models.ForeignKey(ModelVersion, on_delete=models.SET_NULL, null=True, related_name='+')
    candidate_version = models.ForeignKey(ModelVersion, on_delete=models.SET_NULL, null=True, related_name='+')
    candidate_label = models.CharField(max_length=160, blank=True)
    percent = models.PositiveSmallIntegerField(default=5)
    min_requests = models.PositiveIntegerField(default=20)
    minutes = models.PositiveIntegerField(default=30)
    status = models.CharField(max_length=12, default='running')
    reason = models.TextField(blank=True)
    stable_requests = models.PositiveIntegerField(default=0)
    stable_bad = models.PositiveIntegerField(default=0)
    canary_requests = models.PositiveIntegerField(default=0)
    canary_bad = models.PositiveIntegerField(default=0)
    bad_request_ids = models.JSONField(default=list, blank=True)
    started_by = models.CharField(max_length=128, blank=True)
    finished_by = models.CharField(max_length=128, blank=True)
    finished_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        ordering = ('-created_at', '-pk')
        constraints = [models.UniqueConstraint(fields=('deployment',), condition=models.Q(status='running'),
                                               name='deployment_one_running_canary')]


class ModelMemoryEntry(TenantContextModel):
    """One version going live on a deployment, with what it learned and why it went live.

    See ``modelanvil.runners.model_memory``. Written when the version changes, so it still reads true after
    failure reports expire or runs are cleaned up. ``sequence`` counts the distinct versions the deployment has
    served; a rollback reuses the sequence of the version it returns to.
    """
    entry_id = models.UUIDField(default=uuid7, unique=True, editable=False)
    project = models.ForeignKey('identity.Project', on_delete=models.CASCADE, related_name='model_memory')
    deployment = models.ForeignKey(ModelDeployment, on_delete=models.CASCADE, related_name='memory')
    sequence = models.PositiveIntegerField(default=1)
    model_version = models.ForeignKey(ModelVersion, on_delete=models.SET_NULL, null=True, related_name='+')
    version_uuid = models.UUIDField()
    previous_version_uuid = models.UUIDField(null=True, blank=True)
    model_name = models.CharField(max_length=180, blank=True)
    revision_no = models.PositiveIntegerField(default=1)
    how = models.CharField(max_length=20, default='deploy')
    actor = models.CharField(max_length=128, blank=True)
    learned = models.JSONField(default=dict, blank=True)
    scores = models.JSONField(default=dict, blank=True)
    canary = models.JSONField(default=dict, blank=True)

    class Meta:
        ordering = ('-created_at', '-pk')


class FailureReport(TenantContextModel):
    """A bad answer from a model, waiting to become a training fix, a regression test, or be dismissed.

    See ``modelanvil.runners.failure_inbox``. ``messages`` is the conversation the model answered and ``reply`` the
    bad answer. ``verified`` means the text matches the digests ModelAnvil logged for ``request_id``.
    """
    failure_id = models.UUIDField(default=uuid7, unique=True, editable=False)
    project = models.ForeignKey('identity.Project', on_delete=models.CASCADE, related_name='failure_reports')
    deployment = models.ForeignKey(ModelDeployment, on_delete=models.SET_NULL, null=True, blank=True, related_name='failures')
    deployment_name = models.CharField(max_length=48, blank=True)
    model_version = models.ForeignKey(ModelVersion, on_delete=models.SET_NULL, null=True, blank=True, related_name='failure_reports')
    model_name = models.CharField(max_length=180, blank=True)
    request_id = models.UUIDField(null=True, blank=True)
    verified = models.BooleanField(default=False)
    source = models.CharField(max_length=8)
    reason = models.CharField(max_length=16)
    note = models.CharField(max_length=500, blank=True)
    messages = models.JSONField(default=list)
    reply = models.TextField(blank=True)
    status = models.CharField(max_length=10, default='new')
    outcome = models.JSONField(default=dict, blank=True)
    reported_by = models.CharField(max_length=128, blank=True)
    resolved_by = models.CharField(max_length=128, blank=True)
    expires_at = models.DateTimeField(db_index=True)

    class Meta:
        ordering = ('-created_at', '-pk')
        indexes = [models.Index(fields=('project', 'status'), name='failure_project_status_idx')]


class FrontierPlan(TenantContextModel):
    """A computed, immutable plan for a from-scratch run at any size. Nothing here starts a job."""

    plan_id = models.UUIDField(default=uuid7, unique=True, editable=False)
    project = models.ForeignKey('identity.Project', on_delete=models.PROTECT, null=True, blank=True, related_name='frontier_plans')
    name = models.CharField(max_length=140)
    request = models.JSONField()
    result = models.JSONField()
    plan_digest = models.CharField(max_length=64)
    feasible = models.BooleanField(default=False)
    model_name = models.CharField(max_length=80)
    accelerator = models.CharField(max_length=40)
    runtime = models.CharField(max_length=32)
    created_by = models.CharField(max_length=120, blank=True, default='')

    class Meta:
        ordering = ['-created_at']
        indexes = [models.Index(fields=('tenant_id', 'project', 'created_at'), name='frontier_plan_project_idx')]

    def __str__(self) -> str:
        return f'Frontier plan {self.name}'
