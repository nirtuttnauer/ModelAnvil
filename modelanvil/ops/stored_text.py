"""Every place that stores text: what it is, how long it stays and how it is deleted.

``KINDS`` is the one list behind Settings > Privacy and data and the table in docs/engineering/private-data-policy.md.
``modelanvil/ops/test_stored_text.py`` fails when a model gets a text column that is in neither ``Kind.columns`` nor
``TECHNICAL``, so a new place for text can't be added without saying what happens to it.

Text means words that a person, an app or a model wrote, and the names and addresses of people and things.
``TECHNICAL`` is the rest: identifiers, digests, states, versions and settings of the machinery.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from django.apps import apps
from django.db.models import Q
from django.utils import timezone

# How long something stays.
KEPT = 'kept'  # until somebody deletes it, or its project
MANAGED = 'managed'  # until an administrator removes the person, key or connection
PERIOD = 'period'  # the project's own period (ProjectPrivacyPolicy.measurement_retention_days)
WEEK = 'week'
DAYS = 'days'  # unfinished uploads
NEWEST = 'newest'  # only the newest ones are kept
UNUSED = 'unused'  # until deleted, or the optional limit for unused builds
HISTORY = 'history'  # never removed by the app itself, see docs/engineering/audit-history.md

DATABASE, FILES, BOTH = 'database', 'files', 'both'


@dataclass(frozen=True)
class Kind:
    """``counted`` are the records a person would count, ``delete`` is the page with a button that deletes one
    ('' when they only go together with something else) and ``cleaned`` are the clean-up kinds (modelanvil/ops/cleanup.py) that keep the limit."""
    name: str
    stays: str
    where: str
    columns: dict[str, str]
    counted: tuple[str, ...] = ()
    delete: str = ''
    cleaned: tuple[str, ...] = ()
    workspace: bool = False  # belongs to the whole workspace, not to one project


KINDS = (
    Kind('builds', UNUSED, BOTH, counted=('builds.ModelBuild',), delete='models', cleaned=('unused_builds',), columns={
        'builds.BuiltModel': 'name app_name task',
        'builds.ModelBuild': 'name spec plan steps teacher_model teacher_choice sent examples test_examples test_cases removed_cases'
                             ' result error source created_by approved_by',
    }),
    Kind('datasets', KEPT, BOTH, counted=('artifacts.Dataset',), delete='datasets', columns={
        'artifacts.Artifact': 'metadata',
        'artifacts.Dataset': 'name description metadata',
        'artifacts.DatasetRevision': 'source_snapshots metadata',
        'artifacts.LineageEdge': 'detail',
        'artifacts.DeletionTombstone': 'reason detail',
        'data.DataSource': 'name configuration suspended_reason',
        'data.SourceSnapshot': 'detail',
        'data.RecipeRun': 'frozen checkpoints result',
    }),
    Kind('conversations', KEPT, DATABASE, counted=('runners.ChatConversation', 'runners.ChatComparison'), delete='chat', columns={
        'runners.ChatConversation': 'title messages configuration',
        'runners.ChatReplyRating': 'recorded_by',
        'runners.ChatPreset': 'name description system_prompt created_by',
        'runners.ChatComparison': 'first_text second_text messages voter_id',
    }),
    Kind('examples', KEPT, DATABASE, counted=('runners.ChatExample',), columns={
        'runners.ChatExample': 'messages model_name created_by',
    }),
    Kind('captured', NEWEST, DATABASE, counted=('runners.CapturedExchange',), columns={
        'runners.TrafficCapture': 'updated_by',
        'runners.CapturedExchange': 'model_name messages reply',
    }),
    Kind('failures', PERIOD, DATABASE, counted=('runners.FailureReport',), cleaned=('failures',), columns={
        'runners.FailureReport': 'deployment_name model_name note messages reply outcome reported_by resolved_by',
    }),
    Kind('model_memory', PERIOD, DATABASE, counted=('runners.ModelMemoryEntry',), cleaned=('model_memory',), columns={
        'runners.ModelMemoryEntry': 'model_name actor learned',
    }),
    Kind('feedback', PERIOD, BOTH, counted=('annotation.ApplicationFeedback',), delete='annotation', cleaned=('feedback',), columns={
        'annotation.ApplicationFeedback': 'application application_version source_id source_group_id rubric consented_by',
    }),
    # Fixed fields and a number of milliseconds. Listed because its limit is the one people know.
    Kind('measurements', PERIOD, DATABASE, counted=('core.ActivationEvent',), cleaned=('measurements',), columns={}),
    Kind('replays', WEEK, DATABASE, counted=('core.IdempotencyKey',), cleaned=('replays',), workspace=True, columns={
        'core.IdempotencyKey': 'response_body',
    }),
    Kind('uploads', DAYS, FILES, counted=('artifacts.TransferSession',), cleaned=('uploads', 'partial_files'), columns={
        'artifacts.TransferSession': 'source_ref',
    }),
    Kind('knowledge', KEPT, BOTH, counted=('rag.KnowledgeBase', 'rag.ResearchSession'), columns={
        'rag.KnowledgeBase': 'name description',
        'rag.KnowledgeFolder': 'root relative_path manifest last_result last_error',
        'rag.SourceDocument': 'title source_uri content metadata',
        'rag.DocumentChunk': 'text metadata',
        'rag.EmbeddingSpace': 'name model_name metadata',
        'rag.IndexVersion': 'configuration',
        'rag.EmbeddingBuild': 'frozen error',
        'rag.EmbeddingCandidate': 'files protocol report',
        'rag.RetrievalCase': 'query reference_answer task_tag',
        'rag.RetrievalRun': 'protocol_ref metrics_summary',
        'rag.ProjectionArtifact': 'coordinates clusters settings',
        'rag.QueryTrace': 'query retrieval_config supplied_context answer citations',
        'rag.RAGGeneration': 'query answer raw_output citations receipt',
        'rag.ResearchSession': 'title turns memory research_steps',
    }),
    Kind('tests', KEPT, DATABASE, counted=('runners.EvaluationSuite', 'runners.ConversationTestSet', 'context_lab.ContextRecipe'), columns={
        'runners.EvaluationSuite': 'name description',
        'runners.EvaluationSuiteVersion': 'cases scorer_config judge_config origin',
        'runners.EvaluationRun': 'protocol_ref',
        'runners.EvaluationCaseResult': 'input_prompt candidate_output expected_output failure_reason slice_name',
        'runners.EvaluationMetric': 'slice_name',
        'runners.JudgeCalibration': 'human_sample_ref metadata',
        'runners.ConversationTestSet': 'name job rules cases runs created_by',
        'context_lab.ContextRecipe': 'name description',
        'context_lab.ContextRecipeVersion': 'chat_template',
        'context_lab.ContextBlockRevision': 'block_key content_template',
        'context_lab.SessionMemorySnapshot': 'session_key entries',
        'context_lab.ToolFixtureVersion': 'name tool_schemas frozen_results',
        'context_lab.ContextExperiment': 'name metrics details',
    }),
    Kind('labels', KEPT, BOTH, counted=('labeling.LabelRoom', 'annotation.LabelingCampaign'), columns={
        'labeling.LabelRoom': 'name question labels guide decisions together helper created_by',
        'labeling.LabelItem': 'name text final settled_by suggestion check_answer',
        'labeling.LabelAnswer': 'person_name value first',
        'labeling.LabelComment': 'person_name text',
        'annotation.LabelSchema': 'name classes specification',
        'annotation.RubricRevision': 'name guidelines_text criteria',
        'annotation.LabelingCampaign': 'name configuration',
        'annotation.CampaignBatch': 'draft_configuration',
        'annotation.AnnotationTask': 'content assigned_reviewer',
        'annotation.AnnotationRecord': 'reviewer_id original_prediction human_label',
        'annotation.CumulativeSnapshot': 'items',
    }),
    Kind('models', KEPT, BOTH, counted=('runners.ModelVersion',), columns={
        'runners.Model': 'name description intended_tasks',
        'runners.TokenizerVersion': 'name special_tokens chat_template',
        'runners.ModelVersion': 'license_evidence metadata',
        'runners.ModelImport': 'name repo_id license_expression files acquired_files progress',
        'runners.FrontierPlan': 'name model_name request result created_by',
        'compute.FrontierRunner': 'name command_template environment secret_env notes created_by',
        'runners.TrainingRun': 'hyperparameters hardware_config metrics_log',
        'runners.TrainingCheckpoint': 'metrics',
        'runners.AlignmentRun': 'verifier_spec hyperparameters latest_metrics metrics_history rollouts_log stop_reason',
        'runners.AlignmentCheckpoint': 'policy_state metrics',
        'runners.AlignmentStageAttempt': 'observations',
        'runners.ModelDeployment': 'name system_prompt history created_by',
        'runners.DeploymentCanary': 'candidate_label reason started_by finished_by',
        'runners.SelfImprovementPolicy': 'updated_by',
        'runners.ImprovementCycle': 'deployment_name gate reason',
        'runners.ExchangeListing': 'summary passport listed_by public_passport',
        'runners.ExchangeAdoption': 'adopted_by grants',
        'runners.ScoreCheck': 'suite claimed observed reason',
        'releases.Release': 'name description',
        'releases.ReleaseVersion': 'candidate_ref model_card bundle_manifest quantization_spec',
        'releases.GateResult': 'details',
        'releases.ReleaseException': 'actor_id reason',
        'releases.ServingEndpoint': 'name',
        'releases.DeploymentRevision': 'serving_config',
    }),
    Kind('work', KEPT, BOTH, counted=('jobs.Job', 'runners.InferenceRequest'), columns={
        'jobs.Job': 'name payload',
        'jobs.JobAttempt': 'result_envelope error',
        'jobs.OutboxEvent': 'payload last_error',
        'runners.InferenceRequest': 'configuration',
        'core.CleanupRun': 'error',
        'core.Deletion': 'files summary error',
        'live.LiveChange': 'actor_name',
    }),
    Kind('people', MANAGED, DATABASE, counted=('identity.Membership', 'identity.ApiKey', 'agent_access.AgentGrant'), workspace=True, columns={
        'identity.Tenant': 'slug name',
        'identity.User': 'password email name',
        'identity.ApiKey': 'name secret_hash',
        'identity.Team': 'slug name description',
        'identity.Project': 'slug name description',
        'identity.ProjectConfig': 'goals notes',
        'identity.AccountAction': 'email secret_hash',
        'core.ProjectPrivacyPolicy': 'acquisition_origins',
        'annotation.ApplicationFeedbackPolicy': '',
        'runners.HubCredential': 'token_ciphertext username token_name organizations connected_by',
        'runners.OpenCodeCredential': 'key_ciphertext connected_by',
        'runners.ToolApprovalRule': 'tool_name',
        'agent_access.AgentClient': 'name client_uri redirect_uris metadata',
        'agent_access.AgentAuthorizationRequest': 'redirect_uri state',
        'agent_access.AgentAuthorizationCode': 'redirect_uri',
        'agent_access.RemoteMcpServer': 'name endpoint header_name sealed oauth pending_state last_error server_info catalog allowed_tools',
        'compute.HomeComputer': 'name address sealed_token last_status last_error',
        'compute.PhoneHelper': 'name last_state',
        'compute.PhonePairing': 'name',
        'jobs.WorkerPool': 'name',
        'jobs.Worker': 'name capabilities',
        'plugins.InstalledPlugin': 'name manifest files installed_by',
        'budgets.BudgetPolicy': 'name',
        'budgets.UsageEvent': 'detail',
        'budgets.UsageAdjustment': 'reason',
    }),
    Kind('history', HISTORY, DATABASE, counted=('core.AuditEvent',), workspace=True, columns={
        'core.AuditEvent': 'actor_name person_name system_reason input_snapshot',
    }),
)

# Text columns that hold no words of a person, an app or a model.
TECHNICAL = {
    'annotation.ApplicationFeedback': 'receipt_key request_digest source_group_digest prompt_digest origin_role evaluation_role evaluation_case_id',
    'annotation.AnnotationTask': 'sample_ref',
    'annotation.AnnotationRecord': 'preference_choice',
    'annotation.CampaignBatch': 'snapshot_manifest_digest',
    'annotation.CumulativeSnapshot': 'manifest_digest qualification',
    'annotation.LabelingCampaign': 'held_out_audit_digest',
    'agent_access.AgentAuthorizationCode': 'code_hash code_challenge resource',
    'agent_access.AgentAuthorizationRequest': 'handle code_challenge scopes resource',
    'agent_access.AgentClient': 'client_id',
    'agent_access.AgentGrant': 'scopes',
    'agent_access.AgentToken': 'token_hash resource',
    'artifacts.Artifact': 'storage_location_id object_key object_version sha256 media_type',
    'artifacts.DatasetRevision': 'schema_version manifest_digest recipe_digest',
    'artifacts.DeletionTombstone': 'resource_type resource_id',
    'artifacts.LineageEdge': 'relation',
    'artifacts.TransferSession': 'staging_prefix multipart_ref part_manifest',
    'artifacts.WorkerArtifactGrant': 'fencing_token artifact_snapshot storage_fingerprint',
    'budgets.BudgetPolicy': 'unit',
    'budgets.RateRevision': 'revision provider resource_kind unit source',
    'budgets.UsageAdjustment': 'source_event_key',
    'budgets.UsageEvent': 'provider_event_key unit rate_revision',
    'builds.ModelBuild': 'training_run host work awake noticed',
    'compute.ComputeAllocation': 'plugin_id plugin_digest spec provider_resource_id provider_status error_code',
    'compute.HomeComputer': 'helper_id client_id fingerprint',
    'compute.PhoneHelper': 'token_hash',
    'compute.PhonePairing': 'code_hash',
    'context_lab.ContextExperiment': 'stress_type',
    'context_lab.ContextRecipeVersion': 'runtime_pins tokenizer_ref',
    'core.AuditEvent': 'resource_type',
    'core.Deletion': 'options',
    'core.IdempotencyKey': 'key principal path request_hash',
    'core.ImprovementDecision': 'evidence_digest',
    'core.ProjectPrivacyPolicy': 'external_generation_targets mcp_targets',
    'data.RecipeRun': 'principal_id idempotency_key input_digest',
    'data.SourceSnapshot': 'source_revision manifest_digest',
    'identity.ProjectGrant': 'resource_type',
    'jobs.DeviceClaim': 'host_key device_key',
    'jobs.Job': 'requirements fencing_token depends_on',
    'jobs.JobAttempt': 'fencing_token',
    'jobs.OutboxEvent': 'topic',
    'jobs.WorkerCredential': 'secret_hash',
    'jobs.WorkerPool': 'queue_name',
    'labeling.LabelAnswer': 'person',
    'labeling.LabelComment': 'person',
    'labeling.LabelItem': 'digest',
    'labeling.LabelTurn': 'person',
    'labeling.LabelGlimpse': 'person',
    'live.LiveChange': 'actor_user_id resource',
    'plugins.InstalledPlugin': 'plugin_id version digest',
    'rag.ChunkEmbedding': 'content_hash vector_digest runtime_digest',
    'rag.DocumentChunk': 'recipe_digest content_hash embedding',
    'rag.EmbeddingBuild': 'principal input_digest',
    'rag.EmbeddingCandidate': 'source_digest export_digest',
    'rag.EmbeddingSpace': 'model_revision license_expression distance_metric',
    'rag.EmbeddingTrainingExposure': 'source_group_digest prompt_digest',
    'rag.IndexVersion': 'manifest_digest',
    'rag.QueryTrace': 'mode retrieved_chunk_ids reranked_chunk_ids',
    'rag.RAGGeneration': 'status',
    'rag.RetrievalCase': 'expected_chunk_ids graded_relevance',
    'rag.RetrievalMetric': 'key',
    'rag.RetrievalRun': 'mode reranker qrels_version qrels_digest',
    'rag.SourceDocument': 'content_hash access_scope',
    'releases.GateResult': 'criterion_key evidence_digest',
    'releases.ReleaseException': 'permitted_policy_id',
    'releases.ReleaseVersion': 'manifest_digest',
    'releases.ServingEndpoint': 'endpoint_key',
    'runners.AdapterRegistryEntry': 'name version manifest_digest manifest compatibility',
    'runners.AlignmentCheckpoint': 'state_digest',
    'runners.AlignmentRun': 'dataset_manifest_digest held_out_validation_digest execution_pins',
    'runners.AlignmentStageAttempt': 'input_digest upper_units actual_units',
    'runners.CapturedExchange': 'model_ref usage',
    'runners.ChatReplyRating': 'reply_digest',
    'runners.DeploymentCanary': 'bad_request_ids',
    'runners.EvaluationCaseResult': 'case_id',
    'runners.EvaluationMetric': 'key uncertainty_interval',
    'runners.EvaluationSuiteVersion': 'schema_id scorer_type protected_role digest',
    'runners.ExchangeListing': 'digest',
    'runners.FrontierPlan': 'accelerator runtime plan_digest',
    'runners.HubCredential': 'token_role',
    'runners.ImprovementCycle': 'failure_ids',
    'runners.InferenceRequest': 'provider_snapshot principal_id input_digest usage output_digest',
    'runners.LocalTrainingHost': 'name device error build_digest',
    'runners.ModelImport': 'revision input_digest idempotency_key',
    'runners.ModelMemoryEntry': 'scores canary',
    'runners.ModelVersion': 'architecture_ref artifact_manifest_id',
    'runners.ProcessorVersion': 'name processor_type configuration_digest metadata',
    'runners.RunnerManifest': 'name version digest manifest compatibility',
    'runners.SelfImprovementPolicy': 'sealed_key',
    'runners.TokenizerVersion': 'artifact_manifest_id configuration_digest compatibility',
    'runners.ToolApprovalRule': 'principal_id binding',
    'runners.TrafficCapture': 'model_ids',
    'runners.TrainingCheckpoint': 'state_digest weights_manifest',
    'runners.TrainingInsight': 'payload',
    'runners.TrainingRun': 'dataset_manifest_digest',
}


def counts(tenant, project, *, workspace: bool) -> dict[str, int | None]:
    """How many of each kind are stored: this project's, and the workspace's own only for ``workspace`` readers."""
    result: dict[str, int | None] = {}
    for kind in KINDS:
        result[kind.name] = None if kind.workspace and not workspace else sum(
            _stored(kind.name, label, tenant, project).count() for label in kind.counted)
    return result


def _stored(kind: str, label: str, tenant, project):
    model: Any = apps.get_model(label)
    fields = {field.name for field in model._meta.concrete_fields}
    query = getattr(model, 'all_objects', model._default_manager).filter(tenant_id=tenant)
    if 'project' in fields and label not in ('identity.ApiKey', 'agent_access.AgentGrant'):
        query = query.filter(project_id=project)
    if kind == 'replays':
        query = query.filter(principal__startswith='inference:')
    if kind == 'uploads':
        query = query.filter(artifact__project_id=project).exclude(part_manifest={})
    if kind == 'feedback':  # an erased one is a receipt without text
        query = query.filter(Q(deleted_at__isnull=True) | Q(cleanup_pending=True))
    if kind == 'model_memory':
        query = query.filter(learned__has_key='fixes').exclude(learned__has_key='text_expired')
    return query


def removed_by(tenant, project, days: int) -> dict[str, int]:
    """How many of each kind a period of ``days`` would remove that are still here now."""
    from datetime import timedelta
    past = Q(created_at__lt=timezone.now() - timedelta(days=days))
    return {kind.name: sum(_stored(kind.name, label, tenant, project).filter(past).count() for label in kind.counted)
            for kind in KINDS if kind.stays == PERIOD}
