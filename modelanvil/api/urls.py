"""API v1 URL routing.

The public API is mounted at ``/api/v1/`` (see ``modelanvil/urls.py``).
Exposes identity, tenancy, workers, datasets, training, evaluations,
alignment, RAG, Context Lab, releases, and operational endpoints.
"""

from __future__ import annotations
from modelanvil.api.views import application_feedback, accelerator_support, continued_corpus, failure_inbox

from django.urls import include, path
from rest_framework.routers import DefaultRouter

from modelanvil.api.views import accounts, built_models, capability_ledger, guided_training, model_builds, model_specs, next_versions
from modelanvil.api.views import desktop as desktop_views
from modelanvil.api.views import activation
from modelanvil.api.views.deployment import DeploymentCapabilities
from modelanvil.api.views import privacy, removals
from modelanvil.api.views import audit as audit_views
from modelanvil.compute import views as compute_views
from modelanvil.compute import home_views, phone_views
from modelanvil.api.views import annotation_views, labeling
from modelanvil.api.views import infrastructure_views
from modelanvil.api.views import context_lab_views
from modelanvil.api.views import health as api_health
from modelanvil.api.views import identity as identity_views
from modelanvil.api.views import jobs_artifacts as resource_views
from modelanvil.api.views import models_evals
from modelanvil.api.views import model_workspace, hub_connection, opencode_connection
from modelanvil.api.views import observability
from modelanvil.api.views import specialists, audio, tools, research
from modelanvil.api.views import plugins as plugin_views
from modelanvil.api.views import system_monitor as system_monitor_views
from modelanvil.api.views import recipes as recipe_views
from modelanvil.api.views import openapi as openapi_views
from modelanvil.api.views import rag_views, embeddings
from modelanvil.api.views import registries as registry_views
from modelanvil.api.views import release_views
from modelanvil.api.views import passports as passport_views
from modelanvil.api.views import run_detail_views
from modelanvil.api.views import training_views
from modelanvil.api.views import worker_artifacts as worker_artifact_views
from modelanvil.api.views import workers as worker_views
from modelanvil.data.bank import views as bank_views
from modelanvil.agent_access.urls import api_urlpatterns as agent_access_api
from modelanvil.live.views import LiveTicket

router = DefaultRouter()
router.register("research-sessions", research.ResearchViewSet, basename="research-session")
router.register("application-feedback", application_feedback.ApplicationFeedbackViewSet, basename="application-feedback")
router.register("compute-plugins", compute_views.PluginViewSet, basename="compute-plugin")
router.register("compute-allocations", compute_views.AllocationViewSet, basename="compute-allocation")
router.register("custom-runners", compute_views.FrontierRunnerViewSet, basename="custom-runner")
# Identity & Tenancy
router.register("tenants", identity_views.TenantViewSet, basename="tenant")
router.register("users", identity_views.UserViewSet, basename="user")
router.register("api-keys", identity_views.ApiKeyViewSet, basename="api-key")
router.register("memberships", identity_views.MembershipViewSet, basename="membership")
router.register("teams", identity_views.TeamViewSet, basename="team")
router.register("projects", identity_views.ProjectViewSet, basename="project")
router.register("team-memberships", identity_views.TeamMembershipViewSet, basename="team-membership")
router.register("project-memberships", identity_views.ProjectMembershipViewSet, basename="project-membership")
router.register("project-configs", identity_views.ProjectConfigViewSet, basename="project-config")
router.register("project-grants", identity_views.ProjectGrantViewSet, basename="project-grant")

# Data & Registries
router.register("data-sources", registry_views.DataSourceViewSet, basename="data-source")
router.register("source-snapshots", registry_views.SourceSnapshotViewSet, basename="source-snapshot")
router.register("runner-manifests", registry_views.RunnerManifestViewSet, basename="runner-manifest")
router.register("adapter-registry", registry_views.AdapterRegistryViewSet, basename="adapter-registry")
router.register("budget-policies", registry_views.BudgetPolicyViewSet, basename="budget-policy")
router.register("budget-reservations", registry_views.BudgetReservationViewSet, basename="budget-reservation")
router.register("usage-events", registry_views.UsageEventViewSet, basename="usage-event")
router.register("jobs", resource_views.JobViewSet, basename="job")
router.register("job-attempts", resource_views.JobAttemptViewSet, basename="job-attempt")
router.register("artifacts", resource_views.ArtifactViewSet, basename="artifact")
router.register("datasets", resource_views.DatasetViewSet, basename="dataset")
router.register("dataset-revisions", resource_views.DatasetRevisionViewSet, basename="dataset-revision")
router.register("dataset-bank", bank_views.DatasetBankViewSet, basename="dataset-bank")
router.register("audit", audit_views.AuditEventViewSet, basename="audit")
router.register("labeling-campaigns", annotation_views.CampaignViewSet, basename="labeling-campaign")
router.register("labeling-batches", annotation_views.BatchViewSet, basename="labeling-batch")
router.register("annotation-tasks", annotation_views.TaskViewSet, basename="annotation-task")
router.register("annotation-snapshots", annotation_views.SnapshotViewSet, basename="annotation-snapshot")
router.register("labeling-rooms", labeling.RoomViewSet, basename="labeling-room")
router.register("labeling-items", labeling.ItemViewSet, basename="labeling-item")
router.register("worker-pools", infrastructure_views.PoolViewSet, basename="worker-pool")
router.register("worker-inventory", infrastructure_views.WorkerViewSet, basename="worker-inventory")

# Models & Evaluations
router.register("models", models_evals.ModelViewSet, basename="model")
router.register("tools", tools.ToolsViewSet, basename="tools")
router.register("plugins", plugin_views.PluginViewSet, basename="plugin")
router.register("audio", audio.AudioViewSet, basename="audio")
router.register("specialists", specialists.SpecialistViewSet, basename="specialist")
router.register("recipes", recipe_views.RecipeViewSet, basename="recipe")
router.register("model-imports", model_workspace.ModelImportViewSet, basename="model-import")
router.register("chat-conversations", model_workspace.ConversationViewSet, basename="chat-conversation")
router.register("chat-comparisons", model_workspace.ComparisonViewSet, basename="chat-comparison")
router.register("chat-presets", model_workspace.PresetViewSet, basename="chat-preset")
router.register("deployments", model_workspace.DeploymentViewSet, basename="model-deployment")
router.register("compute-prices", training_views.ComputePriceViewSet, basename="compute-price")
router.register("chat-examples", model_workspace.ExampleViewSet, basename="chat-example")
router.register("captured-exchanges", model_workspace.CapturedExchangeViewSet, basename="captured-exchange")
router.register("conversation-test-sets", model_workspace.TestSetViewSet, basename="conversation-test-set")
router.register("failures", failure_inbox.FailureViewSet, basename="failure")
router.register("inference/models", model_workspace.InferenceViewSet, basename="inference-model")
router.register("model-versions", models_evals.ModelVersionViewSet, basename="model-version")
router.register("tokenizers", models_evals.TokenizerVersionViewSet, basename="tokenizer")
router.register("evaluation-suites", models_evals.EvaluationSuiteViewSet, basename="evaluation-suite")
router.register("evaluation-suite-versions", models_evals.EvaluationSuiteVersionViewSet, basename="evaluation-suite-version")
router.register("evaluation-runs", models_evals.EvaluationRunViewSet, basename="evaluation-run")

# Training & Alignment
router.register("training-runs", training_views.TrainingRunViewSet, basename="training-run")
router.register("alignment-runs", training_views.AlignmentRunViewSet, basename="alignment-run")

# RAG & Context Lab
router.register("embedding-candidates", embeddings.EmbeddingCandidateViewSet, basename="embedding-candidate")
router.register("embedding-spaces", embeddings.EmbeddingSpaceViewSet, basename="embedding-space")
router.register("embedding-builds", embeddings.EmbeddingBuildViewSet, basename="embedding-build")
router.register("knowledge-bases", rag_views.KnowledgeBaseViewSet, basename="knowledge-base")
router.register("index-versions", rag_views.IndexVersionViewSet, basename="index-version")
router.register("context-recipes", context_lab_views.ContextRecipeViewSet, basename="context-recipe")
router.register("context-recipe-versions", context_lab_views.ContextRecipeVersionViewSet, basename="context-recipe-version")
router.register("context-experiments", context_lab_views.ContextExperimentViewSet, basename="context-experiment")

# Releases & Serving
router.register("releases", release_views.ReleaseViewSet, basename="release")
router.register("release-versions", release_views.ReleaseVersionViewSet, basename="release-version")
router.register("serving-endpoints", release_views.ServingEndpointViewSet, basename="serving-endpoint")

urlpatterns = [
    path("labeling-media/<str:ticket>/", labeling.LabelMedia.as_view(), name="labeling-media"),
    path("pretraining-corpora/", continued_corpus.ContinuedCorpora.as_view()),
    path("system/resources/", system_monitor_views.SystemResources.as_view(), name="system-resources"),
    path("compute-support/", accelerator_support.OperationSupport.as_view()),
    path("home-computers/", home_views.HomeComputers.as_view(), name="home-computers"),
    path("home-computers/discover/", home_views.HomeComputerDiscover.as_view(), name="home-computers-discover"),
    path("home-computers/pair/", home_views.HomeComputerPair.as_view(), name="home-computers-pair"),
    path("home-computers/helper/", home_views.HomeHelperMode.as_view(), name="home-computers-helper"),
    path("home-computers/<uuid:computer_id>/", home_views.HomeComputerDetail.as_view(), name="home-computer-detail"),
    path("home-computers/phones/", phone_views.Phones.as_view(), name="phones"),
    path("home-computers/phones/link/", phone_views.PhoneLink.as_view(), name="phones-link"),
    path("home-computers/phones/pairing/", phone_views.PhonePairing.as_view(), name="phones-pairing"),
    path("home-computers/phones/<uuid:phone_id>/", phone_views.PhoneDetail.as_view(), name="phone-detail"),
    path('deployment-capabilities/', DeploymentCapabilities.as_view()),
    path('privacy/', privacy.ProjectPrivacy.as_view()),
    path('opencode-connection/', opencode_connection.OpenCodeConnection.as_view(), name='opencode-connection'),
    path('hub-connection/', hub_connection.HubConnection.as_view(), name='hub-connection'),
    path('hub-connection/models/', hub_connection.HubAccountModels.as_view(), name='hub-connection-models'),
    path('hub-datasets/inspect/', hub_connection.HubDatasetInspect.as_view(), name='hub-dataset-inspect'),
    path('hub-datasets/file/', hub_connection.HubDatasetFile.as_view(), name='hub-dataset-file'),
    path('training-runs/<uuid:run_id>/hub-publish/', hub_connection.TrainingRunHubPublish.as_view(), name='training-run-hub-publish'),
    path('privacy/clean-up/', privacy.CleanUp.as_view()),
    path('privacy/kept/', privacy.Kept.as_view()),
    path('privacy/coming-removals/', privacy.ComingRemovals.as_view()),
    path('privacy/diagnostics/', privacy.Diagnostics.as_view()),
    path('privacy/purge-measurements/', privacy.PurgeMeasurements.as_view()),
    path('activation/events/', activation.ActivationEvents.as_view()),
    path('activation/report/', activation.ActivationReport.as_view()),
    path("accounts/status/", accounts.AccountStatus.as_view()),
    path("capability-ledger/", capability_ledger.CapabilityLedger.as_view()),
    path("accounts/signup/", accounts.AccountSignUp.as_view()),
    path("accounts/signin/", accounts.AccountSignIn.as_view()),
    path("accounts/key/", accounts.BrowserKey.as_view()),
    path("accounts/signout/", accounts.AccountSignOut.as_view()),
    path("accounts/password-reset/", accounts.AccountPasswordReset.as_view()),
    path("accounts/password-reset/confirm/", accounts.AccountPasswordResetConfirm.as_view()),
    path("accounts/access/", accounts.AccountAccess.as_view()),
    path("accounts/preferences/", accounts.AccountPreferences.as_view()),
    path("live/ticket/", LiveTicket.as_view(), name="live-ticket"),
    path("accounts/invitations/", accounts.AccountInvite.as_view()),
    path("accounts/invitations/<uuid:invitation_id>/", accounts.AccountInviteRevoke.as_view()),
    path("accounts/invitations/accept/", accounts.AccountInviteAccept.as_view()),
    path("desktop/training-runtime/", desktop_views.DesktopTrainingRuntime.as_view()),
    path("desktop/backup/", desktop_views.DesktopBackup.as_view()),
    path("desktop/files/", desktop_views.ModelFiles.as_view()),
    path("desktop/sign-in/", desktop_views.DesktopSignIn.as_view()),
    path("desktop/key/", desktop_views.DesktopKey.as_view()),
    path("desktop/workers/", desktop_views.DesktopWorkers.as_view()),
    path("fine-tuning/options/", guided_training.GuidedOptions.as_view()),
    path("fine-tuning/starter-model/", guided_training.StarterModel.as_view()),
    path("fine-tuning/setup/", guided_training.GuidedSetup.as_view()),
    path("fine-tuning/preview/", guided_training.GuidedPreview.as_view()),
    path("fine-tuning/inspect-source/", guided_training.GuidedSourceInspect.as_view()),
    path("fine-tuning/drop-rows/", guided_training.GuidedSourceDropRows.as_view()),
    path("model-specs/draft/", model_specs.ModelSpecDraft.as_view()),
    path("built-models/", built_models.BuiltModels.as_view()),
    path("built-models/<uuid:model_id>/", built_models.BuiltModelDetail.as_view()),
    path("built-models/<uuid:model_id>/join/", built_models.BuiltModelJoin.as_view()),
    path("built-models/<uuid:model_id>/fixes/", next_versions.ModelFixes.as_view()),
    path("built-models/<uuid:model_id>/fixes/<uuid:example_id>/", next_versions.ModelFixDetail.as_view()),
    path("built-models/<uuid:model_id>/next-version/", next_versions.NextVersion.as_view()),
    path("built-models/<uuid:model_id>/next-version/preview/", next_versions.NextVersionPreview.as_view()),
    path("model-builds/", model_builds.ModelBuilds.as_view()),
    path("build-notices/", model_builds.BuildNotices.as_view()),
    path("model-builds/examples/report/", model_builds.BuildExamplesReport.as_view()),
    path("model-builds/examples/edit/", model_builds.BuildExamplesEdit.as_view()),
    path("model-builds/test-versions/", model_builds.BlindTestVersions.as_view()),
    path("model-builds/<uuid:build_id>/", model_builds.ModelBuildDetail.as_view()),
    path("model-builds/<uuid:build_id>/approve/", model_builds.ModelBuildApprove.as_view()),
    path("model-builds/<uuid:build_id>/test-cases/", model_builds.ModelBuildTestCases.as_view()),
    path("model-builds/<uuid:build_id>/test-cases/<str:case_id>/", model_builds.ModelBuildTestCase.as_view()),
    path("model-builds/<uuid:build_id>/resume/", model_builds.ModelBuildResume.as_view()),
    path("model-builds/<uuid:build_id>/deploy/", model_builds.ModelBuildDeploy.as_view()),
    path("model-builds/<uuid:build_id>/use/", next_versions.ModelBuildUse.as_view()),
    path("model-builds/<uuid:build_id>/keep/", next_versions.ModelBuildKeep.as_view()),
    path("model-builds/<uuid:build_id>/compare/", next_versions.ModelBuildCompare.as_view()),
    path("datasets/<uuid:target>/deletion/", removals.DatasetDeletion.as_view()),
    path("projects/<uuid:target>/deletion/", removals.ProjectDeletion.as_view()),
    path("model-builds/<uuid:build_id>/deletion/", model_builds.ModelBuildDeletion.as_view()),
    path("model-builds/<uuid:build_id>/cancel/", model_builds.ModelBuildCancel.as_view()),
    path('build/', api_health.build, name='api-build'),
    path('updates/', api_health.updates, name='api-updates'),
    path('updates/desktop/', api_health.desktop_update, name='api-updates-desktop'),
    path("observability/logs/", observability.LogsView.as_view(), name="observability-logs"),
    path("observability/inference/", observability.InferenceMetricsView.as_view(), name="observability-inference"),
    path("observability/timeline/", observability.TimelineView.as_view(), name="observability-timeline"),
    path("inference/models", model_workspace.InferenceViewSet.as_view({'get': 'list'}), name="local-inference-models"),
    path("inference/chat/completions", model_workspace.InferenceViewSet.as_view({'post': 'completions'}), name="local-chat-completions"),
    path("health/", api_health.health, name="api-health"),
    path("openapi.json", openapi_views.openapi_spec, name="api-openapi"),
    path("workers/artifact-grants/", worker_artifact_views.issue, name="worker-artifact-grant-issue"),
    path("workers/artifact-grants/discover/", worker_artifact_views.discover,
         name="worker-artifact-grant-discover"),
    path("workers/artifact-grants/<uuid:grant_id>/revoke/", worker_artifact_views.revoke,
         name="worker-artifact-grant-revoke"),
    path("workers/artifact-grants/<uuid:grant_id>/download/", worker_artifact_views.download,
         name="worker-artifact-download"),
    path("agent-access/", include(agent_access_api)),
    path("workers/", include(worker_views.urls)),
    path("", include(run_detail_views.urlpatterns)),
    path("", include(passport_views.urlpatterns)),
    path("", include(router.urls)),
]
