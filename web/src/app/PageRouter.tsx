import React from 'react';
import { Button, Notice } from '../components/ui';
import { t } from '../i18n';
import type { Project } from '../api/resources';
import type { parseResourceRoute } from '../api/resource-routes';
import type { parseRunRoute } from '../api/runs';
import type { Page } from './navigation';

const ResourceDetailPage = React.lazy(() => import('../pages/ResourceDetailPage').then((m) => ({ default: m.ResourceDetailPage })));
const DatasetsPage = React.lazy(() => import('../pages/DatasetsPage').then((m) => ({ default: m.DatasetsPage })));
const DatasetBankPage = React.lazy(() => import('../pages/DatasetBankPage').then((m) => ({ default: m.DatasetBankPage })));
const WorkflowsPage = React.lazy(() => import('../pages/WorkflowsPage').then((m) => ({ default: m.WorkflowsPage })));
const BudgetsPage = React.lazy(() => import('../pages/BudgetsPage').then((m) => ({ default: m.BudgetsPage })));
const ModelsPage = React.lazy(() => import('../pages/ModelsPage').then((m) => ({ default: m.ModelsPage })));
const ChatPage = React.lazy(() => import('../pages/ChatPage').then((m) => ({ default: m.ChatPage })));
const SpecialistsPage = React.lazy(() => import('../pages/SpecialistsPage').then((m) => ({ default: m.SpecialistsPage })));
const AudioPage = React.lazy(() => import('../pages/AudioPage').then((m) => ({ default: m.AudioPage })));
const RecipesPage = React.lazy(() => import('../pages/RecipesPage').then((m) => ({ default: m.RecipesPage })));
const TrainingPage = React.lazy(() => import('../pages/TrainingPage').then((m) => ({ default: m.TrainingPage })));
const ClusterExplorerPage = React.lazy(() => import('../pages/ClusterExplorerPage').then((m) => ({ default: m.ClusterExplorerPage })));
const ContextLabPage = React.lazy(() => import('../pages/ContextLabPage').then((m) => ({ default: m.ContextLabPage })));
const ReleasesPage = React.lazy(() => import('../pages/ReleasesPage').then((m) => ({ default: m.ReleasesPage })));
const GetStartedPage = React.lazy(() => import('../pages/GetStartedPage').then((m) => ({ default: m.GetStartedPage })));
const OverviewPage = React.lazy(() => import('../pages/OverviewPage').then((m) => ({ default: m.OverviewPage })));
const AuditPage = React.lazy(() => import('../pages/AuditPage').then((m) => ({ default: m.AuditPage })));
const LabelPage = React.lazy(() => import('../pages/LabelPage').then((m) => ({ default: m.LabelPage })));
const AnnotationPage = React.lazy(() => import('../pages/AnnotationPage').then((m) => ({ default: m.AnnotationPage })));
const EvaluationPage = React.lazy(() => import('../pages/EvaluationPage').then((m) => ({ default: m.EvaluationPage })));
const AlignmentPage = React.lazy(() => import('../pages/AlignmentPage').then((m) => ({ default: m.AlignmentPage })));
const InfrastructurePage = React.lazy(() => import('../pages/InfrastructurePage').then((m) => ({ default: m.InfrastructurePage })));
const PluginsPage = React.lazy(() => import('../pages/PluginsPage').then((m) => ({ default: m.PluginsPage })));
const ObservabilityPage = React.lazy(() => import('../pages/ObservabilityPage').then((m) => ({ default: m.ObservabilityPage })));
const InboxPage = React.lazy(() => import('../pages/InboxPage').then((m) => ({ default: m.InboxPage })));
const BuiltModelPage = React.lazy(() => import('../pages/BuiltModelPage').then((m) => ({ default: m.BuiltModelPage })));
const RunDetailPage = React.lazy(() => import('../pages/RunDetailPage').then((m) => ({ default: m.RunDetailPage })));

type StandardPageComponent = React.ComponentType<{ token: string; refreshKey: number }>;

const STANDARD_PAGES: Partial<Record<Page, StandardPageComponent>> = {
  Label: LabelPage,
  Annotation: AnnotationPage,
  Evaluation: EvaluationPage,
  Inbox: InboxPage,
  Alignment: AlignmentPage,
  Infrastructure: InfrastructurePage,
  Workflows: WorkflowsPage,
  Budgets: BudgetsPage,
  Models: ModelsPage,
  'Model Detail': BuiltModelPage,
  Chat: ChatPage,
  Recipes: RecipesPage,
  Specialists: SpecialistsPage,
  Audio: AudioPage,
  Training: TrainingPage,
  RAG: ClusterExplorerPage,
  'Context Lab': ContextLabPage,
  Releases: ReleasesPage,
  Plugins: PluginsPage,
  Audit: AuditPage,
  Observability: ObservabilityPage,
};

interface PageRouterProps {
  active: Page;
  token: string;
  activeProjectId: string | null;
  activeProject: Project | null;
  loadingScope: boolean;
  pageRefreshKey: number;
  datasetRefreshKey: number;
  liveTick: number;
  resourceRoute: ReturnType<typeof parseResourceRoute>;
  runRoute: ReturnType<typeof parseRunRoute>;
  onNavigate: (page: Page) => void;
  onDatasetImportSuccess: () => void;
  onOpenConnection: () => void;
  onProjectCreated: (project: Project) => void;
  onPrerequisiteAdded: () => void;
  onCreateProject: () => void;
}

export function PageRouter({
  active,
  token,
  activeProjectId,
  activeProject,
  loadingScope,
  pageRefreshKey,
  datasetRefreshKey,
  liveTick,
  resourceRoute,
  runRoute,
  onNavigate,
  onDatasetImportSuccess,
  onOpenConnection,
  onProjectCreated,
  onPrerequisiteAdded,
  onCreateProject,
}: PageRouterProps) {
  if (loadingScope) return <p role="status">{t('shell.loadingScope')}</p>;

  const scopeKey = `${token}-${activeProjectId}`;

  if (active === 'Resource Detail') {
    return resourceRoute ? (
      <ResourceDetailPage
        key={`${scopeKey}-${resourceRoute.kind}-${resourceRoute.id}`}
        token={token}
        kind={resourceRoute.kind}
        id={resourceRoute.id}
        refreshKey={pageRefreshKey}
      />
    ) : (
      <p role="alert">{t('shell.invalidResource')}</p>
    );
  }

  if (active === 'Run Detail') {
    return runRoute ? (
      <RunDetailPage
        key={`${scopeKey}-${runRoute.kind}-${runRoute.id}`}
        token={token}
        refreshKey={pageRefreshKey}
        kind={runRoute.kind}
        runId={runRoute.id}
      />
    ) : (
      <Notice className="notice">
        <span>{t('shell.noRunId')}</span>
        <Button onClick={() => onNavigate('Workflows')}>{t('shell.goToWorkflows')}</Button>
      </Notice>
    );
  }

  if (active === 'Dataset Bank') {
    return (
      <DatasetBankPage
        key={scopeKey}
        token={token}
        refreshKey={pageRefreshKey}
        onImportSuccess={onDatasetImportSuccess}
      />
    );
  }

  if (active === 'Datasets') {
    return <DatasetsPage key={scopeKey} token={token} refreshKey={datasetRefreshKey + liveTick} />;
  }

  if (active === 'Get Started') {
    return (
      <GetStartedPage
        key={scopeKey}
        token={token}
        refreshKey={pageRefreshKey}
        onNavigate={(page) => onNavigate(page as Page)}
      />
    );
  }

  const StandardPage = STANDARD_PAGES[active];
  if (StandardPage) {
    return <StandardPage key={scopeKey} token={token} refreshKey={pageRefreshKey} />;
  }

  return (
    <OverviewPage
      key={scopeKey}
      token={token}
      refreshKey={pageRefreshKey}
      activeProject={activeProject}
      onNavigate={(page) => onNavigate(page as Page)}
      onOpenConnection={onOpenConnection}
      onProjectCreated={onProjectCreated}
      onPrerequisiteAdded={onPrerequisiteAdded}
      onCreateProject={onCreateProject}
    />
  );
}
