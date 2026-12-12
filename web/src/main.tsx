import { ProjectSwitcher } from './components/ProjectSwitcher';
import { applyFunAttribute } from './components/delight/useFun';
import { Button, Dialog, Field, Notice, PageHeader, WorkspaceHeader } from './components/ui';
import { PrivacySettings } from './components/PrivacySettings';
import { LocalMeasurements } from './components/LocalMeasurements';
import { Welcome } from './components/Welcome';
import { ReviewAccess } from './components/Access';
import { parseResourceRoute } from './api/resource-routes';
import { DraftScope } from './components/Draft';
import { ScreenBoundary } from './components/ScreenBoundary';
import { NavigationRail } from './components/NavigationRail';
import { SettingsMenu } from './components/SettingsMenu';
import { ConnectApps } from './components/ConnectApps';
import { KeyboardShortcuts } from './components/KeyboardShortcuts';
import { announce } from './components/primitives';
import { applyLocale, t, useLocale, type MessageKey } from './i18n';
import { ConnectAgentsPanel, type ConnectTab } from './components/AgentConnections';
import { AgentConsent } from './components/AgentConsent';
import { PENDING_KEY, agentRequestFromHash, remoteServerReturn } from './api/agent-access';
import React from 'react';
import { createRoot } from 'react-dom/client';
import { Activity, BookOpen, CheckCheck, CircleDollarSign, Compass, Database, FileCode, Flame, Inbox as InboxIcon, Layers3, Library, Menu as MenuIcon, MessageSquare, Package, Puzzle, Rocket, Scale, ScanText, ScrollText, Server, Tags, Workflow, X, Mic, Sparkles, Moon, Sun, Rows3 } from 'lucide-react';
import './design-system/index.css';
import './app.css';
import { WorkspaceSearch } from './components/WorkspaceSearch';
import { JourneyNav } from './components/JourneyNav';
import { ActiveJobs } from './components/ActiveJobs';
import { SystemMonitor } from './components/SystemMonitor';
import { startActivation } from './api/activation';
import { BuildIdentity } from './components/BuildIdentity';
import { UpdateBanner } from './components/UpdateBanner';
import { apiPage, apiRequest, errorMessage, setActiveProjectId } from './api/client';
import { CreateProjectModal } from './components/PrerequisiteModals';
import { allResources } from './api/resources';
import type { Project } from './api/resources';
import { parseRunRoute } from './api/runs';
import { firstRunFinished } from './api/first-run';
import { LiveCanvas, LiveChanges, LivePresence, useLiveTeam } from './components/LiveTeam';

const ResourceDetailPage = React.lazy(() => import('./pages/ResourceDetailPage').then(module => ({ default: module.ResourceDetailPage })));
const DatasetsPage = React.lazy(() => import('./pages/DatasetsPage').then(module => ({ default: module.DatasetsPage })));
const DatasetBankPage = React.lazy(() => import('./pages/DatasetBankPage').then(module => ({ default: module.DatasetBankPage })));
const WorkflowsPage = React.lazy(() => import('./pages/WorkflowsPage').then(module => ({ default: module.WorkflowsPage })));
const BudgetsPage = React.lazy(() => import('./pages/BudgetsPage').then(module => ({ default: module.BudgetsPage })));
const ModelsPage = React.lazy(() => import('./pages/ModelsPage').then(module => ({ default: module.ModelsPage })));
const ChatPage = React.lazy(() => import('./pages/ChatPage').then(module => ({ default: module.ChatPage })));
const SpecialistsPage = React.lazy(() => import('./pages/SpecialistsPage').then(module => ({ default: module.SpecialistsPage })));
const AudioPage = React.lazy(() => import('./pages/AudioPage').then(module => ({ default: module.AudioPage })));
const RecipesPage = React.lazy(() => import('./pages/RecipesPage').then(module => ({ default: module.RecipesPage })));
const TrainingPage = React.lazy(() => import('./pages/TrainingPage').then(module => ({ default: module.TrainingPage })));
const ClusterExplorerPage = React.lazy(() => import('./pages/ClusterExplorerPage').then(module => ({ default: module.ClusterExplorerPage })));
const ContextLabPage = React.lazy(() => import('./pages/ContextLabPage').then(module => ({ default: module.ContextLabPage })));
const ReleasesPage = React.lazy(() => import('./pages/ReleasesPage').then(module => ({ default: module.ReleasesPage })));
const GetStartedPage = React.lazy(() => import('./pages/GetStartedPage').then(module => ({ default: module.GetStartedPage })));
const OverviewPage = React.lazy(() => import('./pages/OverviewPage').then(module => ({ default: module.OverviewPage })));
const AuditPage = React.lazy(() => import('./pages/AuditPage').then(module => ({ default: module.AuditPage })));
const AnnotationPage = React.lazy(() => import('./pages/AnnotationPage').then(module => ({ default: module.AnnotationPage })));
const EvaluationPage = React.lazy(() => import('./pages/EvaluationPage').then(module => ({ default: module.EvaluationPage })));
const AlignmentPage = React.lazy(() => import('./pages/AlignmentPage').then(module => ({ default: module.AlignmentPage })));
const InfrastructurePage = React.lazy(() => import('./pages/InfrastructurePage').then(module => ({ default: module.InfrastructurePage })));
const PluginsPage = React.lazy(() => import('./pages/PluginsPage').then(module => ({ default: module.PluginsPage })));
const ObservabilityPage = React.lazy(() => import('./pages/ObservabilityPage').then(module => ({ default: module.ObservabilityPage })));
const InboxPage = React.lazy(() => import('./pages/InboxPage').then(module => ({ default: module.InboxPage })));
const RunDetailPage = React.lazy(() => import('./pages/RunDetailPage').then(module => ({ default: module.RunDetailPage })));



type Page =
  | 'Overview'
  | 'Get Started'
  | 'Dataset Bank'
  | 'Datasets'
  | 'Annotation'
  | 'Evaluation'
  | 'Inbox'
  | 'Alignment'
  | 'Infrastructure'
  | 'Models'
  | 'Chat'
  | 'Specialists'
  | 'Audio'
  | 'Recipes'
  | 'Training'
  | 'Workflows'
  | 'RAG'
  | 'Context Lab'
  | 'Releases'
  | 'Budgets'
  | 'Plugins'
  | 'Audit'
  | 'Observability'
  | 'Run Detail'
  | 'Resource Detail';

const pages: { name: Page; icon: React.ElementType; endpoint: string; slug?: string }[] = [
  { name: 'Overview', icon: Activity, endpoint: '/api/v1/health/' },
  { name: 'Get Started', icon: Sparkles, endpoint: '/api/v1/health/' },
  { name: 'Dataset Bank', icon: Library, endpoint: '/api/v1/dataset-bank/sources/' },
  { name: 'Datasets', icon: Database, endpoint: '/api/v1/datasets/' },
  { name: 'Annotation', icon: Tags, endpoint: '/api/v1/labeling-campaigns/' },
  { name: 'Models', icon: Package, endpoint: '/api/v1/models/' },
  { name: 'Chat', icon: MessageSquare, endpoint: '/api/v1/inference/models/' },
  { name: 'Specialists', icon: ScanText, endpoint: '/api/v1/specialists/' },
  { name: 'Audio', icon: Mic, endpoint: '/api/v1/audio/' },
  { name: 'Recipes', icon: BookOpen, endpoint: '/api/v1/recipes/' },
  { name: 'Training', icon: Flame, endpoint: '/api/v1/training-runs/' },
  { name: 'Alignment', icon: Scale, endpoint: '/api/v1/alignment-runs/' },
  { name: 'Evaluation', icon: CheckCheck, endpoint: '/api/v1/evaluation-runs/' },
  { name: 'Inbox', icon: InboxIcon, endpoint: '/api/v1/failures/summary/' },
  { name: 'Workflows', icon: Workflow, endpoint: '/api/v1/jobs/' },
  { name: 'RAG', icon: Compass, endpoint: '/api/v1/knowledge-bases/' },
  { name: 'Context Lab', icon: FileCode, endpoint: '/api/v1/context-recipes/' },
  { name: 'Releases', icon: Rocket, endpoint: '/api/v1/serving-endpoints/' },
  { name: 'Infrastructure', icon: Server, endpoint: '/api/v1/worker-pools/' },
  { name: 'Budgets', icon: CircleDollarSign, endpoint: '/api/v1/budget-policies/' },
  { name: 'Plugins', icon: Puzzle, endpoint: '/api/v1/plugins/' },
  { name: 'Audit', icon: Layers3, endpoint: '/api/v1/audit/' },
  { name: 'Observability', icon: ScrollText, endpoint: '/api/v1/observability/logs/' },
  // Reached only through a run deep link; it renders in no navigation group.
  { name: 'Resource Detail', icon: Database, endpoint: '/api/v1/model-versions/', slug: 'resources' },
  { name: 'Run Detail', icon: Workflow, endpoint: '/api/v1/jobs/', slug: 'runs' },
];

function slugFor(name: Page): string {
  return pages.find((page) => page.name === name)?.slug ?? name.toLowerCase().replaceAll(' ', '-');
}

/** Rail and title text come from the translation catalog, keyed by slug. Page names and #slugs stay English so deep links keep working. */
function navigationLabel(name: Page): string {
  return t(`nav.${slugFor(name)}` as MessageKey);
}

function pageTitle(name: Page): string {
  if (name === 'Overview') return t('title.overview');
  if (name === 'RAG') return t('title.rag');
  return navigationLabel(name);
}

function pageDescription(name: Page): string {
  return t(`desc.${slugFor(name)}` as MessageKey);
}

const navigationGroups: { label: string; key: MessageKey; names: Page[] }[] = [
  { label: 'Workspace', key: 'navgroup.workspace', names: ['Overview', 'Datasets', 'Models', 'Training', 'Evaluation', 'Inbox', 'Releases', 'Audit', 'Chat'] },
  { label: 'Data', key: 'navgroup.data', names: ['Annotation', 'Dataset Bank', 'Recipes'] },
  { label: 'Develop', key: 'navgroup.develop', names: ['Audio', 'Specialists', 'Alignment'] },
  { label: 'Context', key: 'navgroup.context', names: ['RAG', 'Context Lab'] },
  { label: 'Operations', key: 'navgroup.operations', names: ['Workflows', 'Observability', 'Infrastructure', 'Budgets', 'Plugins'] },
];

/** The main small-model journey, in order. Each page shows it under its title with a link to the next step. */
const journeySteps: { page: Page; key: MessageKey }[] = [
  { page: 'Models', key: 'journey.model' },
  { page: 'Datasets', key: 'journey.data' },
  { page: 'Training', key: 'journey.fineTune' },
  { page: 'Evaluation', key: 'journey.evaluate' },
  { page: 'Releases', key: 'journey.release' },
];

const reviewNavigation: { label: string; key: MessageKey; names: Page[] }[] = [
  { label: 'Workspace', key: 'navgroup.workspace', names: ['Overview', 'Annotation', 'Evaluation', 'Releases'] },
];


/** Command palette actions: the common next steps of the model journey, plus display settings. Only pages this person can open appear. */
function paletteActions(visible: Page[], go: (page: Page) => void) {
  const dark = document.documentElement.dataset.theme === 'dark';
  const comfortable = document.documentElement.dataset.density === 'comfortable';
  const journey: { id: string; label: string; description: string; keywords: string; icon: React.ElementType; page: Page }[] = [
    { id: 'action:fine-tune', label: t('action.fineTune'), description: t('action.fineTune.desc'), keywords: 'train sft lora adapter', icon: Flame, page: 'Training' },
    { id: 'action:dataset', label: t('action.dataset'), description: t('action.dataset.desc'), keywords: 'import data jsonl csv examples', icon: Database, page: 'Datasets' },
    { id: 'action:model', label: t('action.model'), description: t('action.model.desc'), keywords: 'download import register weights', icon: Package, page: 'Models' },
    { id: 'action:chat', label: t('action.chat'), description: t('action.chat.desc'), keywords: 'playground prompt test reply', icon: MessageSquare, page: 'Chat' },
    { id: 'action:evaluate', label: t('action.evaluate'), description: t('action.evaluate.desc'), keywords: 'evaluate benchmark score accuracy', icon: CheckCheck, page: 'Evaluation' },
    { id: 'action:release', label: t('action.release'), description: t('action.release.desc'), keywords: 'deploy ship gate approve', icon: Rocket, page: 'Releases' },
  ];
  const set = (key: string, value: string, event: string) => { localStorage.setItem(key, value); window.dispatchEvent(new CustomEvent(event, { detail: value })); };
  return [
    ...journey.filter((item) => visible.includes(item.page)).map(({ page, ...item }) => ({ ...item, run: () => go(page) })),
    { id: 'action:theme', label: t(dark ? 'action.themeLight' : 'action.themeDark'), description: t('action.theme.desc'), keywords: 'appearance mode dark light', icon: dark ? Sun : Moon, run: () => set('modelanvil_theme', dark ? 'light' : 'dark', 'modelanvil:theme') },
    { id: 'action:density', label: t(comfortable ? 'action.densityCompact' : 'action.densityComfortable'), description: t('action.density.desc'), keywords: 'spacing compact comfortable rows', icon: Rows3, run: () => set('modelanvil_density', comfortable ? 'compact' : 'comfortable', 'modelanvil:density') },
  ];
}

/** The rail item that represents a route, including the URL-only detail routes. */
function navigationTarget(active: Page, runRoute: ReturnType<typeof parseRunRoute>, resourceRoute: ReturnType<typeof parseResourceRoute>): Page {
  if (active === 'Resource Detail') return resourceRoute?.kind === 'model-version' ? 'Models' : 'Datasets';
  if (active === 'Run Detail') return runRoute?.kind === 'training' ? 'Training' : runRoute?.kind === 'evaluation' ? 'Evaluation' : 'Workflows';
  return active;
}

function currentPage(): Page {
  const slug = window.location.hash.slice(1).split('?')[0].split('/')[0];
  return pages.find((p) => (p.slug ?? p.name.toLowerCase().replaceAll(' ', '-')) === slug)?.name || 'Overview';
}

interface Organization {
  tenant_id: string;
  name: string;
}

interface OrganizationConnection {
  organization: Organization;
  token: string;
}

export function App() {
  const locale = useLocale();
  const [active, setActive] = React.useState<Page>(currentPage);
  const [resourceRoute, setResourceRoute] = React.useState(() => parseResourceRoute(window.location.hash));
  const [runRoute, setRunRoute] = React.useState(() => parseRunRoute(window.location.hash));
  const selectedNavigation = navigationTarget(active, runRoute, resourceRoute);
  const [advancedNavigation, setAdvancedNavigation] = React.useState(() => selectedNavigation !== 'Get Started' && !navigationGroups[0].names.includes(selectedNavigation));
  // The advanced groups open for their own pages and close again when the user returns to the workspace group.
  React.useEffect(() => { setAdvancedNavigation(selectedNavigation !== 'Get Started' && !navigationGroups[0].names.includes(selectedNavigation)); }, [selectedNavigation]);
  const [token, setTokenState] = React.useState<string>(
    () => localStorage.getItem('modelanvil_token') ?? ''
  );
  const [draftToken, setDraftToken] = React.useState(token);
  const [datasetRefreshKey, setDatasetRefreshKey] = React.useState(0);
  const [refreshKey, setRefreshKey] = React.useState(0);
  const [, setGuideVersion] = React.useState(0);
  React.useEffect(() => {
    const onGuide = () => setGuideVersion(value => value + 1);
    window.addEventListener('modelanvil:first-run', onGuide);
    return () => window.removeEventListener('modelanvil:first-run', onGuide);
  }, []);
  const [apiStatus, setApiStatus] = React.useState('Checking API');

  // Organization connection state
  const [organizationConnection, setOrganizationConnection] =
    React.useState<OrganizationConnection | null>(null);
  const [organizationConnections, setOrganizationConnections] = React.useState<
    OrganizationConnection[]
  >([]);
  const [organizationLoading, setOrganizationLoading] = React.useState(true);
  const [connectionBusy, setConnectionBusy] = React.useState(false);
  const [connectionError, setConnectionError] = React.useState<string | null>(null);

  // Explicit project scope state
  const [projects, setProjects] = React.useState<Project[]>([]);
  const [activeProjectId, setActiveProjectIdState] = React.useState<string | null>(() =>
    localStorage.getItem('modelanvil_active_project')
  );
  const [projectLoading, setProjectLoading] = React.useState(true);
  const [showCreateProjectModal, setShowCreateProjectModal] = React.useState(false);
  const [workspaceSettingsOpen, setWorkspaceSettingsOpen] = React.useState(false);
  const [connectAppsOpen, setConnectAppsOpen] = React.useState(false);
  const [shortcutsOpen, setShortcutsOpen] = React.useState(false);
  const [connectAgentsOpen, setConnectAgentsOpen] = React.useState(() => window.location.hash === '#settings/agents' || !!remoteServerReturn(window.location.hash));
  // Coming back from an MCP server's sign-in page lands on #settings/mcp-servers?connected=… or ?error=….
  const [serverReturn, setServerReturn] = React.useState(() => remoteServerReturn(window.location.hash));
  const [connectTab, setConnectTab] = React.useState<ConnectTab>(() => remoteServerReturn(window.location.hash) ? 'servers' : 'agents');
  // An agent's sign-in lands on #authorize-agent?request=…; keep it through sign-in, which changes the hash.
  const [agentRequest, setAgentRequest] = React.useState<string | null>(() => {
    const fromHash = agentRequestFromHash(window.location.hash);
    try {
      if (fromHash) sessionStorage.setItem(PENDING_KEY, fromHash);
      return fromHash ?? sessionStorage.getItem(PENDING_KEY);
    } catch { return fromHash; }
  });

  const currentOrganization =
    organizationConnection?.token === token ? organizationConnection.organization : null;
  const tenantName =
    currentOrganization?.name ||
    (organizationLoading ? t('shell.loadingOrganization') : t('shell.organizationUnavailable'));
  const activeProject = projects.find((p) => p.id === activeProjectId) || null;

  const [navigationOpen, setNavigationOpen] = React.useState(false);
  const menuButton = React.useRef<HTMLButtonElement>(null);
  const connectionDialog = React.useRef<HTMLDialogElement>(null);
  const connectionRequest = React.useRef<AbortController | null>(null);

  React.useEffect(() => () => connectionRequest.current?.abort(), []);

  React.useEffect(() => {
    if (!token || !activeProjectId || !currentOrganization || projectLoading || organizationLoading) return;
    return startActivation(token, activeProjectId);
  }, [token, activeProjectId, currentOrganization?.tenant_id, projectLoading, organizationLoading]);

  React.useEffect(() => {
    if (!navigationOpen) return;
    document.querySelector<HTMLButtonElement>('.navigation-rail [aria-current="page"]')?.focus();
    const close = (event: KeyboardEvent) => {
      if (event.key === 'Escape') { setNavigationOpen(false); menuButton.current?.focus(); }
    };
    const media = window.matchMedia('(min-width: 1025px)');
    const resized = () => { if (media.matches) setNavigationOpen(false); };
    window.addEventListener('keydown', close);
    media.addEventListener('change', resized);
    return () => { window.removeEventListener('keydown', close); media.removeEventListener('change', resized); };
  }, [navigationOpen]);

  // Fetch organization for the active token
  React.useEffect(() => {
    const controller = new AbortController();
    if (!token) { setOrganizationLoading(false); setOrganizationConnection(null); return; }
    setOrganizationLoading(true);
    apiPage<Organization>('/api/v1/tenants/', token, controller.signal)
      .then((page) => {
        if (controller.signal.aborted) return;
        const organization = page.results[0];
        if (!organization) throw new Error('No organization is available for this API key.');
        const connection = { organization, token };
        setOrganizationConnection(connection);
        setOrganizationConnections((current) => [
          ...current.filter((c) => c.organization.tenant_id !== organization.tenant_id),
          connection,
        ]);
      })
      .catch(() => {
        if (!controller.signal.aborted) setOrganizationConnection(null);
      })
      .finally(() => {
        if (!controller.signal.aborted) setOrganizationLoading(false);
      });
    return () => controller.abort();
  }, [token, refreshKey]);

  // Fetch projects for the active tenant
  React.useEffect(() => {
    const controller = new AbortController();
    if (!token) { setProjectLoading(false); setProjects([]); return; }
    setProjectLoading(true);
    allResources<Project>('/api/v1/projects/', token, controller.signal).then(results => ({ results }))
      .then((page) => {
        if (controller.signal.aborted) return;
        setProjects(page.results);
        const saved = localStorage.getItem('modelanvil_active_project');
        const matched = page.results.find((p) => p.id === saved);
        if (matched) {
          setActiveProjectIdState(matched.id);
          setActiveProjectId(matched.id);
        } else if (page.results.length > 0) {
          setActiveProjectIdState(page.results[0].id);
          setActiveProjectId(page.results[0].id);
          localStorage.setItem('modelanvil_active_project', page.results[0].id);
        } else {
          setActiveProjectIdState(null);
          setActiveProjectId(null);
        }
      })
      .catch(() => {
        if (!controller.signal.aborted) {
          setProjects([]);
          setActiveProjectIdState(null);
          setActiveProjectId(null);
        }
      })
      .finally(() => {
        if (!controller.signal.aborted) setProjectLoading(false);
      });
    return () => controller.abort();
  }, [token, refreshKey]);

  React.useEffect(() => {
    const onHashChange = () => {
      const request = agentRequestFromHash(window.location.hash);
      if (request) { try { sessionStorage.setItem(PENDING_KEY, request); } catch { /* storage blocked */ } setAgentRequest(request); }
      if (window.location.hash === '#settings/agents') { setConnectTab('agents'); setConnectAgentsOpen(true); }
      const returned = remoteServerReturn(window.location.hash);
      if (returned) { setServerReturn(returned); setConnectTab('servers'); setConnectAgentsOpen(true); }
      setRunRoute(parseRunRoute(window.location.hash));
      setResourceRoute(parseResourceRoute(window.location.hash));
      setActive(currentPage());
    };
    window.addEventListener('hashchange', onHashChange);
    return () => window.removeEventListener('hashchange', onHashChange);
  }, []);

  // A client-side page change is silent to screen readers; say where the user landed (not on first load).
  const announcedPage = React.useRef<Page | null>(null);
  React.useEffect(() => {
    if (announcedPage.current && announcedPage.current !== active) announce(t('nav.pageAnnouncement', { page: pageTitle(active) }));
    announcedPage.current = active;
  }, [active]);

  React.useEffect(() => {
    document.title = active === 'Run Detail' && runRoute
      ? `${t('nav.runs')} · ModelAnvil`
      : `${navigationLabel(active)} · ModelAnvil`;
  }, [active, runRoute, locale]);

  React.useEffect(() => {
    const controller = new AbortController();
    fetch('/api/v1/health/', { signal: controller.signal })
      .then(async (response) => {
        const body = await response.json();
        if (!controller.signal.aborted)
          setApiStatus(response.ok && body.status === 'ok' ? 'API connected' : 'API unavailable');
      })
      .catch(() => {
        if (!controller.signal.aborted) setApiStatus('API unavailable');
      });
    return () => controller.abort();
  }, [refreshKey]);

  function load(page: Page) {
    setActive(page);
    setNavigationOpen(false);
    // Wait for the rail to close: the content is inert until then and cannot take focus.
    if (navigationOpen) requestAnimationFrame(() => document.getElementById('workspace-content')?.focus());
    window.scrollTo(0, 0);
    window.location.hash = slugFor(page);
    if (page === 'Datasets') setDatasetRefreshKey((value) => value + 1);
  }

  function refresh() {
    setRefreshKey((value) => value + 1);
    setDatasetRefreshKey((value) => value + 1);
  }

  function openConnection(newOrganization = false) {
    setDraftToken(newOrganization ? '' : token);
    setConnectionError(null);
    connectionDialog.current?.showModal();
  }

  function cancelConnectionRequest() {
    connectionRequest.current?.abort();
    connectionRequest.current = null;
    setConnectionBusy(false);
    setConnectionError(null);
  }

  async function applyConnection(candidateToken: string, expectedOrganization?: string) {
    connectionRequest.current?.abort();
    const controller = new AbortController();
    connectionRequest.current = controller;
    setConnectionBusy(true);
    setConnectionError(null);
    try {
      const page = await apiPage<Organization>(
        '/api/v1/tenants/',
        candidateToken,
        controller.signal
      );
      if (controller.signal.aborted) return;
      const organization = page.results[0];
      if (!organization) throw new Error('No organization is available for this API key.');
      if (expectedOrganization && organization.tenant_id !== expectedOrganization)
        throw new Error(
          'This key no longer matches the selected organization. Connect with a current key.'
        );
      const connection = { organization, token: candidateToken };
      setOrganizationConnections((current) => [
        ...current.filter((c) => c.organization.tenant_id !== organization.tenant_id),
        connection,
      ]);
      setOrganizationConnection(connection);
      setTokenState(candidateToken);
      setDraftToken(candidateToken);
      localStorage.setItem('modelanvil_token', candidateToken);
      refresh();
      connectionDialog.current?.close();
    } catch (error) {
      if (!controller.signal.aborted) setConnectionError(errorMessage(error));
    } finally {
      if (connectionRequest.current === controller) {
        connectionRequest.current = null;
        setConnectionBusy(false);
      }
    }
  }

  function connect(e: React.FormEvent) {
    e.preventDefault();
    void applyConnection(draftToken.trim());
  }

  function selectOrganization(id: string) {
    if (id === 'connect-organization') {
      openConnection(true);
      return;
    }
    const connection = organizationConnections.find((c) => c.organization.tenant_id === id);
    if (connection && connection.token !== token) void applyConnection(connection.token, id);
  }

  function selectProject(id: string) {
    if (id === 'create-project') {
      setShowCreateProjectModal(true);
      return;
    }
    setActiveProjectIdState(id);
    setActiveProjectId(id);
    localStorage.setItem('modelanvil_active_project', id);
    refresh();
  }

  const [access, setAccess] = React.useState<{ token: string; role: string } | null>(null);
  React.useEffect(() => {
    const c = new AbortController();
    if (token) apiRequest<{ role: string }>('/api/v1/accounts/access/', token, { signal: c.signal })
      .then(result => { if (!c.signal.aborted) setAccess({ token, role: result.role }); })
      .catch(() => { if (!c.signal.aborted) setAccess(null); });
    return () => c.abort();
  }, [token, refreshKey]);

  // Live teamwork: teammates' presence and cursors, and their changes refresh the open page.
  const [liveTick, setLiveTick] = React.useState(0);
  const live = useLiveTeam({
    token, projectId: activeProjectId, title: active === 'Run Detail' && runRoute ? t('nav.runs') : pageTitle(active),
    enabled: !!token && !!currentOrganization && !projectLoading && !organizationLoading,
    onRemoteChange: () => setLiveTick(value => value + 1),
  });
  const pageRefreshKey = refreshKey + liveTick;

  function welcomeConnected(value: string, newAccount = false) {
    setActiveProjectId(null);
    setActiveProjectIdState(null);
    localStorage.removeItem('modelanvil_active_project');
    localStorage.setItem('modelanvil_token', value);
    setTokenState(value); setDraftToken(value);
    load(newAccount ? 'Get Started' : 'Training'); refresh();
  }

  async function signOut() {
    // An API key has no server session to end: disconnecting only forgets it in this browser.
    if (token === 'session') {
      try { await apiRequest('/api/v1/accounts/signout/', token, { method: 'POST', body: '{}' }); }
      catch (e) { setConnectionError(errorMessage(e)); return; }
    }
    localStorage.removeItem('modelanvil_token'); localStorage.removeItem('modelanvil_active_project');
    setActiveProjectId(null); setActiveProjectIdState(null); setTokenState(''); setDraftToken('');
  }

  if (!token || (!organizationLoading && !currentOrganization)) return <Welcome onConnected={welcomeConnected} />;
  if (agentRequest && currentOrganization) return <AgentConsent token={token} handle={agentRequest} onDone={() => {
    try { sessionStorage.removeItem(PENDING_KEY); } catch { /* storage blocked */ }
    setAgentRequest(null); load('Overview');
  }} />;

  const reviewOnly = access?.token === token && ['reviewer', 'viewer'].includes(access.role);
  // The guide stays in the rail until it reaches a first reply or someone hides it.
  const showGuide = !reviewOnly && (active === 'Get Started' || !firstRunFinished(activeProjectId));
  const visibleGroups = (reviewOnly ? reviewNavigation : showGuide
    ? navigationGroups.map((group, index) => index === 0 ? { ...group, names: ['Get Started' as Page, ...group.names] } : group) : navigationGroups)
    .map(group => ({ ...group, label: t(group.key) }));
  // A finished guide leaves the rail but stays one search away.
  const paletteNames = [...visibleGroups.flatMap((group) => group.names), ...(!reviewOnly && !showGuide ? ['Get Started' as Page] : [])];
  const navigationPages = pages.filter((page) => !page.slug).map((page) => ({ name: page.name, icon: page.icon, label: navigationLabel(page.name) }));

  return (
    <div className={`layout ${navigationOpen ? 'navigation-open' : ''}`}>
      <a
        className="skip-link"
        href="#workspace-content"
        onClick={(e) => {
          e.preventDefault();
          document.getElementById('workspace-content')?.focus();
        }}
      >
        {t('shell.skipToContent')}
      </a>
      <NavigationRail
        groups={visibleGroups}
        pages={navigationPages}
        selected={selectedNavigation}
        advancedOpen={advancedNavigation}
        onAdvancedToggle={setAdvancedNavigation}
        onNavigate={(name) => load(name as Page)}
      />
      <main>
        <WorkspaceHeader>
          <Button type="button" ref={menuButton} variant="quiet" icon className="menu-button" aria-label={t('shell.menuToggle')} aria-expanded={navigationOpen} aria-controls="workspace-navigation" onClick={() => setNavigationOpen((value) => !value)}>
            <MenuIcon size={20} aria-hidden="true" />
          </Button>
          <a className="brand-compact" href="#overview" aria-label={t('nav.brandHome')} inert={navigationOpen || undefined}>
            <img src={`${import.meta.env.BASE_URL}brand/modelanvil-icon.svg`} alt="" width="28" height="28" />
          </a>
          <div className="scope" id="workspace-context" inert={navigationOpen || undefined}>
            <ProjectSwitcher organization={tenantName} projects={projects} activeId={activeProjectId || null} loading={projectLoading}
              disabled={organizationLoading || connectionBusy || projectLoading} onSelect={selectProject} onCreate={() => selectProject('create-project')} />
          </div>
          <div className="header-actions" id="workspace-actions" inert={navigationOpen || undefined}>
            <WorkspaceSearch active={active} onNavigate={(name) => load(name as Page)} actions={paletteActions(paletteNames, load)}
              pages={paletteNames.map((name) => ({ name, label: navigationLabel(name), description: pageDescription(name), icon: pages.find((page) => page.name === name)?.icon }))} />
            <LivePresence live={live} onNavigate={(view) => { window.location.hash = view; }} />
            {!projectLoading && !organizationLoading && token && <ActiveJobs key={`${token}-${activeProjectId}`} token={token} refreshKey={refreshKey} />}
            {!organizationLoading && token && <SystemMonitor key={token} token={token} />}
            <SettingsMenu
              tenantName={tenantName}
              organizations={organizationConnections.map((connection) => connection.organization)}
              currentOrganization={currentOrganization}
              organizationDisabled={organizationLoading || connectionBusy}
              onSelectOrganization={selectOrganization}
              onRefresh={refresh}
              isSession={token === 'session'}
              connectionBusy={connectionBusy}
              onConnection={() => openConnection()}
              onSignOut={() => void signOut()}
              apiStatus={apiStatus}
              onWorkspaceSettings={() => setWorkspaceSettingsOpen(true)}
              onConnectApps={() => setConnectAppsOpen(true)}
              onShortcuts={() => setShortcutsOpen(true)}
              onConnectAgents={() => setConnectAgentsOpen(true)}
              about={<BuildIdentity token={token} refreshKey={refreshKey} />}
            />
          </div>
        </WorkspaceHeader>
        <dialog
          ref={connectionDialog}
          data-ui="dialog"
          aria-labelledby="connection-title"
          onCancel={cancelConnectionRequest}
          onClose={cancelConnectionRequest}
        >
          <header>
            <div>
              <h2 id="connection-title">{t('connection.title')}</h2>
              <p>{t('connection.description')}</p>
            </div>
            <Button type="button" variant="quiet" icon aria-label={t('connection.close')} onClick={() => connectionDialog.current?.close()}>
              <X size={18} aria-hidden="true" />
            </Button>
          </header>
          <div data-ui="dialog-body">
            <form data-ui="form" onSubmit={connect} aria-busy={connectionBusy}>
              {connectionError && (
                <Notice as="p" tone="error" className="notice error" role="alert">
                  {connectionError}
                </Notice>
              )}
              <div data-ui="control"><label data-ui="control-label" htmlFor="api-key">{t('connection.apiKey')}</label>
              <Field
                id="api-key"
                required
                disabled={connectionBusy}
                type="password"
                placeholder={t('connection.placeholder')}
                value={draftToken}
                onChange={(e) => setDraftToken(e.target.value)}
              /></div>
              <div data-ui="actions"><Button variant="primary" type="submit" disabled={connectionBusy}>
                {connectionBusy ? t('connection.verifying') : t('connection.connect')}
              </Button></div>
            </form>
          </div>
        </dialog>

        <Dialog title={t('workspaceSettings.title')} description={t('workspaceSettings.description')} size="lg" open={workspaceSettingsOpen} onClose={() => setWorkspaceSettingsOpen(false)}>
          <PrivacySettings token={token} />
          <LocalMeasurements token={token} />
        </Dialog>

        <Dialog title={t('connectApps.title')} description={t('connectApps.description')} size="lg" open={connectAppsOpen} onClose={() => setConnectAppsOpen(false)}>
          {connectAppsOpen && <ConnectApps key={activeProjectId || 'none'} token={token} />}
        </Dialog>

        <KeyboardShortcuts open={shortcutsOpen} onOpenChange={setShortcutsOpen} />
        <Dialog title={t('settings.connectAgents')} description="Let AI agents use ModelAnvil, and let chat use tools from other MCP servers." size="lg" open={connectAgentsOpen} onClose={() => {
          setConnectAgentsOpen(false); setServerReturn(null);
          if (window.location.hash === '#settings/agents' || remoteServerReturn(window.location.hash)) window.history.replaceState(null, '', '#overview');
        }}>
          {connectAgentsOpen && <ConnectAgentsPanel key={connectTab} token={token} initialTab={connectTab} returned={serverReturn} projectKey={projectLoading ? null : activeProjectId} />}
        </Dialog>

        <CreateProjectModal
          token={token}
          isOpen={showCreateProjectModal}
          onClose={() => setShowCreateProjectModal(false)}
          onSuccess={(newProj) => {
            setProjects((curr) => [newProj, ...curr]);
            selectProject(newProj.id);
          }}
        />

        {/* While the phone navigation covers the page, only the rail and its toggle stay reachable. */}
        <div className="page-content" id="workspace-content" data-screen={slugFor(active)} tabIndex={-1} inert={navigationOpen || undefined}>
          <LiveCanvas live={live} />
          {token && !organizationLoading && <UpdateBanner key={token} token={token} />}
          {connectionError && (
            <Notice tone="error" className="notice error" role="alert">
              {connectionError}
              <Button onClick={() => openConnection()}>{t('shell.reviewConnection')}</Button>
            </Notice>
          )}
          {active !== 'Get Started' && <PageHeader
            title={pageTitle(active)}
            description={pageDescription(active)}
            actions={<div id="page-actions" data-ui="actions" />}
          ><JourneyNav active={active} onNavigate={(name) => load(name as Page)} steps={journeySteps.filter((step) => visibleGroups.some((group) => group.names.includes(step.page))).map((step) => ({ page: step.page, label: t(step.key), href: `#${slugFor(step.page)}` }))} /></PageHeader>}

          <DraftScope.Provider value={currentOrganization ? { organization: currentOrganization.tenant_id, project: activeProjectId } : null}>
          <ReviewAccess.Provider value={access?.token === token ? access.role : 'engineer'}><ScreenBoundary key={`${token}-${activeProjectId}-${active}`}>
          {projectLoading || organizationLoading ? (<p role="status">{t('shell.loadingScope')}</p>) : active === 'Resource Detail' ? (resourceRoute ? <ResourceDetailPage key={`${token}-${activeProjectId}-${resourceRoute.kind}-${resourceRoute.id}`} token={token} kind={resourceRoute.kind} id={resourceRoute.id} refreshKey={pageRefreshKey} /> : <p role="alert">{t('shell.invalidResource')}</p>) : active === 'Run Detail' ? (
            runRoute ? (
              <RunDetailPage
                key={`${token}-${activeProjectId}-${runRoute.kind}-${runRoute.id}`}
                token={token}
                refreshKey={pageRefreshKey}
                kind={runRoute.kind}
                runId={runRoute.id}
              />
            ) : (
              <Notice className="notice">
                <span>{t('shell.noRunId')}</span>
                <Button onClick={() => load('Workflows')}>{t('shell.goToWorkflows')}</Button>
              </Notice>
            )
          ) : active === 'Dataset Bank' ? (
            <DatasetBankPage
              key={`${token}-${activeProjectId}`}
              token={token}
              refreshKey={pageRefreshKey}
              onImportSuccess={() => setDatasetRefreshKey((v) => v + 1)}
            />
          ) : active === 'Datasets' ? (
            <DatasetsPage
              token={token}
              refreshKey={datasetRefreshKey + liveTick}
              key={`${token}-${activeProjectId}`}
            />
          ) : active === 'Annotation' ? (
            <AnnotationPage
              key={`${token}-${activeProjectId}`}
              token={token}
              refreshKey={pageRefreshKey}
            />
          ) : active === 'Evaluation' ? (
            <EvaluationPage
              key={`${token}-${activeProjectId}`}
              token={token}
              refreshKey={pageRefreshKey}
            />
          ) : active === 'Inbox' ? (
            <InboxPage
              key={`${token}-${activeProjectId}`}
              token={token}
              refreshKey={pageRefreshKey}
            />
          ) : active === 'Alignment' ? (
            <AlignmentPage
              key={`${token}-${activeProjectId}`}
              token={token}
              refreshKey={pageRefreshKey}
            />
          ) : active === 'Infrastructure' ? (
            <InfrastructurePage
              key={`${token}-${activeProjectId}`}
              token={token}
              refreshKey={pageRefreshKey}
            />
          ) : active === 'Workflows' ? (
            <WorkflowsPage
              key={`${token}-${activeProjectId}`}
              token={token}
              refreshKey={pageRefreshKey}
            />
          ) : active === 'Budgets' ? (
            <BudgetsPage
              key={`${token}-${activeProjectId}`}
              token={token}
              refreshKey={pageRefreshKey}
            />
          ) : active === 'Models' ? (
            <ModelsPage key={`${token}-${activeProjectId}`} token={token} refreshKey={pageRefreshKey} />
          ) : active === 'Chat' ? (
            <ChatPage key={`${token}-${activeProjectId}`} token={token} refreshKey={pageRefreshKey} />
          ) : active === 'Recipes' ? (
            <RecipesPage key={`${token}-${activeProjectId}`} token={token} refreshKey={pageRefreshKey} />
          ) : active === 'Specialists' ? (
            <SpecialistsPage key={`${token}-${activeProjectId}`} token={token} refreshKey={pageRefreshKey} />
          ) : active === 'Audio' ? (
            <AudioPage key={`${token}-${activeProjectId}`} token={token} refreshKey={pageRefreshKey} />
          ) : active === 'Training' ? (
            <TrainingPage
              key={`${token}-${activeProjectId}`}
              token={token}
              refreshKey={pageRefreshKey}
            />
          ) : active === 'RAG' ? (
            <ClusterExplorerPage
              key={`${token}-${activeProjectId}`}
              token={token}
              refreshKey={pageRefreshKey}
            />
          ) : active === 'Context Lab' ? (
            <ContextLabPage
              key={`${token}-${activeProjectId}`}
              token={token}
              refreshKey={pageRefreshKey}
            />
          ) : active === 'Releases' ? (
            <ReleasesPage
              key={`${token}-${activeProjectId}`}
              token={token}
              refreshKey={pageRefreshKey}
            />
          ) : active === 'Get Started' ? (
            <GetStartedPage key={`${token}-${activeProjectId}`} token={token} refreshKey={pageRefreshKey} onNavigate={(page) => load(page as Page)} />
          ) : active === 'Plugins' ? (
            <PluginsPage key={`${token}-${activeProjectId}`} token={token} refreshKey={pageRefreshKey} />
          ) : active === 'Audit' ? (
            <AuditPage key={`${token}-${activeProjectId}`} token={token} refreshKey={pageRefreshKey} />
          ) : active === 'Observability' ? (
            <ObservabilityPage key={`${token}-${activeProjectId}`} token={token} refreshKey={pageRefreshKey} />
          ) : (
            <OverviewPage
              key={`${token}-${activeProjectId}`}
              token={token}
              refreshKey={pageRefreshKey}
              activeProject={activeProject}
              onNavigate={(page) => load(page as Page)}
              onOpenConnection={() => openConnection()}
              onProjectCreated={(p) => {
                setProjects((curr) => [p, ...curr]);
                selectProject(p.id);
              }}
              onPrerequisiteAdded={() => refresh()}
              onCreateProject={() => setShowCreateProjectModal(true)}
            />
          )}

          </ScreenBoundary></ReviewAccess.Provider>
          </DraftScope.Provider>
        </div>
        <LiveChanges live={live} />
      </main>
    </div>
  );
}

/** Apply the saved theme and density before first paint, so the sign-in screen and the app open in the chosen look. */
function applySavedAppearance() {
  const saved = localStorage.getItem('modelanvil_theme');
  const dark = saved === 'dark' || (saved === 'system' && window.matchMedia('(prefers-color-scheme: dark)').matches);
  document.documentElement.dataset.theme = dark ? 'dark' : 'light';
  document.documentElement.dataset.density = localStorage.getItem('modelanvil_density') === 'comfortable' ? 'comfortable' : 'compact';
  applyFunAttribute();
}

// Storybook imports the real app without bootstrapping the production entry point.
const rootElement = document.getElementById('root');
if (rootElement) {
  applySavedAppearance();
  applyLocale();
  const root =
    (import.meta.hot?.data.root as ReturnType<typeof createRoot> | undefined) ??
    createRoot(rootElement);
  if (import.meta.hot) import.meta.hot.data.root = root;
  root.render(<React.StrictMode><App /></React.StrictMode>);
}
