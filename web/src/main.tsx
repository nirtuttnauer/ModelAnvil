import { ProjectSwitcher } from './components/shell/ProjectSwitcher';
import { applyFunAttribute } from './components/delight/useFun';
import { Button, Dialog, Field, Notice, PageHeader, WorkspaceHeader } from './components/ui';
import { DeleteProject } from './components/deletion/DeleteProject';
import { PrivacySettings } from './components/shell/PrivacySettings';
import { LocalMeasurements } from './components/operations/LocalMeasurements';
import { Welcome } from './components/shell/Welcome';
import { ReviewAccess } from './components/access/Access';
import { parseResourceRoute } from './api/resource-routes';
import { DraftScope } from './components/shared/Draft';
import { ScreenBoundary } from './components/shell/ScreenBoundary';
import { NavigationRail } from './components/shell/NavigationRail';
import { AdvancedTools, AdvancedToolsNotice, useAdvancedTools } from './components/shell/AdvancedTools';
import { SettingsMenu } from './components/shell/SettingsMenu';
import { movedBuildLink } from './api/model-builds';
import { useBuildsNeedingYou } from './components/shell/BuildNotices';
import { titleWithCount } from './api/build-notices';
import { ConnectApps } from './components/access/ConnectApps';
import { KeyboardShortcuts } from './components/shell/KeyboardShortcuts';
import { announce } from './components/primitives';
import { applyLocale, t, useLocale } from './i18n';
import { ConnectAgentsPanel, type ConnectTab } from './components/access/AgentConnections';
import { AgentConsent } from './components/access/AgentConsent';
import { PENDING_KEY, agentRequestFromHash, remoteServerReturn } from './api/agent-access';
import React from 'react';
import { createRoot } from 'react-dom/client';
import { Menu as MenuIcon, X } from 'lucide-react';
import './design-system/index.css';
import './app.css';
import { WorkspaceSearch } from './components/shell/WorkspaceSearch';
import { JourneyNav } from './components/shell/JourneyNav';
import { ActiveJobs } from './components/operations/ActiveJobs';
import { SystemMonitor } from './components/operations/SystemMonitor';
import { startActivation } from './api/activation';
import { BuildIdentity } from './components/shell/BuildIdentity';
import { UpdateBanner } from './components/shell/UpdateBanner';
import { ConnectionKeyPanel } from './components/shell/ConnectionKey';
import { BackupNotice, BackupPanel, useDesktopBackup } from './components/shell/Backup';
import { ModelFilesNotice, ModelFilesPanel, useModelFiles } from './components/shell/ModelFiles';
import { apiPage, apiRequest, ApiRequestError, errorMessage, onFault, setActiveProjectId } from './api/client';
import { connectedWorkspaces, connectKey, otherSignIn, rememberedProject, rememberedSignIn, rememberProject, rememberSignIn, resumeSignIn } from './api/sign-in';
import { CreateProjectModal } from './components/models/PrerequisiteModals';
import { allResources } from './api/resources';
import { forgetShared, readAgain } from './api/shared-data';
import type { Project } from './api/resources';
import { parseRunRoute } from './api/runs';
import { LiveContext } from './components/shell/live-context';
import { LiveCanvas, LiveChanges, LivePresence, useLiveTeam } from './components/shell/LiveTeam';
import {
  advancedNavigation,
  currentPage,
  journeyPages,
  journeySteps,
  navigationFor,
  navigationLabel,
  navigationTarget,
  pageDescription,
  pageKeywords,
  pages,
  pageTitle,
  paletteActions,
  placeInMenu,
  slugFor,
  type Page,
} from './app/navigation';
import { PageRouter } from './app/PageRouter';

onFault(code => code === 'files_away' ? t('files.awayError') : null);

interface Organization {
  tenant_id: string;
  name: string;
}

interface OrganizationConnection {
  organization: Organization;
  token: string;
}

/** Older build links open the page of the model. Replaced, not added, so Back does not return to the old address. */
function followMovedLink() {
  const moved = movedBuildLink(window.location.hash);
  if (moved) window.history.replaceState(window.history.state, '', moved);
}
followMovedLink();
const advancedPages = advancedNavigation.flatMap(group => group.names);
/** A build is everyday work, also while its page lives on an Advanced one. */
const opensBuild = (hash: string) => /[?&](build|describe)=/.test(hash);

export function App() {
  const locale = useLocale();
  const [active, setActive] = React.useState<Page>(currentPage);
  const [resourceRoute, setResourceRoute] = React.useState(() => parseResourceRoute(window.location.hash));
  const [runRoute, setRunRoute] = React.useState(() => parseRunRoute(window.location.hash));
  const [token, setTokenState] = React.useState<string>(rememberedSignIn);
  const [resuming, setResuming] = React.useState(!token);
  React.useEffect(() => {
    if (!resuming) return;
    const controller = new AbortController();
    resumeSignIn(controller.signal).catch(() => '').then(found => {
      if (controller.signal.aborted) return;
      setTokenState(found); setResuming(false);
    });
    return () => controller.abort();
  }, [resuming]);
  const advancedTools = useAdvancedTools(token, advancedPages);
  const showAdvancedTools = React.useCallback(() => advancedTools.change(true), [advancedTools.change]);
  // The Advanced group opens for its own pages and closes again when the user returns to everyday work.
  const onAdvancedPage = advancedPages.includes(navigationTarget(active, runRoute, resourceRoute));
  const [advancedOpen, setAdvancedOpen] = React.useState(onAdvancedPage);
  React.useEffect(() => { setAdvancedOpen(onAdvancedPage); }, [onAdvancedPage]);
  const [draftToken, setDraftToken] = React.useState('');
  const [datasetRefreshKey, setDatasetRefreshKey] = React.useState(0);
  const [refreshKey, setRefreshKey] = React.useState(0);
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
  const [movedWorkspace, setMovedWorkspace] = React.useState(false);

  // Explicit project scope state
  const [projects, setProjects] = React.useState<Project[]>([]);
  const [activeProjectId, setActiveProjectIdState] = React.useState<string | null>(rememberedProject);
  const [projectsLoading, setProjectLoading] = React.useState(true);
  // Right after a switch the projects still belong to the workspace before it. No page may load data until that has passed.
  const [projectsToken, setProjectsToken] = React.useState('');
  const projectLoading = projectsLoading || projectsToken !== token;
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
      .catch((error) => {
        if (controller.signal.aborted) return;
        const other = error instanceof ApiRequestError && error.status === 401 ? otherSignIn(token) : '';
        // The project belongs to the refused workspace: the next workspace's requests must not send it.
        if (other) { setActiveProjectId(null); setActiveProjectIdState(null); setMovedWorkspace(true); setTokenState(other); } else setOrganizationConnection(null);
      })
      .finally(() => {
        if (!controller.signal.aborted) setOrganizationLoading(false);
      });
    return () => controller.abort();
  }, [token, refreshKey]);

  // The other workspaces that this browser is connected to stay in the Organization menu after a reload.
  React.useEffect(() => {
    const controller = new AbortController();
    if (token) connectedWorkspaces(controller.signal).then((found) => {
      if (controller.signal.aborted) return;
      setOrganizationConnections((current) => [...current, ...found
        .filter((workspace, index) => workspace.token !== token
          && ![...current.map((c) => c.organization), ...found.slice(0, index)].some((known) => known.tenant_id === workspace.tenant_id))
        .map((workspace) => ({ organization: { tenant_id: workspace.tenant_id, name: workspace.name }, token: workspace.token }))]);
    }).catch(() => undefined);
    return () => controller.abort();
  }, [token]);

  // Fetch projects for the active tenant
  React.useEffect(() => {
    const controller = new AbortController();
    if (!token) { setProjectsToken(token); setProjectLoading(false); setProjects([]); return; }
    setProjectLoading(true);
    allResources<Project>('/api/v1/projects/', token, controller.signal).then(results => ({ results }))
      .then((page) => {
        if (controller.signal.aborted) return;
        setProjects(page.results);
        const saved = rememberedProject();
        const matched = page.results.find((p) => p.id === saved);
        if (matched) {
          setActiveProjectIdState(matched.id);
          setActiveProjectId(matched.id);
        } else if (page.results.length > 0) {
          setActiveProjectIdState(page.results[0].id);
          setActiveProjectId(page.results[0].id);
          rememberProject(page.results[0].id);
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
        if (!controller.signal.aborted) { setProjectsToken(token); setProjectLoading(false); }
      });
    return () => controller.abort();
  }, [token, refreshKey]);

  // Stays true while the page is open: the page drops a description from the address once it has read it.
  const [buildLink, setBuildLink] = React.useState(() => opensBuild(window.location.hash) ? currentPage() : null);
  React.useEffect(() => {
    const onHashChange = () => {
      followMovedLink();
      setBuildLink(value => opensBuild(window.location.hash) ? currentPage() : value === currentPage() ? value : null);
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

  const buildsNeedingYou = useBuildsNeedingYou(token, activeProjectId || '');
  React.useEffect(() => {
    const page = active === 'Run Detail' && runRoute ? t('nav.runs') : navigationLabel(active);
    document.title = titleWithCount(`${page} · ModelAnvil`, buildsNeedingYou);
  }, [active, runRoute, locale, buildsNeedingYou]);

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

  function openConnection() {
    setDraftToken('');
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
      const signedIn = expectedOrganization ? candidateToken : await connectKey(candidateToken, controller.signal);
      const page = await apiPage<Organization>('/api/v1/tenants/', signedIn, controller.signal, 'organization');
      if (controller.signal.aborted) return;
      const organization = page.results[0];
      if (!organization) throw new Error('No organization is available for this API key.');
      if (expectedOrganization && organization.tenant_id !== expectedOrganization)
        throw new Error(
          'This key no longer matches the selected organization. Connect with a current key.'
        );
      const connection = { organization, token: signedIn };
      setOrganizationConnections((current) => [
        ...current.filter((c) => c.organization.tenant_id !== organization.tenant_id),
        connection,
      ]);
      setOrganizationConnection(connection); setMovedWorkspace(false);
      if (organization.tenant_id !== currentOrganization?.tenant_id) { setActiveProjectId(null); setActiveProjectIdState(null); }
      setTokenState(signedIn);
      setDraftToken('');
      rememberSignIn(signedIn);
      refresh();
      connectionDialog.current?.close();
    } catch (error) {
      if (controller.signal.aborted) return;
      setConnectionError(errorMessage(error));
      // Another tab disconnected it, or its key has ended: choosing it again would fail the same way.
      if (expectedOrganization && error instanceof ApiRequestError && error.status === 401)
        setOrganizationConnections((current) => current.filter((c) => c.organization.tenant_id !== expectedOrganization));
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
      openConnection();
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
    rememberProject(id);
    refresh();
  }

  /** A deleted project leaves the list, and the next one opens. */
  function leaveProject(id: string) {
    const rest = projects.filter(project => project.id !== id);
    setProjects(rest); setWorkspaceSettingsOpen(false);
    if (rest.length) selectProject(rest[0].id);
  }
  const openProject = projects.find(project => project.id === activeProjectId);

  const [access, setAccess] = React.useState<{ token: string; role: string } | null>(null);
  React.useEffect(() => {
    const c = new AbortController();
    if (token) apiRequest<{ role: string }>('/api/v1/accounts/access/', token, { signal: c.signal })
      .then(result => { if (!c.signal.aborted) setAccess({ token, role: result.role }); })
      .catch(() => { if (!c.signal.aborted) setAccess(null); });
    return () => c.abort();
  }, [token, refreshKey]);

  // Backups belong to the desktop app and its owner; servers never ask for them.
  const [desktopToken, setDesktopToken] = React.useState('');
  const [backupOpen, setBackupOpen] = React.useState(false);
  const [connectionKeyOpen, setConnectionKeyOpen] = React.useState(false);
  const onDesktop = React.useCallback(() => setDesktopToken(token), [token]);
  const mayBackUp = access?.token === token && (access.role === 'owner' || access.role === 'admin');
  const backup = useDesktopBackup(token, !!token && desktopToken === token && mayBackUp, backupOpen);
  const [filesOpen, setFilesOpen] = React.useState(false);
  const files = useModelFiles(token, !!token && mayBackUp, filesOpen);

  // Live teamwork: teammates' presence and cursors, and their changes refresh the open page.
  const [liveTick, setLiveTick] = React.useState(0);
  const live = useLiveTeam({
    token, projectId: activeProjectId, title: active === 'Run Detail' && runRoute ? t('nav.runs') : pageTitle(active),
    enabled: !!token && !!currentOrganization && !projectLoading && !organizationLoading,
    onRemoteChange: () => setLiveTick(value => value + 1),
  });
  const pageRefreshKey = refreshKey + liveTick;
  // Refresh, another project and a teammate's change all read the shared data again, once the page shows the new project.
  const readFor = React.useRef(pageRefreshKey);
  React.useEffect(() => {
    if (readFor.current === pageRefreshKey) return;
    readFor.current = pageRefreshKey;
    readAgain();
  }, [pageRefreshKey]);

  function welcomeConnected(value: string, newAccount = false) {
    forgetShared();
    setActiveProjectId(null);
    setActiveProjectIdState(null);
    rememberProject('');
    rememberSignIn(value);
    setTokenState(value); setDraftToken('');
    load(newAccount ? 'Get Started' : 'Overview'); refresh();
  }

  async function signOut() {
    // Ends an account's session, and forgets the API keys of this browser without ending them elsewhere.
    try { await apiRequest('/api/v1/accounts/signout/', token, { method: 'POST', body: '{}' }); }
    catch (e) { setConnectionError(errorMessage(e)); return; }
    setOrganizationConnections([]); setMovedWorkspace(false);
    forgetShared();
    rememberSignIn(''); rememberProject('');
    setActiveProjectId(null); setActiveProjectIdState(null); setTokenState(''); setDraftToken('');
  }

  if (resuming) return <main className="welcome-screen" aria-busy="true" />;
  if (!token || (!organizationLoading && !currentOrganization)) return <Welcome onConnected={welcomeConnected} />;
  if (agentRequest && currentOrganization) return <AgentConsent token={token} handle={agentRequest} onDone={() => {
    try { sessionStorage.removeItem(PENDING_KEY); } catch { /* storage blocked */ }
    setAgentRequest(null); load('Overview');
  }} />;

  const role = access?.token === token ? access.role : 'engineer';
  const reviewOnly = ['reviewer', 'viewer'].includes(role);
  const menu = navigationFor(role);
  const roleAdvanced = menu.advanced.flatMap((group) => group.names);
  const shownAdvanced = advancedTools.on ? menu.advanced : [];
  const visiblePages = [...menu.main, ...shownAdvanced.flatMap((group) => group.names)];
  const selectedNavigation = placeInMenu(navigationTarget(active, runRoute, resourceRoute), visiblePages);
  // The guide is offered on Home; from anywhere else it is one search away.
  const paletteNames = [...visiblePages, ...(reviewOnly ? [] : ['Get Started' as Page])];
  const searchPage = (name: Page) => ({ name, label: navigationLabel(name), description: pageDescription(name), keywords: pageKeywords[name], icon: pages.find((page) => page.name === name)?.icon });
  const hiddenPages = advancedTools.on === false ? roleAdvanced : [];
  const outsideMenu = hiddenPages.includes(active) && buildLink !== active;
  const navigationPages = pages.filter((page) => !page.slug).map((page) => ({ name: page.name, icon: page.icon, label: navigationLabel(page.name) }));

  return (
    <AdvancedTools.Provider value={advancedTools}><div className={`layout ${navigationOpen ? 'navigation-open' : ''}`}>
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
        main={menu.main}
        advanced={shownAdvanced.map((group) => ({ label: t(group.key), names: group.names }))}
        pages={navigationPages}
        selected={selectedNavigation}
        advancedOpen={advancedOpen}
        onAdvancedToggle={setAdvancedOpen}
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
              pages={paletteNames.map(searchPage)} hidden={hiddenPages.map(searchPage)} onShowHidden={showAdvancedTools} />
            <LivePresence live={live} onNavigate={(view) => { window.location.hash = view; }} />
            {!projectLoading && !organizationLoading && token && <ActiveJobs key={`${token}-${activeProjectId}`} token={token} />}
            {/* The computer's figures take an engineer's role, so wait until the role is known. */}
            {!organizationLoading && access?.token === token && !reviewOnly && <SystemMonitor key={token} token={token} />}
            <SettingsMenu
              token={token}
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
              onBackup={backup.status ? () => setBackupOpen(true) : undefined}
              onFiles={files.status ? () => setFilesOpen(true) : undefined}
              onConnectionKey={backup.status && access?.role === 'owner' ? () => setConnectionKeyOpen(true) : undefined}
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
          {openProject && access?.token === token && access.role === 'owner' && <DeleteProject key={openProject.id} token={token} id={openProject.id} name={openProject.name} onDeleted={leaveProject} />}
        </Dialog>

        <Dialog title={t('connectApps.title')} description={t('connectApps.description')} size="lg" open={connectAppsOpen} onClose={() => setConnectAppsOpen(false)}>
          {connectAppsOpen && <ConnectApps key={activeProjectId || 'none'} token={token} />}
        </Dialog>

        <Dialog title={t('backup.title')} description={t('backup.description')} size="lg" open={backupOpen} onClose={() => setBackupOpen(false)}>
          {backupOpen && <BackupPanel backup={backup} />}
        </Dialog>

        <Dialog title={t('files.title')} description={t('files.description')} size="lg" open={filesOpen} onClose={() => setFilesOpen(false)}>
          {filesOpen && <ModelFilesPanel files={files} />}
        </Dialog>

        <Dialog title={t('key.title')} description={t('key.description')} open={connectionKeyOpen} onClose={() => setConnectionKeyOpen(false)}>
          {connectionKeyOpen && <ConnectionKeyPanel token={token} />}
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
          {token && !organizationLoading && <UpdateBanner key={token} token={token} onDesktop={onDesktop} />}
          <ModelFilesNotice files={files} onOpen={() => setFilesOpen(true)} />
          <BackupNotice backup={backup} onOpen={() => setBackupOpen(true)} />
          {movedWorkspace && currentOrganization && <Notice tone="caution" className="advanced-notice" role="status">
            {t('connection.moved', { name: currentOrganization.name })}
            <Button onClick={() => setMovedWorkspace(false)}>{t('connection.movedOk')}</Button>
          </Notice>}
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
          >{journeyPages.includes(active) && visiblePages.includes(active) && <JourneyNav active={active} onNavigate={(name) => load(name as Page)} steps={journeySteps.filter((step) => visiblePages.includes(step.page)).map((step) => ({ page: step.page, label: t(step.key), href: `#${slugFor(step.page)}` }))} />}</PageHeader>}
          {outsideMenu && <AdvancedToolsNotice page={pageTitle(active)} onHome={() => load('Overview')} />}

          <DraftScope.Provider value={currentOrganization ? { organization: currentOrganization.tenant_id, project: activeProjectId } : null}>
          <ReviewAccess.Provider value={role}><ScreenBoundary key={`${token}-${activeProjectId}-${active}`}>
          <LiveContext.Provider value={live}><PageRouter
            active={active}
            token={token}
            activeProjectId={activeProjectId}
            activeProject={activeProject}
            loadingScope={projectLoading || organizationLoading}
            pageRefreshKey={pageRefreshKey}
            datasetRefreshKey={datasetRefreshKey}
            liveTick={liveTick}
            resourceRoute={resourceRoute}
            runRoute={runRoute}
            onNavigate={load}
            onDatasetImportSuccess={() => setDatasetRefreshKey((v) => v + 1)}
            onOpenConnection={() => openConnection()}
            onProjectCreated={(p) => {
              setProjects((curr) => [p, ...curr]);
              selectProject(p.id);
            }}
            onPrerequisiteAdded={() => refresh()}
            onCreateProject={() => setShowCreateProjectModal(true)}
          /></LiveContext.Provider>

          </ScreenBoundary></ReviewAccess.Provider>
          </DraftScope.Provider>
        </div>
        <LiveChanges live={live} />
      </main>
    </div></AdvancedTools.Provider>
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
