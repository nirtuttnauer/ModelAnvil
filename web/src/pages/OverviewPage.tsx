import { useCallback, useEffect, useState } from 'react';
import { Button, Disclosure, Section } from '../components/ui';
import { Database, Inbox, MessageSquare, Sparkles } from 'lucide-react';
import { TeamAccess } from '../components/access/TeamAccess';
import { useCanReview, useReviewOnly } from '../components/access/Access';
import { apiPage, apiRequest, errorMessage, getActiveProjectId } from '../api/client';
import { dismissGuide, guideDismissed } from '../api/first-run';
import { OnboardingChecklist } from '../components/overview/OnboardingChecklist';
import { NextStepCard } from '../components/overview/NextStepCard';
import { GuideCard } from '../components/overview/GuideCard';
import { ActiveWorkList } from '../components/overview/ActiveWorkList';
import { LatestResults } from '../components/overview/LatestResults';
import { BuildScorecard } from '../components/overview/BuildScorecard';
import { BuildProgress } from '../components/models/BuildProgress';
import { overnightBuilds, overviewBuild, type BuildSummary } from '../api/model-builds';
import { BUILD_MODEL_HASH } from '../api/model-spec';
import { useShowsAdvanced } from '../components/shell/AdvancedTools';
import { loadActiveJobs, type ActiveJob } from '../api/active-jobs';
import type { UsageSummaryResponse } from './BudgetsPage';
import type { Project } from '../api/resources';
import { nextExperimentAction, type ImprovementTraining, type OverviewEvaluation } from '../api/improvement';
import { ForgeRecord } from '../components/delight/ForgeRecord';
import type { MilestoneRun } from '../api/delight';
import { PluginPanels } from '../components/plugins/PluginPanels';
import './styles/overview.css';
import { t, tp } from '../i18n';

export function OverviewPage({ token, refreshKey, activeProject, onNavigate, onOpenConnection, onProjectCreated, onPrerequisiteAdded, onCreateProject }: {
  token: string; refreshKey: number; activeProject: Project | null; onNavigate: (page: string) => void;
  onOpenConnection?: () => void; onProjectCreated?: (project: Project) => void; onPrerequisiteAdded?: () => void; onCreateProject?: () => void;
}) {
  const [training, setTraining] = useState<ImprovementTraining[]>([]);
  const [evaluations, setEvaluations] = useState<OverviewEvaluation[]>([]);
  const [jobs, setJobs] = useState<ActiveJob[]>([]);
  const [usage, setUsage] = useState<UsageSummaryResponse | null>(null);
  const [loading, setLoading] = useState({ training: true, evaluations: true, jobs: true, usage: true });
  const [errors, setErrors] = useState<{ training: string | null; evaluations: string | null; jobs: string | null; usage: string | null }>({ training: null, evaluations: null, jobs: null, usage: null });
  const [builds, setBuilds] = useState<BuildSummary[] | null>(null);
  const [retry, setRetry] = useState(0);

  const run = useCallback(<T,>(key: keyof typeof loading, request: (signal: AbortSignal) => Promise<T>, apply: (value: T) => void, signal: AbortSignal) => {
    setLoading(current => ({ ...current, [key]: true })); setErrors(current => ({ ...current, [key]: null }));
    request(signal).then(value => { if (!signal.aborted) apply(value); })
      .catch(e => { if (!signal.aborted) setErrors(current => ({ ...current, [key]: errorMessage(e) })); })
      .finally(() => { if (!signal.aborted) setLoading(current => ({ ...current, [key]: false })); });
  }, []);

  useEffect(() => {
    const controller = new AbortController(); const signal = controller.signal;
    run('training', s => apiPage<ImprovementTraining>('/api/v1/training-runs/', token, s), page => setTraining(page.results), signal);
    run('evaluations', s => apiPage<OverviewEvaluation>('/api/v1/evaluation-runs/', token, s), page => setEvaluations(page.results), signal);
    run('jobs', s => loadActiveJobs(token, s), setJobs, signal);
    run('usage', s => apiRequest<UsageSummaryResponse>('/api/v1/usage-events/summary/', token, { signal: s }), setUsage, signal);
    return () => controller.abort();
  }, [token, refreshKey, retry, run]);

  const nextAction = nextExperimentAction(training, evaluations, builds || []);
  const advanced = useShowsAdvanced();
  const reviewOnly = useReviewOnly();
  const canReview = useCanReview();
  const showsWork = jobs.length > 0 || !!errors.jobs;
  const showsResults = evaluations.some(item => ['completed', 'pending', 'running'].includes(item.status)) || !!errors.evaluations;
  const [teamOpen, setTeamOpen] = useState(false);
  const [dismissed, setDismissed] = useState(() => guideDismissed(getActiveProjectId()));
  // One hero leads the page: the guide to a first model, last night's builds, or the next step.
  const newWorkspace = !loading.training && !errors.training && training.length === 0 && builds?.length === 0;
  const hero = newWorkspace && !dismissed ? 'guide' : overnightBuilds(builds || []).length ? 'builds' : 'next';
  const quickActions = [
    { label: t('action.build'), icon: Sparkles, run: () => { window.location.hash = BUILD_MODEL_HASH; } },
    { label: t('action.examples'), icon: Database, run: () => onNavigate('Datasets') },
    { label: t('home.tryIt'), icon: MessageSquare, run: () => onNavigate('Chat') },
    { label: t('action.fix'), icon: Inbox, run: () => onNavigate('Inbox') },
  ];
  // #overview?build=<id> shows that build here: reviewers and viewers check a blind test without the Fine-tune page.
  const [openBuild, setOpenBuild] = useState(() => overviewBuild(window.location.hash));
  useEffect(() => {
    const changed = () => setOpenBuild(overviewBuild(window.location.hash));
    window.addEventListener('hashchange', changed);
    return () => window.removeEventListener('hashchange', changed);
  }, []);
  if (openBuild) return <div className="overview-page">
    <Section title={t('build.onOverview')} actions={<a href="#overview">{t('build.backToOverview')}</a>}><BuildProgress key={openBuild} token={token} buildId={openBuild} /></Section>
  </div>;
  return <div className="overview-page">
    {!reviewOnly && <nav className="overview-quick-actions" aria-label={t('overview.quickActions')}>
      {quickActions.map(({ label, icon: Icon, run: go }) => <Button key={label} type="button" variant="quiet" size="sm" className="overview-quick-action" onClick={go}><Icon size={15} aria-hidden="true" />{label}</Button>)}
    </nav>}
    {/* The morning scorecard leads: what ran overnight and what needs you. Hidden when no build ran in the last day. */}
    <BuildScorecard token={token} refreshKey={refreshKey} onNavigate={onNavigate} onBuilds={setBuilds} />
    {reviewOnly ? <p className="muted">{t(canReview ? 'overview.reviewOnly' : 'overview.viewOnly')}</p> : <>
    {/* A new workspace shows where its guide is; otherwise the scorecard or the next step leads. */}
    {hero === 'guide' && <GuideCard token={token} refreshKey={refreshKey} onDismiss={() => { dismissGuide(getActiveProjectId(), true); setDismissed(true); }} />}
    {hero === 'next' && <NextStepCard action={nextAction} loading={loading.training || loading.evaluations} error={!!(errors.training || errors.evaluations)} hasRuns={training.length > 0} onNavigate={onNavigate} />}
    {advanced && <OnboardingChecklist
      compact
      token={token}
      refreshKey={refreshKey}
      activeProject={activeProject}
      onNavigate={onNavigate}
      onOpenConnection={onOpenConnection || (() => {})}
      onCreateProject={onCreateProject || (() => {})}
      onProjectCreated={onProjectCreated}
      onPrerequisiteAdded={onPrerequisiteAdded}
    />}
    </>}
    {/* Without the Advanced tools these two show only what is there, with no empty boxes to explain. */}
    {(advanced || showsWork || showsResults) && <div className="overview-columns">
      {(advanced || showsWork) && <ActiveWorkList jobs={jobs} loading={loading.jobs} error={errors.jobs} onRetry={() => setRetry(value => value + 1)} onNavigate={advanced ? onNavigate : undefined} />}
      {(advanced || showsResults) && <LatestResults evaluations={evaluations} loading={loading.evaluations} error={errors.evaluations} onNavigate={advanced ? onNavigate : undefined} />}
    </div>}
    {!reviewOnly && (advanced || training.length > 0) && <ForgeRecord runs={training as MilestoneRun[]} evaluations={evaluations} project={activeProject?.id} loading={loading.training || loading.evaluations || !!errors.training} />}
    <PluginPanels token={token} placement="overview" />
    <Disclosure summary={t('overview.team')} variant="card" open={teamOpen} onToggle={event => setTeamOpen(event.currentTarget.open)}>{teamOpen && <TeamAccess token={token} refreshKey={refreshKey} />}</Disclosure>
    {advanced && <p className="overview-usage">
      {errors.usage ? errors.usage : loading.usage ? t('overview.loadingUsage') : usage
        ? `${tp('overview.reservations', usage.active_reservations_count)} · ${tp('overview.policies', usage.total_policies)}`
        : t('overview.usageUnavailable')}
      <Button type="button" variant="quiet" size="sm" onClick={() => onNavigate('Budgets')}>{t('nav.budgets')}</Button>
    </p>}
  </div>;
}
