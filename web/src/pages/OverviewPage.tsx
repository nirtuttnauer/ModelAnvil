import { useCallback, useEffect, useState } from 'react';
import { Button, Disclosure, Section } from '../components/ui';
import { CheckCheck, Database, Flame, MessageSquare } from 'lucide-react';
import { TeamAccess } from '../components/access/TeamAccess';
import { useCanReview, useReviewOnly } from '../components/access/Access';
import { apiPage, apiRequest, errorMessage } from '../api/client';
import { OnboardingChecklist } from '../components/overview/OnboardingChecklist';
import { NextStepCard } from '../components/overview/NextStepCard';
import { GetStartedCard } from '../components/overview/GetStartedCard';
import { ActiveWorkList } from '../components/overview/ActiveWorkList';
import { LatestResults } from '../components/overview/LatestResults';
import { BuildScorecard } from '../components/overview/BuildScorecard';
import { BuildProgress } from '../components/models/BuildProgress';
import { overviewBuild } from '../api/model-builds';
import { DescribeHero } from '../components/overview/DescribeHero';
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

  const nextAction = nextExperimentAction(training, evaluations);
  const reviewOnly = useReviewOnly();
  const canReview = useCanReview();
  const [teamOpen, setTeamOpen] = useState(false);
  // One hero leads the page. Builds shown on the scorecard (null until they load) decide between the three.
  const [buildsShown, setBuildsShown] = useState<number | null>(null);
  const newWorkspace = !loading.training && !errors.training && training.length === 0 && buildsShown === 0;
  const hero = newWorkspace ? 'describe' : buildsShown ? 'builds' : 'next';
  const quickActions = [
    { page: 'Training', label: t('overview.action.train'), icon: Flame },
    { page: 'Datasets', label: t('overview.action.data'), icon: Database },
    { page: 'Evaluation', label: t('overview.action.evaluate'), icon: CheckCheck },
    { page: 'Chat', label: t('overview.action.chat'), icon: MessageSquare },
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
      {quickActions.map(({ page, label, icon: Icon }) => <Button key={page} type="button" variant="quiet" size="sm" className="overview-quick-action" onClick={() => onNavigate(page)}><Icon size={15} aria-hidden="true" />{label}</Button>)}
    </nav>}
    {/* The morning scorecard leads: what ran overnight and what needs you. Hidden when no build ran in the last day. */}
    <BuildScorecard token={token} refreshKey={refreshKey} onNavigate={onNavigate} onShown={setBuildsShown} />
    {reviewOnly ? <p className="muted">{t(canReview ? 'overview.reviewOnly' : 'overview.viewOnly')}</p> : <>
    {/* A new workspace starts by describing the model it wants; otherwise the scorecard or the next step leads. */}
    {hero === 'describe' && <DescribeHero />}
    {hero === 'next' && <NextStepCard action={nextAction} loading={loading.training || loading.evaluations} error={!!(errors.training || errors.evaluations)} hasRuns={training.length > 0} onNavigate={onNavigate} />}
    <GetStartedCard onNavigate={onNavigate} />
    <OnboardingChecklist
      compact
      token={token}
      refreshKey={refreshKey}
      activeProject={activeProject}
      onNavigate={onNavigate}
      onOpenConnection={onOpenConnection || (() => {})}
      onCreateProject={onCreateProject || (() => {})}
      onProjectCreated={onProjectCreated}
      onPrerequisiteAdded={onPrerequisiteAdded}
    />
    </>}
    <div className="overview-columns">
      <ActiveWorkList jobs={jobs} loading={loading.jobs} error={errors.jobs} onRetry={() => setRetry(value => value + 1)} onNavigate={onNavigate} />
      <LatestResults evaluations={evaluations} loading={loading.evaluations} error={errors.evaluations} onNavigate={onNavigate} />
    </div>
    {!reviewOnly && <ForgeRecord runs={training as MilestoneRun[]} evaluations={evaluations} project={activeProject?.id} loading={loading.training || loading.evaluations || !!errors.training} />}
    <PluginPanels token={token} placement="overview" />
    <Disclosure summary={t('overview.team')} variant="card" open={teamOpen} onToggle={event => setTeamOpen(event.currentTarget.open)}>{teamOpen && <TeamAccess token={token} refreshKey={refreshKey} />}</Disclosure>
    <p className="overview-usage">
      {errors.usage ? errors.usage : loading.usage ? t('overview.loadingUsage') : usage
        ? `${tp('overview.reservations', usage.active_reservations_count)} · ${tp('overview.policies', usage.total_policies)}`
        : t('overview.usageUnavailable')}
      <Button type="button" variant="quiet" size="sm" onClick={() => onNavigate('Budgets')}>{t('nav.budgets')}</Button>
    </p>
  </div>;
}
