import { Button, Section, StatusBadge } from '../ui';
import { EmptyState } from '../shared/Feedback';
import { ResourceState } from '../shared/ResourceState';
import { activeJobDisplayName, type ActiveJob } from '../../api/active-jobs';
import { runHash } from '../../api/runs';
import { t } from '../../i18n';
import { useFunTitle } from '../delight/useFun';
import { LoadingBlock, WorkRowsSkeleton } from './OverviewLoading';

export function ActiveWorkList({ jobs, loading, error, onRetry, onNavigate }: { jobs: ActiveJob[]; loading: boolean; error: string | null; onRetry: () => void; onNavigate: (page: string) => void }) {
  const funTitle = useFunTitle();
  return <Section title={t('overview.activeWork')} variant="card" actions={<Button type="button" variant="quiet" onClick={() => onNavigate('Workflows')}>{t('overview.allJobs')}</Button>}>
    {loading ? <LoadingBlock label={t('common.loadingData')}><WorkRowsSkeleton rows={3} /></LoadingBlock>
      : error ? <ResourceState error={error} onRetry={onRetry} />
      : !jobs.length ? <EmptyState layout="centered" title={funTitle(t('overview.noActiveWork'), 'fun.empty.activeWork')} description={t('overview.noActiveWorkDetail')} />
      : <ul className="work-rows">{jobs.slice(0, 5).map(job => <li key={job.job_id}>
      <span><strong>{activeJobDisplayName(job.name)}</strong><StatusBadge status={job.desired_action === 'cancel' ? 'cancellation_requested' : job.status} label={job.desired_action === 'cancel' ? t('overview.cancelling') : undefined} /></span>
      <a href={runHash('job', job.job_id, '#overview')}>{t('overview.openRun')}</a>
      {job.status === 'running' && job.progress != null && <progress value={job.progress} max={100} aria-label={t('overview.progressOf', { name: activeJobDisplayName(job.name) })} />}
    </li>)}</ul>}
  </Section>;
}
