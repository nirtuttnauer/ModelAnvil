import { Button, Section, StatusBadge } from '../ui';
import { EmptyState } from '../shared/Feedback';
import { ResourceState } from '../shared/ResourceState';
import { activeJobDisplayName, type ActiveJob } from '../../api/active-jobs';
import { runHash } from '../../api/runs';
import { t } from '../../i18n';
import { useFunTitle } from '../delight/useFun';

export function ActiveWorkList({ jobs, loading, error, onRetry, onNavigate }: { jobs: ActiveJob[]; loading: boolean; error: string | null; onRetry: () => void; /** Left out when the page it leads to is not in this person's menu. */ onNavigate?: (page: string) => void }) {
  const funTitle = useFunTitle();
  return <Section title={t('overview.activeWork')} variant="card" actions={onNavigate && <Button type="button" variant="quiet" onClick={() => onNavigate('Workflows')}>{t('overview.allJobs')}</Button>}>
    <ResourceState loading={loading} error={error} onRetry={onRetry} />
    {!loading && !error && !jobs.length && <EmptyState kind="runs" layout="centered" title={funTitle(t('overview.noActiveWork'), 'fun.empty.activeWork')} description={t('overview.noActiveWorkDetail')} />}
    {!loading && !error && jobs.length > 0 && <ul className="work-rows">{jobs.slice(0, 5).map(job => <li key={job.job_id}>
      <span><strong>{activeJobDisplayName(job.name)}</strong><StatusBadge status={job.desired_action === 'cancel' ? 'cancellation_requested' : job.status} label={job.desired_action === 'cancel' ? t('overview.cancelling') : undefined} /></span>
      <a href={runHash('job', job.job_id, '#overview')}>{t('overview.openRun')}</a>
      {job.status === 'running' && job.progress != null && <progress value={job.progress} max={100} aria-label={t('overview.progressOf', { name: activeJobDisplayName(job.name) })} />}
    </li>)}</ul>}
  </Section>;
}
