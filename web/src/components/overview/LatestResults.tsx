import { Button, Section, StatusBadge } from '../ui';
import { EmptyState } from '../shared/Feedback';
import { PathText } from '../shared/Identifier';
import { ResourceState } from '../shared/ResourceState';
import { runHash } from '../../api/runs';
import type { OverviewEvaluation } from '../../api/improvement';
import { evidenceTitle } from '../../api/evidence-label';
import { t, tp } from '../../i18n';
import { useFunTitle } from '../delight/useFun';

function outcome(evaluation: OverviewEvaluation): { status: string; label: string } {
  const decision = evaluation.improvement_decision?.outcome;
  return decision === 'accept' ? { status: 'approved', label: t('overview.accepted') } : decision === 'reject' ? { status: 'rejected', label: t('overview.rejected') } : { status: 'unknown', label: t('overview.undecided') };
}

export function LatestResults({ evaluations, loading, error, onNavigate }: { evaluations: OverviewEvaluation[]; loading: boolean; error: string | null; /** Left out when the page it leads to is not in this person's menu. */ onNavigate?: (page: string) => void }) {
  const funTitle = useFunTitle();
  const completed = evaluations.filter(e => e.status === 'completed').slice(0, 3);
  const running = evaluations.filter(e => ['pending', 'running'].includes(e.status)).length;
  return <Section title={t('overview.latestResults')} variant="card" actions={onNavigate && <Button type="button" variant="quiet" onClick={() => onNavigate('Evaluation')}>{t('overview.allTests')}</Button>}>
    <ResourceState loading={loading} error={error} />
    {!loading && !error && !completed.length && !running && <EmptyState kind="evaluations" layout="centered" title={funTitle(t('overview.noComparisons'), 'fun.empty.comparisons')} description={t('overview.noComparisonsDetail')} />}
    {!loading && !error && (completed.length > 0 || running > 0) && <ul className="work-rows">
      {completed.map(e => { const result = outcome(e); const metric = e.metrics[0]; return <li key={e.run_id}>
        <span><strong>{t('overview.candidate', { version: String(e.candidate_model_version) })}</strong><StatusBadge status={result.status} label={result.label} /></span>
        <a href={runHash('evaluation', e.run_id, '#overview')}>{t('overview.review')}</a>
        {metric && <small>{metric.key} {metric.value.toLocaleString(undefined, { maximumFractionDigits: 3 })} · {t('overview.samples', { count: metric.sample_count })} · {metric.slice_name}</small>}{e.execution_evidence && <small>{evidenceTitle(e.execution_evidence.level)} · <PathText text={e.execution_evidence.source} /></small>}
      </li>; })}
      {running > 0 && <li><span><small>{tp('overview.running', running)}</small></span><a href="#evaluation">{t('overview.progress')}</a></li>}
    </ul>}
  </Section>;
}
