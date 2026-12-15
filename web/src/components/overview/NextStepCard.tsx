import { ArrowRight } from 'lucide-react';
import { Button, Card, JourneySteps, LinkButton } from '../ui';
import { FINE_TUNE_STAGES, stageIndex } from '../../api/journey';
import type { ExperimentAction } from '../../api/improvement';
import { t } from '../../i18n';
import { SkeletonLine } from './OverviewLoading';

export function NextStepCard({ action, loading, error, hasRuns, onNavigate }: { action: ExperimentAction; loading: boolean; error: boolean; hasRuns: boolean; onNavigate: (page: string) => void }) {
  return <Card padded className="next-step" aria-labelledby="next-step-title" aria-busy={loading}>
    <div>
      <h2 id="next-step-title">{loading ? <><span className="overview-sr-only">{t('overview.findingNext')}</span><SkeletonLine width="58%" height={20} /></> : action.title}</h2>
      <p className="next-step-copy">{loading ? <><SkeletonLine width="92%" /><SkeletonLine width="68%" /></> : action.description}</p>
    </div>
    <JourneySteps steps={FINE_TUNE_STAGES.map(stage => t(`stage.${stage}`))} current={stageIndex(action.stage)} label={t('overview.journey')} />
    {error ? <p role="status">{t('overview.unverified')}</p>
      : loading ? <div data-ui="actions" aria-hidden="true"><SkeletonLine width={148} height={36} /></div>
      : <div data-ui="actions"><LinkButton variant="primary" href={action.href}>{action.label} <ArrowRight size={16} aria-hidden="true" /></LinkButton>{hasRuns && <Button type="button" onClick={() => onNavigate('Training')}>{t('overview.newRun')}</Button>}</div>}
  </Card>;
}
