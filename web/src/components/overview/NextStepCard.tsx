import { ArrowRight } from 'lucide-react';
import { Button, Card, JourneySteps, LinkButton } from '../ui';
import { FINE_TUNE_STAGES, stageIndex } from '../../api/journey';
import type { ExperimentAction } from '../../api/improvement';
import { t } from '../../i18n';

export function NextStepCard({ action, loading, error, hasRuns, onNavigate }: { action: ExperimentAction; loading: boolean; error: boolean; hasRuns: boolean; onNavigate: (page: string) => void }) {
  return <Card padded className="next-step" aria-labelledby="next-step-title" aria-busy={loading}>
    <div><h2 id="next-step-title">{loading ? t('overview.findingNext') : action.title}</h2><p>{loading ? t('overview.checkingRecords') : action.description}</p></div>
    {!loading && !action.build && <JourneySteps steps={FINE_TUNE_STAGES.map(stage => t(`stage.${stage}`))} current={stageIndex(action.stage)} label={t('overview.journey')} />}
    {error ? <p role="status">{t('overview.unverified')}</p>
      : !loading && <div data-ui="actions"><LinkButton variant="primary" href={action.href}>{action.label} <ArrowRight size={16} aria-hidden="true" /></LinkButton>{hasRuns && !action.build && <Button type="button" onClick={() => onNavigate('Training')}>{t('overview.newRun')}</Button>}</div>}
  </Card>;
}
