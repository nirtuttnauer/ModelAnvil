import { Button, KeyValueList } from '../ui';
import { trainingMethodLabel } from '../../api/training';
import { t } from '../../i18n';

export function RunSummary({ model, dataset, recipe, compute, steps, synthetic, canReview, busy, checking, onPreflight }: {
  model: string; dataset: string; recipe: string; compute: string; steps: number; synthetic: boolean; canReview: boolean; busy: boolean; checking: boolean; onPreflight(): void;
}) {
  return <aside className="training-run-preview" aria-label={t('train.summary.label')}>
    <h2>{t('train.summary.title')}</h2>
    <KeyValueList labels="narrow" items={[
      { label: t('train.summary.model'), value: model }, { label: t('train.summary.dataset'), value: dataset }, { label: t('train.details.method'), value: trainingMethodLabel(recipe) },
      { label: t('train.summary.compute'), value: compute }, { label: t('train.summary.steps'), value: steps > 0 ? steps : t('train.summary.addDataset') },
    ]} />
    <p className="muted">{synthetic ? t('train.summary.syntheticNote') : steps > 0 ? t('train.summary.reserves', { steps }) : t('train.summary.reservesPlanned')}</p>
    {!synthetic && <Button type="button" variant="primary" disabled={busy || checking || !canReview} onClick={onPreflight}>{checking ? t('common.checking') : t('train.summary.preflight')}</Button>}
    {!canReview && <p className="muted" role="status">{t('train.summary.chooseBoth')}</p>}
  </aside>;
}
