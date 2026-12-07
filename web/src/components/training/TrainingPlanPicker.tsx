import { Button, Checkbox, Select, TextControl } from '../ui';
import { patienceOptions, checkEvery } from '../../api/early-stopping';
import { t } from '../../i18n';
import type { GuidedRevision } from '../../api/guided-training';

export interface EarlyStopControl { enabled: boolean; patience: string; blocker: string; onEnabled(value: boolean): void; onPatience(value: string): void }

export function TrainingPlanPicker({ preset, onPreset, manualSteps, onSteps, steps, revision, plan, synthetic, canReview, earlyStop }: {
  preset: string; onPreset(value: string): void; manualSteps: string; onSteps(value: string): void; steps: number; revision: GuidedRevision | null;
  plan: { epochs: number; trainingExamples: number }; synthetic: boolean; canReview: boolean; earlyStop?: EarlyStopControl;
}) {
  const validation = revision?.metadata.split_counts.validation ?? 0, test = revision?.metadata.split_counts.test ?? 0;
  return <section className="training-plan">
    <Select label={t('train.plan.label')} value={preset} onChange={event => { onPreset(event.target.value); if (event.target.value === 'custom') onSteps(String(steps || 50)); }}>
      <option value="recommended" disabled={!revision}>{t('train.plan.recommended')} · {revision ? t('train.plan.passes', { count: plan.epochs }) : t('train.plan.addDatasetFirst')}</option>
      <option value="quick">{t('train.plan.quick')}</option>
      <option value="custom">{t('train.plan.custom')}</option>
    </Select>
    {preset === 'custom' && <TextControl label={t('train.plan.totalSteps')} required type="number" min="1" max="3000" step="1" value={manualSteps} onChange={event => onSteps(event.target.value)} />}
    <p className="muted">{preset === 'recommended' ? revision ? `${t('train.plan.recommendedDetail', { epochs: plan.epochs, examples: plan.trainingExamples, steps })} · ${t('train.plan.heldOut', { validation, test })}` : t('train.plan.addDataset') : preset === 'quick' ? t('train.plan.quickDetail') : `${t('train.plan.customDetail', { steps })}${revision ? ` · ${t('train.plan.heldOut', { validation, test })}` : ''}`}</p>
    {earlyStop && !synthetic && <div className="training-early-stop">
      <Checkbox label={t('train.plan.earlyStop')} checked={earlyStop.enabled && !earlyStop.blocker} disabled={!!earlyStop.blocker}
        hint={earlyStop.blocker || t('train.plan.earlyStopHint', { every: checkEvery(steps) })}
        onChange={event => earlyStop.onEnabled(event.target.checked)} />
      {earlyStop.enabled && !earlyStop.blocker && <Select label={t('train.plan.stop')} value={earlyStop.patience} onChange={event => earlyStop.onPatience(event.target.value)} options={patienceOptions()} />}
    </div>}
    {synthetic && <Button variant="primary" disabled={!canReview}>{t('train.plan.startSynthetic')}</Button>}
  </section>;
}
