/** Stop training once held-out validation loss stops improving, and keep the best checkpoint. */
import { tp, t } from '../i18n/index.ts';

export const EVALUATIONS = 8;
export const patienceOptions = () => ['1', '2', '3'].map(value => ({ value, label: tp('early.patience', Number(value)) }));

export interface EarlyStopRecord { stopped_at_step: number; planned_steps: number; best_step: number; best_validation_loss: number; evaluations_without_improvement: number; steps_saved: number }

/** Why early stopping is unavailable for this plan, or '' when it can be used. */
export function earlyStopBlocker({ synthetic, referenceRuntime, preset, validation, steps }: { synthetic: boolean; referenceRuntime: boolean; preset: string; validation: number; steps: number }): string {
  if (synthetic) return t('early.blocker.synthetic');
  if (referenceRuntime) return t('early.blocker.reference');
  if (preset === 'quick') return t('early.blocker.quick');
  if (!validation) return t('early.blocker.validation');
  if (steps < EVALUATIONS) return t('early.blocker.steps', { count: EVALUATIONS });
  return '';
}

export function earlyStoppingHyperparameters(enabled: boolean, patience: string, blocker: string) {
  if (!enabled || blocker) return null;
  return { early_stopping: { evaluations: EVALUATIONS, patience: Number(patience || 2) } };
}

/** How often the run checks validation loss, in steps. */
export function checkEvery(steps: number): number { return Math.max(1, Math.ceil(steps / EVALUATIONS)); }

export function earlyStopSummary(record: EarlyStopRecord | undefined | null): string {
  if (!record) return '';
  const percent = Math.round(100 * record.steps_saved / record.planned_steps);
  return t('early.summary', { step: String(record.stopped_at_step), total: String(record.planned_steps), percent, best: String(record.best_step), loss: record.best_validation_loss.toLocaleString(undefined, { maximumSignificantDigits: 4 }) });
}
