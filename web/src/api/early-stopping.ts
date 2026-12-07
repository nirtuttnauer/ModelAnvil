/** Stop training once held-out validation loss stops improving, and keep the best checkpoint. */
export const EVALUATIONS = 8;
export const PATIENCE_OPTIONS = [
  { value: '1', label: 'After 1 check without improvement' },
  { value: '2', label: 'After 2 checks without improvement' },
  { value: '3', label: 'After 3 checks without improvement' },
];

export interface EarlyStopRecord { stopped_at_step: number; planned_steps: number; best_step: number; best_validation_loss: number; evaluations_without_improvement: number; steps_saved: number }

/** Why early stopping is unavailable for this plan, or '' when it can be used. */
export function earlyStopBlocker({ synthetic, referenceRuntime, preset, validation, steps }: { synthetic: boolean; referenceRuntime: boolean; preset: string; validation: number; steps: number }): string {
  if (synthetic) return 'Synthetic runs do not measure validation loss.';
  if (referenceRuntime) return 'This model trains with its own validation interval instead.';
  if (preset === 'quick') return 'A 3-step setup check is too short to stop early.';
  if (!validation) return 'Needs held-out validation examples in the dataset.';
  if (steps < EVALUATIONS) return `Needs at least ${EVALUATIONS} steps.`;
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
  return `Stopped early at step ${record.stopped_at_step} of ${record.planned_steps} (${percent}% of steps saved). Kept step ${record.best_step}, which had the lowest validation loss (${record.best_validation_loss.toLocaleString(undefined, { maximumSignificantDigits: 4 })}).`;
}
