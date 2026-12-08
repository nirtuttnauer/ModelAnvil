import { getLocale, t } from '../../i18n/index.ts';
import type { TrainingVerdict } from '../../api/run-detail.ts';

export type VerdictTone = 'neutral' | 'info' | 'success' | 'caution' | 'error' | 'running';
export const VERDICT_TONE: Record<TrainingVerdict, VerdictTone> = {
  healthy: 'success', stopped_early: 'success', still_improving: 'info', overfitting: 'caution', barely_learned: 'caution',
  diverged: 'error', failed: 'error', in_progress: 'running', not_enough_data: 'neutral',
};

export interface RunOutcome { verdict: TrainingVerdict; best_step: number | null; best_validation_loss: number | null; validation_improvement: number | null; duration_seconds: number | null }

/**
 * Runs that have the lowest validation loss among finished runs on the same dataset revision.
 * Losses on different examples are not comparable, so a run is only "best" next to runs that share its data.
 */
export function bestRunsByData(runs: { run_id: string; status: string; dataset_revision: number | null; outcome?: RunOutcome | null }[]): Set<string> {
  const groups = new Map<number, { id: string; loss: number }[]>();
  for (const run of runs) {
    const value = run.outcome?.best_validation_loss;
    if (run.status !== 'completed' || run.dataset_revision === null || typeof value !== 'number' || !Number.isFinite(value)) continue;
    groups.set(run.dataset_revision, [...(groups.get(run.dataset_revision) ?? []), { id: run.run_id, loss: value }]);
  }
  const best = new Set<string>();
  for (const items of groups.values()) {
    if (items.length < 2) continue;
    best.add(items.reduce((a, b) => (b.loss < a.loss ? b : a)).id);
  }
  return best;
}

export function percent(value: number | null | undefined): string {
  if (typeof value !== 'number' || !Number.isFinite(value)) return '';
  return new Intl.NumberFormat(getLocale(), { style: 'percent', maximumFractionDigits: Math.abs(value) < 0.1 ? 1 : 0 }).format(Math.abs(value));
}

export function loss(value: number | null | undefined): string {
  return typeof value === 'number' && Number.isFinite(value) ? value.toFixed(value < 10 ? 3 : 1) : t('common.notReported');
}

export function rate(value: number): string {
  return value < 0.001 ? value.toExponential(0) : String(value);
}

/** Loss points from the bounded metrics rows: training loss at every recorded step, validation where measured. */
export function lossSeries(rows: Record<string, unknown>[]) {
  const pick = (key: string) => rows.flatMap(row => typeof row.step === 'number' && typeof row[key] === 'number' && Number.isFinite(row[key]) ? [{ x: row.step, y: row[key] as number }] : []);
  return { training: pick('loss'), validation: pick('validation_loss') };
}
