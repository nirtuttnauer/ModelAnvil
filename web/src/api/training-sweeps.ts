/** Hyperparameter sweeps: a small grid of ordinary training runs tagged with one sweep id. */

export type SweepKey = 'learning_rate' | 'total_steps' | 'initialization_seed';
export type SweepValues = Partial<Record<SweepKey, number>>;
export type SweepTag = { id: string; index: number; size: number; values: SweepValues; varied: SweepKey[]; label: string };
export type SweepTrialPlan = { index: number; values: SweepValues; label: string; status: 'approved' | 'blocked'; problems: string[]; steps: number | null };
export type SweepPlan = { trials: SweepTrialPlan[]; ready: boolean; total_steps: number | null; execution_mode: 'worker' | 'simulation' };

export const MAX_SWEEP_TRIALS = 8;
export const SWEEP_LABELS: Record<SweepKey, string> = { learning_rate: 'learning rate', total_steps: 'steps', initialization_seed: 'seed' };

/** Parse "1e-4, 3e-4" into numbers. Whole numbers are required for steps and seeds. */
export function parseSweepValues(text: string, key: SweepKey): { values: number[]; error: string } {
  const parts = text.split(/[\s,;]+/).map(part => part.trim()).filter(Boolean);
  const values: number[] = [];
  for (const part of parts) {
    const value = Number(part);
    if (!Number.isFinite(value)) return { values: [], error: `"${part}" is not a number.` };
    if (key === 'learning_rate' && !(value > 0 && value <= 1)) return { values: [], error: 'Learning rates must be above 0 and at most 1.' };
    if (key !== 'learning_rate' && !Number.isInteger(value)) return { values: [], error: `Use whole numbers for ${SWEEP_LABELS[key]}.` };
    if (key === 'total_steps' && (value < 1 || value > 3000)) return { values: [], error: 'Steps must be between 1 and 3000.' };
    if (key === 'initialization_seed' && value < 0) return { values: [], error: 'Seeds cannot be negative.' };
    if (values.includes(value)) return { values: [], error: `${part} is listed twice.` };
    values.push(value);
  }
  return { values, error: '' };
}

/** Build the `vary` object, keeping only settings with values, plus the number of trials it makes. */
export function sweepGrid(inputs: Partial<Record<SweepKey, string>>): { vary: Partial<Record<SweepKey, number[]>>; trials: number; error: string } {
  const vary: Partial<Record<SweepKey, number[]>> = {};
  for (const key of ['learning_rate', 'total_steps', 'initialization_seed'] as SweepKey[]) {
    const text = inputs[key];
    if (!text?.trim()) continue;
    const parsed = parseSweepValues(text, key);
    if (parsed.error) return { vary: {}, trials: 0, error: parsed.error };
    vary[key] = parsed.values;
  }
  const columns = Object.values(vary);
  const trials = columns.length ? columns.reduce((total, values) => total * values.length, 1) : 0;
  const error = trials > MAX_SWEEP_TRIALS ? `That makes ${trials} trials. Keep it to ${MAX_SWEEP_TRIALS} or fewer.` : '';
  return { vary, trials, error };
}

type MetricRow = { step: number; loss: number; validation_loss?: number | null };
export type SweepRun = {
  run_id: string; status: string; created_at: string; current_step: number; progress_step?: number; total_steps: number; latest_loss: number | null;
  metrics_log?: MetricRow[]; quality_summary?: { validation_loss: number | null } | null; runtime?: { sweep?: SweepTag };
};
export type Sweep<R extends SweepRun = SweepRun> = { id: string; created_at: string; varied: SweepKey[]; size: number; trials: Array<{ run: R; tag: SweepTag }> };

/** Group tagged runs by sweep, newest sweep first, trials in grid order. */
export function groupSweeps<R extends SweepRun>(runs: R[]): Sweep<R>[] {
  const sweeps = new Map<string, Sweep<R>>();
  for (const run of runs) {
    const tag = run.runtime?.sweep;
    if (!tag?.id) continue;
    const sweep = sweeps.get(tag.id) ?? { id: tag.id, created_at: run.created_at, varied: tag.varied, size: tag.size, trials: [] };
    if (Date.parse(run.created_at) < Date.parse(sweep.created_at)) sweep.created_at = run.created_at;
    sweep.trials.push({ run, tag });
    sweeps.set(tag.id, sweep);
  }
  return [...sweeps.values()].map(sweep => ({ ...sweep, trials: [...sweep.trials].sort((a, b) => a.tag.index - b.tag.index) }))
    .sort((a, b) => Date.parse(b.created_at) - Date.parse(a.created_at));
}

/** Validation loss when measured, otherwise the last training loss. */
export function trialScore(run: SweepRun): { value: number | null; kind: 'validation' | 'training' | null } {
  const validation = run.quality_summary?.validation_loss
    ?? [...(run.metrics_log || [])].reverse().find(row => typeof row.validation_loss === 'number')?.validation_loss;
  if (typeof validation === 'number') return { value: validation, kind: 'validation' };
  return run.latest_loss === null ? { value: null, kind: null } : { value: run.latest_loss, kind: 'training' };
}

/** The finished trial with the lowest loss. Validation loss wins over training loss when every finished trial has it. */
export function bestTrial<R extends SweepRun>(sweep: Sweep<R>): R | null {
  const done = sweep.trials.map(trial => trial.run).filter(run => run.status === 'completed' && trialScore(run).value !== null);
  if (!done.length) return null;
  const kind = done.every(run => trialScore(run).kind === 'validation') ? 'validation' : 'training';
  const score = (run: R) => kind === 'validation' ? trialScore(run).value! : run.latest_loss ?? Infinity;
  return done.reduce((best, run) => score(run) < score(best) ? run : best);
}

export function sweepProgress(sweep: Sweep): { finished: number; active: number; failed: number } {
  const runs = sweep.trials.map(trial => trial.run);
  return {
    finished: runs.filter(run => run.status === 'completed').length,
    active: runs.filter(run => ['pending', 'running'].includes(run.status)).length,
    failed: runs.filter(run => ['failed', 'cancelled'].includes(run.status)).length,
  };
}

export function sweepTitle(varied: SweepKey[]): string {
  const names = varied.map(key => SWEEP_LABELS[key]);
  return names.length ? `Compare ${names.length > 1 ? `${names.slice(0, -1).join(', ')} and ${names.at(-1)}` : names[0]}` : 'Sweep';
}
