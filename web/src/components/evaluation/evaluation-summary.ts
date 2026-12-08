/** Turns an evaluation's recorded metrics into one plain answer: did the candidate beat its starting model? */
export interface SummaryMetric { key: string; slice_name: string; value: number | null; sample_count: number; uncertainty_interval?: unknown }
export interface SummaryCoverage { completed: number; missing?: number | null; failed?: number; total: number | null }

export type EvaluationVerdict = 'running' | 'not_started' | 'failed' | 'no_baseline' | 'incomplete' | 'better' | 'slightly_better' | 'same' | 'slightly_worse' | 'worse' | 'mixed';
export type VerdictTone = 'success' | 'caution' | 'error' | 'info' | 'neutral';

export interface SliceRow { slice: string; candidate: number; baseline: number | null; delta: number | null; samples: number; withinNoise: boolean }
export interface EvaluationSummary {
  verdict: EvaluationVerdict; tone: VerdictTone; metric: string | null;
  candidate: number | null; baseline: number | null; delta: number | null; withinNoise: boolean;
  recorded: number | null; total: number | null; slices: SliceRow[];
  better: number; worse: number;
}

/** Score keys that read naturally as "share of cases right", in order of preference. */
const PREFERRED = ['pass_rate', 'accuracy', 'exact_match', 'label_accuracy', 'json_match', 'token_f1', 'macro_f1', 'mean_score'];
/** A change smaller than this (two points on a 0–1 score) is "slightly". */
export const CLEAR_CHANGE = 0.02;
export const NO_CHANGE = 0.005;
/** Below this share of cases scored, a comparison is not ready to judge. */
export const ENOUGH_CASES = 0.9;

const finite = (value: unknown): value is number => typeof value === 'number' && Number.isFinite(value);

export function interval(value: unknown): [number, number] | null {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return null;
  const { lower, upper } = value as { lower?: unknown; upper?: unknown };
  return finite(lower) && finite(upper) && lower <= upper ? [lower, upper] : null;
}
const overlaps = (a: unknown, b: unknown) => { const x = interval(a), y = interval(b); return !!x && !!y && x[0] <= y[1] && y[0] <= x[1]; };

export function primaryMetric(candidate: SummaryMetric[], baseline: SummaryMetric[]): string | null {
  const keys = [...new Set(candidate.filter(m => finite(m.value)).map(m => m.key))];
  if (!keys.length) return null;
  const compared = keys.filter(key => baseline.some(m => m.key === key && finite(m.value)));
  const pool = compared.length ? compared : keys;
  return PREFERRED.find(key => pool.includes(key)) ?? pool[0];
}

/** The overall score: the "all" slice when recorded, otherwise the sample-weighted mean of the slices. */
function overall(rows: SummaryMetric[]): { value: number | null; interval: unknown } {
  const all = rows.find(m => m.slice_name === 'all' && finite(m.value));
  if (all) return { value: all.value, interval: all.uncertainty_interval };
  const scored = rows.filter(m => finite(m.value));
  if (!scored.length) return { value: null, interval: null };
  const weight = scored.reduce((sum, m) => sum + Math.max(1, m.sample_count || 0), 0);
  return { value: scored.reduce((sum, m) => sum + (m.value as number) * Math.max(1, m.sample_count || 0), 0) / weight, interval: null };
}

const TONE: Record<EvaluationVerdict, VerdictTone> = {
  running: 'info', not_started: 'neutral', failed: 'error', no_baseline: 'neutral', incomplete: 'caution',
  better: 'success', slightly_better: 'info', same: 'neutral', slightly_worse: 'caution', worse: 'error', mixed: 'caution',
};

export function summarizeEvaluation({ status, metrics, baseline = [], coverage, compatible = true }: {
  status: string; metrics: SummaryMetric[]; baseline?: SummaryMetric[]; coverage?: SummaryCoverage | null; compatible?: boolean;
}): EvaluationSummary {
  const usable = compatible ? baseline : [];
  const metric = primaryMetric(metrics, usable);
  const mine = metrics.filter(m => m.key === metric), theirs = usable.filter(m => m.key === metric);
  const top = overall(mine), base = overall(theirs);
  const delta = finite(top.value) && finite(base.value) ? top.value - base.value : null;
  const slices: SliceRow[] = mine.filter(m => m.slice_name !== 'all' && finite(m.value)).map(m => {
    const other = theirs.find(b => b.slice_name === m.slice_name && finite(b.value));
    const change = other ? (m.value as number) - (other.value as number) : null;
    return { slice: m.slice_name, candidate: m.value as number, baseline: other ? other.value as number : null, delta: change, samples: m.sample_count,
      withinNoise: change !== null && (Math.abs(change) < CLEAR_CHANGE || overlaps(m.uncertainty_interval, other?.uncertainty_interval)) };
  }).sort((a, b) => (b.delta ?? -Infinity) - (a.delta ?? -Infinity));
  const better = slices.filter(s => s.delta !== null && s.delta >= CLEAR_CHANGE).length;
  const worse = slices.filter(s => s.delta !== null && s.delta <= -CLEAR_CHANGE).length;
  const total = finite(coverage?.total) ? coverage!.total : null;
  const recorded = finite(coverage?.completed) ? coverage!.completed : null;
  const compared = slices.filter(s => s.delta !== null);
  // Without an overall interval, a gain is only clear when at least one group's gain is clear on its own.
  const groupsNoisy = !interval(top.interval) && compared.length > 0 && compared.every(s => s.withinNoise);
  const withinNoise = delta !== null && (Math.abs(delta) < CLEAR_CHANGE || overlaps(top.interval, base.interval) || groupsNoisy);

  let verdict: EvaluationVerdict;
  if (status === 'failed' || status === 'cancelled') verdict = 'failed';
  else if (status === 'running' || (status === 'pending' && (recorded ?? 0) > 0)) verdict = 'running';
  else if (!metric) verdict = status === 'pending' ? 'not_started' : 'failed';
  else if (delta === null) verdict = 'no_baseline';
  else if (total && recorded !== null && recorded < total * ENOUGH_CASES) verdict = 'incomplete';
  else if (Math.abs(delta) < NO_CHANGE) verdict = better && worse ? 'mixed' : 'same';
  else if (better && worse) verdict = 'mixed';
  else if (delta > 0) verdict = withinNoise ? 'slightly_better' : 'better';
  else verdict = withinNoise ? 'slightly_worse' : 'worse';

  return { verdict, tone: TONE[verdict], metric, candidate: top.value, baseline: base.value, delta, withinNoise, recorded, total, slices, better, worse };
}

/** Scores between 0 and 1 read as percentages; anything else as a plain number. */
export function isShare(values: (number | null)[]): boolean {
  return values.every(v => v === null || (v >= 0 && v <= 1));
}
