/** Puts an evaluation's recorded metrics beside the server's outcome. The outcome is never worked out here. */
export interface SummaryMetric { key: string; slice_name: string; value: number | null; sample_count: number; uncertainty_interval?: unknown }
export interface SummaryCoverage { completed: number; missing?: number | null; failed?: number; total: number | null }

export type Outcome = 'better' | 'worse' | 'no_clear_difference' | 'too_few_cases';
/** The server's decision (modelanvil/core/decision_report.py): the same rule builds, passports and the CI gate use. */
export interface EvaluationResult { outcome: Outcome | null; reason: string; cases: number; slices: { slice: string; outcome: Outcome }[] }
export type EvaluationVerdict = 'running' | 'not_started' | 'failed' | 'no_baseline' | 'incomplete' | 'checking' | 'undecided' | Outcome;
export type VerdictTone = 'success' | 'caution' | 'error' | 'info' | 'neutral';

export interface SliceRow { slice: string; candidate: number; baseline: number | null; delta: number | null; samples: number; outcome: Outcome | null }
export interface EvaluationSummary {
  verdict: EvaluationVerdict; tone: VerdictTone; metric: string | null;
  candidate: number | null; baseline: number | null; delta: number | null; reason: string;
  recorded: number | null; total: number | null; slices: SliceRow[];
  better: number; worse: number;
}

/** Score keys that read naturally as "share of cases right", in order of preference. */
const PREFERRED = ['pass_rate', 'accuracy', 'exact_match', 'label_accuracy', 'json_match', 'token_f1', 'macro_f1', 'mean_score'];
const finite = (value: unknown): value is number => typeof value === 'number' && Number.isFinite(value);

export function interval(value: unknown): [number, number] | null {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return null;
  const { lower, upper } = value as { lower?: unknown; upper?: unknown };
  return finite(lower) && finite(upper) && lower <= upper ? [lower, upper] : null;
}

export function primaryMetric(candidate: SummaryMetric[], baseline: SummaryMetric[]): string | null {
  const keys = [...new Set(candidate.filter(m => finite(m.value)).map(m => m.key))];
  if (!keys.length) return null;
  const compared = keys.filter(key => baseline.some(m => m.key === key && finite(m.value)));
  const pool = compared.length ? compared : keys;
  return PREFERRED.find(key => pool.includes(key)) ?? pool[0];
}

/** The overall score: the "all" slice when recorded, otherwise the sample-weighted mean of the slices. */
function overall(rows: SummaryMetric[]): number | null {
  const all = rows.find(m => m.slice_name === 'all' && finite(m.value));
  if (all) return all.value;
  const scored = rows.filter(m => finite(m.value));
  if (!scored.length) return null;
  const weight = scored.reduce((sum, m) => sum + Math.max(1, m.sample_count || 0), 0);
  return scored.reduce((sum, m) => sum + (m.value as number) * Math.max(1, m.sample_count || 0), 0) / weight;
}

const TONE: Record<EvaluationVerdict, VerdictTone> = {
  running: 'info', not_started: 'neutral', failed: 'error', no_baseline: 'neutral', incomplete: 'caution',
  checking: 'neutral', undecided: 'neutral', better: 'success', worse: 'error', no_clear_difference: 'neutral', too_few_cases: 'caution',
};

export function summarizeEvaluation({ status, metrics, baseline = [], coverage, compatible = true, result }: {
  status: string; metrics: SummaryMetric[]; baseline?: SummaryMetric[]; coverage?: SummaryCoverage | null; compatible?: boolean;
  /** The server's decision report in short; undefined while it loads. */ result?: EvaluationResult | null;
}): EvaluationSummary {
  const usable = compatible ? baseline : [];
  const metric = primaryMetric(metrics, usable);
  const mine = metrics.filter(m => m.key === metric), theirs = usable.filter(m => m.key === metric);
  const top = overall(mine), base = overall(theirs);
  const delta = finite(top) && finite(base) ? top - base : null;
  const slices: SliceRow[] = mine.filter(m => m.slice_name !== 'all' && finite(m.value)).map(m => {
    const other = theirs.find(b => b.slice_name === m.slice_name && finite(b.value));
    const change = other ? (m.value as number) - (other.value as number) : null;
    return { slice: m.slice_name, candidate: m.value as number, baseline: other ? other.value as number : null, delta: change, samples: m.sample_count,
      outcome: change === null ? null : result?.slices.find(item => item.slice === m.slice_name)?.outcome ?? null };
  }).sort((a, b) => (b.delta ?? -Infinity) - (a.delta ?? -Infinity));
  const better = slices.filter(s => s.outcome === 'better').length;
  const worse = slices.filter(s => s.outcome === 'worse').length;
  const total = finite(coverage?.total) ? coverage!.total : null;
  const recorded = finite(coverage?.completed) ? coverage!.completed : null;

  let verdict: EvaluationVerdict;
  if (status === 'failed' || status === 'cancelled') verdict = 'failed';
  else if (status === 'running' || (status === 'pending' && (recorded ?? 0) > 0)) verdict = 'running';
  else if (!metric) verdict = status === 'pending' ? 'not_started' : 'failed';
  else if (delta === null) verdict = 'no_baseline';
  else if (total && recorded !== null && recorded < total) verdict = 'incomplete';
  else if (result === undefined) verdict = 'checking';
  else verdict = result?.outcome ?? 'undecided';

  return { verdict, tone: TONE[verdict], metric, candidate: top, baseline: base, delta, reason: result?.reason ?? '', recorded, total, slices, better, worse };
}

/** Scores between 0 and 1 read as percentages; anything else as a plain number. */
export function isShare(values: (number | null)[]): boolean {
  return values.every(v => v === null || (v >= 0 && v <= 1));
}
