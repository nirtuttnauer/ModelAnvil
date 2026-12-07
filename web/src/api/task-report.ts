/** Before/after task metrics recorded on a finished comparison (protocol_ref.task_report). */
import { t } from '../i18n/index.ts';

export type ScorerType = 'exact_match' | 'substring' | 'numeric_tolerance' | 'label' | 'json_match' | 'token_f1' | 'regex';
export interface ScorerChoice { scorer_type: ScorerType; scorer_config: Record<string, unknown>; reason: string }
export interface LabelMetric { label: string; precision: number; recall: number; f1: number; support: number }
export interface SideMetrics {
  mean_score: number | null; pass_rate: number | null;
  balanced_accuracy?: number; macro_f1?: number; per_label?: LabelMetric[]; confusion?: Record<string, Record<string, number>>;
}
export interface TaskReport {
  scorer_type: ScorerType; cases: number; headline: 'balanced_accuracy' | 'mean_score' | 'pass_rate';
  candidate: SideMetrics; baseline: SideMetrics | null; delta: number | null;
  changes: { improved: number; regressed: number; unchanged: number; improved_cases: string[]; regressed_cases: string[] };
}

export const SCORER_LABELS: Record<ScorerType, string> = {
  get exact_match() { return t('report.scorer.exact'); }, get substring() { return t('report.scorer.substring'); },
  get numeric_tolerance() { return t('report.scorer.numeric'); }, get label() { return t('report.scorer.label'); },
  get json_match() { return t('report.scorer.json'); }, get token_f1() { return t('report.scorer.f1'); }, get regex() { return t('report.scorer.regex'); },
};
export const HEADLINE_LABELS: Record<TaskReport['headline'], string> = {
  get balanced_accuracy() { return t('report.balancedAccuracy'); }, get mean_score() { return t('report.averageScore'); }, get pass_rate() { return t('report.accuracy'); },
};
/** Scorers a person can pick for held-out cases. Regex needs a pattern, so it stays in the API. */
export const PICKABLE_SCORERS: ScorerType[] = ['label', 'json_match', 'token_f1', 'exact_match', 'substring', 'numeric_tolerance'];

export function percent(value: number | null | undefined): string {
  return value == null || !Number.isFinite(value) ? '—' : `${Math.round(value * 1000) / 10}%`;
}

export function signedPoints(delta: number | null): string {
  if (delta == null) return t('report.noBase');
  const points = Math.round(delta * 1000) / 10;
  return points === 0 ? t('report.noChange') : t('report.points', { points: `${points > 0 ? '+' : '−'}${Math.abs(points)}` });
}

export function deltaTone(delta: number | null): 'success' | 'error' | 'neutral' {
  if (delta == null || Math.abs(delta) < 0.005) return 'neutral';
  return delta > 0 ? 'success' : 'error';
}

/** Headline and supporting numbers for the before/after tiles, in display order. */
export function reportTiles(report: TaskReport): Array<{ key: string; label: string; before: number | null; after: number | null }> {
  const tiles: Array<{ key: string; label: string; before: number | null; after: number | null }> = [];
  const add = (key: keyof SideMetrics, label: string) => {
    const after = report.candidate[key];
    if (typeof after !== 'number') return;
    const before = report.baseline?.[key];
    tiles.push({ key, label, after, before: typeof before === 'number' ? before : null });
  };
  add(report.headline, HEADLINE_LABELS[report.headline]);
  if (report.scorer_type === 'label') { add('macro_f1', 'Macro F1'); add('pass_rate', t('report.accuracy')); }
  else if (report.headline === 'mean_score') add('pass_rate', t('report.passRate'));
  return tiles;
}

/** Labels in confusion-matrix order, plus the largest cell for shading. */
export function confusionGrid(confusion: Record<string, Record<string, number>>) {
  const rows = Object.keys(confusion);
  const columns = [...rows, ...(rows.some(row => (confusion[row].Other ?? 0) > 0) ? ['Other'] : [])];
  const max = Math.max(1, ...rows.flatMap(row => columns.map(column => confusion[row][column] ?? 0)));
  return { rows, columns, max };
}

export type CaseChange = 'improved' | 'regressed' | 'unchanged';
export function caseChange(report: TaskReport | null | undefined, caseId: string): CaseChange {
  if (report?.changes.improved_cases.includes(caseId)) return 'improved';
  if (report?.changes.regressed_cases.includes(caseId)) return 'regressed';
  return 'unchanged';
}
