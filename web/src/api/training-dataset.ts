import { getLocale, t, tp, type MessageKey } from '../i18n/index.ts';
import { en } from '../i18n/messages/en.ts';
import { rows } from '../i18n/messages/areas/rows.ts';

export interface TrainingColumnMapping {
  mode: 'auto' | 'prompt_response' | 'messages' | 'text';
  prompt_field?: string; response_field?: string; messages_field?: string; text_field?: string;
  system_field?: string; context_field?: string; group_field?: string;
}
export interface TrainingSourceInspection {
  columns: string[]; row_count: number; sample_rows: Record<string, string>[];
  source_digest: string; recommended_mapping: TrainingColumnMapping; limits: string;
  validation: TrainingDatasetValidation;
  /** Set when the file was a Label Studio or Argilla export, converted to prompt/response rows. */
  labeling_export?: LabelingExportSummary | null;
}
export interface LabelingExportSummary {
  tool: 'label_studio' | 'argilla'; tool_name: string; question: string; tasks: number; imported: number;
  left_out_unlabeled: number; left_out_disagreement: number; left_out_no_text: number; other_questions: string[]; message: string;
}
export interface TrainingDatasetValidation {
  checked_rows: number; invalid_rows: number; missing_value_rows: number; duplicate_rows: number; formatting_error_rows: number;
  can_prepare: boolean; mapping: TrainingColumnMapping;
  issues: { code: string; severity: 'warning' | 'error'; message: string; count: number; rows: number[]; examples?: { row: number; message?: string; duplicate_of?: number; conflicts_with?: number; similar_to?: number }[] }[];
  health?: DatasetHealth;
}
export interface DatasetHealth {
  fixable?: Partial<Record<FixCode, number[]>>;
  checked_rows: number; conflicting_rows: number; near_duplicate_rows: number;
  labels: { label: string; count: number }[] | null;
  length: { median_tokens: number; p95_tokens: number; max_tokens: number; window_tokens: number; over_window: number; estimate: string } | null;
}
export type FixCode = 'conflicting_replies' | 'near_duplicates' | 'echo_replies' | 'missing_values';
const FIXES: FixCode[] = ['conflicting_replies', 'near_duplicates', 'missing_values', 'echo_replies'];
/** The one-click fix offered for a health issue, or null when there is nothing to remove. */
export function healthFix(health: DatasetHealth | undefined, code: string): { code: FixCode; rows: number[]; label: string } | null {
  const rows = health?.fixable?.[code as FixCode];
  return rows?.length && FIXES.includes(code as FixCode) ? { code: code as FixCode, rows, label: tp(`rows.remove.${code}`, rows.length) } : null;
}
export function fixedMessage(removed: number): string {
  return tp('rows.removed', removed);
}
export interface LabelShare { label: string; count: number; percent: number }
/** Label counts with whole-number shares that always add up to 100. */
export function labelShares(labels: { label: string; count: number }[]): LabelShare[] {
  const total = labels.reduce((sum, item) => sum + item.count, 0);
  if (!total) return [];
  const raw = labels.map(item => ({ ...item, exact: 100 * item.count / total }));
  const shares = raw.map(item => ({ label: item.label, count: item.count, percent: Math.floor(item.exact) }));
  let missing = 100 - shares.reduce((sum, item) => sum + item.percent, 0);
  [...raw.keys()].sort((a, b) => (raw[b].exact % 1) - (raw[a].exact % 1)).forEach(index => { if (missing > 0) { shares[index].percent += 1; missing -= 1; } });
  return shares;
}
export function lengthSummary(length: DatasetHealth['length']): string {
  if (!length) return '';
  const over = length.over_window ? tp('rows.length.over', length.over_window, { window: length.window_tokens }) : t('rows.length.fits', { window: length.window_tokens });
  return t('rows.length', { median: length.median_tokens, p95: length.p95_tokens, max: length.max_tokens, over });
}
export function healthVerdict(health: DatasetHealth | undefined): string {
  if (!health) return '';
  const problems = health.conflicting_rows + health.near_duplicate_rows;
  return problems ? t('rows.verdict.some', { problems, total: health.checked_rows }) : t('rows.verdict.none', { total: health.checked_rows });
}
type Issue = TrainingDatasetValidation['issues'][number];
/** The check's own finding in the reader's language, or the server's English for one this list does not know. */
export function issueText(issue: Issue, health?: DatasetHealth): string {
  if (issue.code === 'missing_values') {
    const column = issue.message.match(/^Column "([\s\S]*)" has missing or blank values\./)?.[1];
    return column === undefined ? issue.message : t(`rows.issue.missing_values.${issue.severity}`, { column });
  }
  if (issue.code === 'label_imbalance') {
    const top = health?.labels?.[0], total = health?.labels?.reduce((sum, item) => sum + item.count, 0);
    return top && total ? t('rows.issue.label_imbalance', { label: top.label, percent: Math.round(100 * top.count / total) }) : issue.message;
  }
  const key = `rows.issue.${issue.code}`;
  return key in en ? t(key as MessageKey) : issue.message;
}
const BAD_ROWS = Object.entries(rows).filter(([key]) => key.startsWith('rows.bad.')).map(([key, row]) => {
  const place = row[0].match(/\{(\w+)\}/)?.[1];
  const text = row[0].split(/\{\w+\}/).map(part => part.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join(place === 'turn' ? '(\\d+)' : '([\\s\\S]+?)');
  return { key: key as MessageKey, place, pattern: new RegExp(`^${text}(?: Fill in this field before uploading again\\.)?$`) };
});
/** Why the server could not read a row, in the reader's language, or null for a reason this list does not know. */
function badRow(message: string): string | null {
  if (getLocale() === 'en') return null;
  const reason = message.replace(/^Example \d+(?:, (?=turn )|: )/, '');
  for (const { key, place, pattern } of BAD_ROWS) {
    const found = reason.match(pattern);
    if (found) return t(key, place ? { [place]: place === 'turn' ? found[1] : `\u2068${found[1]}\u2069` } : {});
  }
  return null;
}
export function exampleText(issue: Issue, example: NonNullable<Issue['examples']>[number]): string {
  if (example.duplicate_of !== undefined) return t('rows.example.duplicate', { row: example.duplicate_of });
  if (example.conflicts_with !== undefined) return t('rows.example.conflict', { row: example.conflicts_with });
  if (example.similar_to !== undefined) return t('rows.example.near', { row: example.similar_to });
  if (issue.code === 'echo_replies') return t('rows.example.echo');
  const known = example.message && badRow(example.message);
  if (known) return known;
  // The server's English keeps its own direction inside a Hebrew sentence (first-strong isolate).
  return example.message ? `\u2068${example.message}\u2069` : '';
}
export interface TrainingSampleRow { sample_id?: string; source_group_id?: string; assigned_split?: string; blocks?: { role?: string; type?: string; text?: string }[] }
export function mappingFields(mode: TrainingColumnMapping['mode']): Array<{ key: keyof TrainingColumnMapping; label: string; required?: boolean }> {
  const required = mode === 'prompt_response' ? [{ key: 'prompt_field' as const, label: t('rows.field.prompt_field'), required: true }, { key: 'response_field' as const, label: t('rows.field.response_field'), required: true }]
    : mode === 'messages' ? [{ key: 'messages_field' as const, label: t('rows.field.messages_field'), required: true }]
    : mode === 'text' ? [{ key: 'text_field' as const, label: t('rows.field.text_field'), required: true }] : [];
  return mode === 'auto' ? [] : [...required, ...(mode === 'prompt_response' ? [{ key: 'context_field' as const, label: t('rows.field.context_field') }, { key: 'system_field' as const, label: t('rows.field.system_field') }] : []), { key: 'group_field', label: t('rows.field.group_field') }];
}
export function columnMappingError(mapping: TrainingColumnMapping, columns: string[]): string | null {
  const fields = mappingFields(mapping.mode);
  if (fields.some(field => field.required && !mapping[field.key])) return t('rows.problem.required');
  const selected = fields.map(field => mapping[field.key]).filter((value): value is string => !!value);
  if (selected.some(column => !columns.includes(column))) return t('rows.problem.missing');
  if (new Set(selected).size !== selected.length) return t('rows.problem.twice');
  return null;
}
