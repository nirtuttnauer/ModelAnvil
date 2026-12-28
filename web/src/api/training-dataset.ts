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
  issues: { code: string; severity: 'warning' | 'error'; message: string; count: number; rows: number[]; examples?: { row: number; message?: string; duplicate_of?: number }[] }[];
  health?: DatasetHealth;
}
export interface DatasetHealth {
  fixable?: Partial<Record<FixCode, number[]>>;
  checked_rows: number; conflicting_rows: number; near_duplicate_rows: number;
  labels: { label: string; count: number }[] | null;
  length: { median_tokens: number; p95_tokens: number; max_tokens: number; window_tokens: number; over_window: number; estimate: string } | null;
}
export type FixCode = 'conflicting_replies' | 'near_duplicates' | 'echo_replies' | 'missing_values';
const FIX_TEXT: Record<FixCode, (n: number) => string> = {
  conflicting_replies: n => `Keep the first reply, remove ${n === 1 ? 'the other' : `${n} others`}`,
  near_duplicates: n => `Remove ${n} ${n === 1 ? 'near-copy' : 'near-copies'}`,
  missing_values: n => `Remove ${n} ${n === 1 ? 'row' : 'rows'} without a value`,
  echo_replies: n => `Remove ${n} ${n === 1 ? 'echo reply' : 'echo replies'}`,
};
/** The one-click fix offered for a health issue, or null when there is nothing to remove. */
export function healthFix(health: DatasetHealth | undefined, code: string): { code: FixCode; rows: number[]; label: string } | null {
  const rows = health?.fixable?.[code as FixCode];
  return rows?.length && code in FIX_TEXT ? { code: code as FixCode, rows, label: FIX_TEXT[code as FixCode](rows.length) } : null;
}
export function fixedMessage(removed: number): string {
  return `Removed ${removed} ${removed === 1 ? 'row' : 'rows'} and checked the file again.`;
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
  const over = length.over_window ? `${length.over_window} ${length.over_window === 1 ? 'example is' : 'examples are'} longer than ${length.window_tokens} tokens and may be cut off by short training windows.` : `Every example fits in ${length.window_tokens} tokens.`;
  return `Typical example: about ${length.median_tokens} tokens (95% under ${length.p95_tokens}, longest ${length.max_tokens}). ${over}`;
}
export function healthVerdict(health: DatasetHealth | undefined): string {
  if (!health) return '';
  const problems = health.conflicting_rows + health.near_duplicate_rows;
  return problems ? `${problems} of ${health.checked_rows} unique examples look like near-copies or contradict another example.` : `No near-copies or contradicting examples among ${health.checked_rows} unique examples.`;
}
export interface TrainingSampleRow { sample_id?: string; source_group_id?: string; assigned_split?: string; blocks?: { role?: string; type?: string; text?: string }[] }
export function mappingFields(mode: TrainingColumnMapping['mode']): Array<{ key: keyof TrainingColumnMapping; label: string; required?: boolean }> {
  const required = mode === 'prompt_response' ? [{ key: 'prompt_field' as const, label: 'Prompt column', required: true }, { key: 'response_field' as const, label: 'Response column', required: true }]
    : mode === 'messages' ? [{ key: 'messages_field' as const, label: 'Messages column', required: true }]
    : mode === 'text' ? [{ key: 'text_field' as const, label: 'Text column', required: true }] : [];
  return mode === 'auto' ? [] : [...required, ...(mode === 'prompt_response' ? [{ key: 'context_field' as const, label: 'Additional context column' }, { key: 'system_field' as const, label: 'System instructions column' }] : []), { key: 'group_field', label: 'Source group column' }];
}
export function columnMappingError(mapping: TrainingColumnMapping, columns: string[]): string | null {
  const fields = mappingFields(mapping.mode);
  if (fields.some(field => field.required && !mapping[field.key])) return 'Map every required training field before previewing.';
  const selected = fields.map(field => mapping[field.key]).filter((value): value is string => !!value);
  if (selected.some(column => !columns.includes(column))) return 'A mapped column is missing from this file. Select an available column.';
  if (new Set(selected).size !== selected.length) return 'Map each training field to a different source column.';
  return null;
}
