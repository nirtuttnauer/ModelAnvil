/** Weighted dataset mixtures (POST /dataset-revisions/mix/). */
import { t, tp } from '../i18n/index.ts';

export type Curriculum = 'shuffle' | 'short_to_long' | 'staged';
export interface MixComponent { revision: number; label: string; weight: number; trainRows: number | null }
export interface MixSourceReport { label: string; name: string; weight: number; available: number; requested: number; used: number; repeated: number; shortfall: number }
export interface MixReport {
  train_rows: number; validation_rows: number; test_rows: number; duplicates_removed: number; held_out_overlap_removed: number;
  curriculum: Curriculum; sources: MixSourceReport[]; shares: Record<string, number>;
}
export interface MixPreview { report: MixReport; preview: { source: string; text: string }[]; recipe_digest: string }

// Getters so each lookup reads the active language.
export const CURRICULUM_LABELS: Record<Curriculum, { label: string; hint: string }> = {
  get shuffle() { return { label: t('mix.order.shuffle'), hint: t('mix.order.shuffleHint') }; },
  get short_to_long() { return { label: t('mix.order.shortToLong'), hint: t('mix.order.shortToLongHint') }; },
  get staged() { return { label: t('mix.order.staged'), hint: t('mix.order.stagedHint') }; },
};

/** Planned training rows per source from the weights, before duplicates and caps (largest-remainder rounding). */
export function plannedShares(components: MixComponent[], total: number | null): Array<{ label: string; rows: number; share: number }> {
  const weightSum = components.reduce((sum, item) => sum + (item.weight > 0 ? item.weight : 0), 0);
  if (!components.length || weightSum <= 0) return [];
  const size = total ?? components.reduce((sum, item) => sum + (item.trainRows ?? 0), 0);
  const exact = components.map(item => size * Math.max(0, item.weight) / weightSum);
  const rows = exact.map(Math.floor);
  const order = exact.map((value, index) => [value - rows[index], index] as const).sort((a, b) => b[0] - a[0]);
  for (let i = 0; i < size - rows.reduce((a, b) => a + b, 0); i++) rows[order[i % order.length][1]] += 1;
  return components.map((item, index) => ({ label: item.label, rows: rows[index], share: Math.max(0, item.weight) / weightSum }));
}

/** Plain-language notes about a previewed mixture, most important first. */
export function mixNotes(report: MixReport): string[] {
  const notes: string[] = [];
  const short = report.sources.filter(source => source.shortfall > 0);
  for (const source of short) notes.push(t('mix.note.short', { name: source.name, available: String(source.available), used: String(source.used), requested: String(source.requested) }));
  const repeated = report.sources.filter(source => source.repeated > 0);
  if (repeated.length) notes.push(t('mix.note.repeated', { list: repeated.map(source => t('mix.note.repeats', { name: source.name, count: String(source.repeated) })).join('; ') }));
  if (report.duplicates_removed) notes.push(tp('mix.note.duplicates', report.duplicates_removed));
  if (report.held_out_overlap_removed) notes.push(tp('mix.note.overlap', report.held_out_overlap_removed));
  return notes;
}

export function mixRequest(components: MixComponent[], options: { total: number | null; curriculum: Curriculum; maxRepeat: number }) {
  return { components: components.map(item => ({ dataset_revision: item.revision, weight: item.weight })),
    ...(options.total ? { total_train: options.total } : {}), curriculum: options.curriculum, max_repeat: options.maxRepeat };
}
