import { getLocale, t } from '../../i18n/index.ts';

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
