import { t } from '../i18n/index.ts';
/** Short, scannable timestamps for tables: "Today, 9:58 AM", "Yesterday, 3:20 PM", "Oct 9, 2:05 PM", or with the year when it differs. */
export function formatWhen(value: string | number | Date, now: number | Date = Date.now(), locale?: string): string {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return t('common.unknownTime');
  const today = new Date(now);
  const time = date.toLocaleTimeString(locale, { hour: 'numeric', minute: '2-digit' });
  const startOfDay = (d: Date) => new Date(d.getFullYear(), d.getMonth(), d.getDate()).getTime();
  const days = Math.round((startOfDay(today) - startOfDay(date)) / 86_400_000);
  if (days === 0 || days === 1) {
    // "today" / "yesterday" in the reader's language, capitalised for the start of a cell.
    const word = new Intl.RelativeTimeFormat(locale, { numeric: 'auto' }).format(-days, 'day');
    return `${word.charAt(0).toLocaleUpperCase(locale) + word.slice(1)}, ${time}`;
  }
  const sameYear = date.getFullYear() === today.getFullYear();
  return `${date.toLocaleDateString(locale, { month: 'short', day: 'numeric', ...(sameYear ? {} : { year: 'numeric' }) })}, ${time}`;
}

/** The full local timestamp, for a tooltip next to a short one. */
export function formatFullTime(value: string | number | Date, locale?: string): string {
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? t('common.unknownTime') : date.toLocaleString(locale, { dateStyle: 'full', timeStyle: 'medium' });
}
