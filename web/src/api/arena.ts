import { tp } from '../i18n/index.ts';
export interface HeadToHead { model: string; name: string; battles: number; score: number }
export interface ArenaRow { rank: number; model: string; name: string; rating: number; battles: number; wins: number; losses: number; ties: number; neither: number; win_rate: number | null; provisional: boolean; head_to_head: HeadToHead[] }
export interface Arena { models: ArenaRow[]; votes: number; method: { rating: string; start: number; k: number; provisional_below: number } }

export function percent(value: number | null): string {
  return value === null ? '—' : `${Math.round(value * 100)}%`;
}

/** Bar width for a rating, scaled between the lowest and highest rating on the board. */
export function ratingShare(rating: number, rows: ArenaRow[]): number {
  if (!rows.length) return 0;
  const values = rows.map(row => row.rating);
  const low = Math.min(...values) - 20, high = Math.max(...values);
  return high === low ? 1 : Math.max(0.06, (rating - low) / (high - low));
}

export function record(row: ArenaRow): string {
  return `${row.wins}–${row.losses}–${row.ties + row.neither}`;
}

/** One line on how a model did against its most frequent opponent. */
export function rivalry(row: ArenaRow): string {
  const top = row.head_to_head[0];
  if (!top) return '';
  return tp('arena.rivalry', top.battles, { score: percent(top.score), name: top.name });
}
