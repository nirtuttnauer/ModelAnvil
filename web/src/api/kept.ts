import { apiRequest } from './client.ts';
import type { CleanupKind } from './cleanup.ts';
import { getLocale } from '../i18n/index.ts';

/** What is stored, for how long, and what a shorter limit deletes (modelanvil/ops/stored_text.py). */
export interface KeptKind { kind: string; stays: string; where: 'database' | 'files' | 'both'; count: number | null; delete: string; runs: CleanupKind[] }
export interface Kept {
  period_days: number; period_range: [number, number]; unused_build_days: number | null; unused_range: [number, number];
  may_change: boolean; would_remove: Record<string, number> | null; kinds: KeptKind[];
}
export interface Limits { period_days?: number; unused_build_days?: number | null; agreed?: number }
export interface ComingBuild { build_id: string; name: string; version: number; last_used: string; removed_after: string }
export interface Coming { may_change: boolean; builds: ComingBuild[] }

const KEPT = '/api/v1/privacy/kept/';
const COMING = '/api/v1/privacy/coming-removals/';

export const readKept = (token: string, signal?: AbortSignal) => apiRequest<Kept>(KEPT, token, { signal });

export function readRemoved(token: string, limits: { period_days?: number; unused_build_days?: number }, signal?: AbortSignal) {
  const query = new URLSearchParams(Object.entries(limits).filter(([, days]) => days !== undefined).map(([name, days]) => [name, String(days)]));
  return apiRequest<Kept>(`${KEPT}?${query}`, token, { signal }).then(value => value.would_remove ?? {});
}

export const saveLimits = (token: string, limits: Limits) => apiRequest<Kept>(KEPT, token, { method: 'PATCH', body: JSON.stringify(limits) });
export const readComing = (token: string, signal?: AbortSignal) => apiRequest<Coming>(COMING, token, { signal });
export const comingShown = (token: string, ids: string[]) => apiRequest<Coming>(COMING, token, { method: 'POST', body: JSON.stringify({ shown: ids }) });
export const keepBuild = (token: string, id: string) => apiRequest<Coming>(COMING, token, { method: 'POST', body: JSON.stringify({ keep: id }) });

/** "7 days" in the person's language, with the right plural. */
export const inDays = (days: number, locale: string = getLocale()) => new Intl.NumberFormat(locale, { style: 'unit', unit: 'day', unitDisplay: 'long' }).format(days);

/** A whole number of days inside the range, or null while the field holds something else. */
export function validDays(text: string, [from, to]: [number, number]): number | null {
  const days = Number(text);
  return text.trim() && Number.isInteger(days) && days >= from && days <= to ? days : null;
}

/** What a period deletes: only the kinds that lose something. The period does not touch builds; they get a notice first. */
export function losses(removed: Record<string, number>): { kinds: [string, number][]; total: number } {
  const kinds = Object.entries(removed).filter(([kind, count]) => count > 0 && kind !== 'builds');
  return { kinds, total: kinds.reduce((sum, [, count]) => sum + count, 0) };
}

/** The last clean-up of one kind: a failure first, then a missing run, else the oldest success of its parts. */
export function lastClean(runs: CleanupKind[]): { state: 'none' | 'waiting' | 'failed' | 'late' | 'ok'; at: string | null } {
  if (!runs.length) return { state: 'none', at: null };
  const state = (['failed', 'late', 'waiting'] as const).find(name => runs.some(run => run.state === name)) ?? 'ok';
  return { state, at: runs.map(run => run.succeeded_at).filter((at): at is string => at !== null).sort()[0] ?? null };
}
