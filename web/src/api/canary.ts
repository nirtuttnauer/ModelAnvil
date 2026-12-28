import type { BuiltVersionName } from './model-names.ts';
import { apiRequest } from './client.ts';
import type { Deployment } from './deployments.ts';

// Experimental: canary rollouts and model memory on named deployments.

export type CanaryStatus = 'running' | 'promoted' | 'rolled_back' | 'stopped' | 'cancelled';
export interface ArmCounts { requests: number; bad: number }
export interface Canary {
  canary_id: string; status: CanaryStatus; reason: string; percent: number; min_requests: number; minutes: number;
  candidate_version_id: string | null; candidate_label: string; built_version?: BuiltVersionName | null; stable: ArmCounts; canary: ArmCounts;
  pending: 'promote' | 'rollback' | 'stop' | null; started_by: string; finished_by: string;
  created_at: string; decide_after: string; finished_at: string | null;
}
export interface CanaryState { available: boolean; flag: string; running: Canary | null; recent: Canary[] }
/** The server's defaults for a new canary (modelanvil/runners/canary.py DEFAULTS). */
export const CANARY_DEFAULTS = { percent: 5, min_requests: 20, minutes: 30 } as const;
export interface CanaryInput { model_version: string; percent?: number; min_requests?: number; minutes?: number }

const canaryPath = (name: string) => `/api/v1/deployments/${encodeURIComponent(name)}/canary/`;
export const loadCanary = (token: string, name: string, signal?: AbortSignal) => apiRequest<CanaryState>(canaryPath(name), token, { signal });
export const startCanary = (token: string, name: string, input: CanaryInput) =>
  apiRequest<CanaryState>(canaryPath(name), token, { method: 'POST', body: JSON.stringify(input) });
export const promoteCanary = (token: string, name: string) =>
  apiRequest<{ canary: Canary; deployment: Deployment }>(`${canaryPath(name)}promote/`, token, { method: 'POST' });
export const rollbackCanary = (token: string, name: string) =>
  apiRequest<{ canary: Canary; deployment: Deployment }>(`${canaryPath(name)}rollback/`, token, { method: 'POST' });

/** True when the server lists canaries on deployments (the flag is on). */
export const canaryAvailable = (deployments: Deployment[] | null | undefined) => !!deployments?.some(d => 'canary' in d);

/** Share of bad answers as a whole percent with one decimal when needed, such as "1.5%", or null with no answers. */
export function badRate({ requests, bad }: ArmCounts): string | null {
  if (!requests) return null;
  const value = Math.round((bad / requests) * 1000) / 10;
  return `${value}%`;
}

/** How far the canary is toward deciding: answers seen out of answers needed, capped at the need. */
export function canaryProgress(c: Pick<Canary, 'canary' | 'min_requests'>): { seen: number; needed: number } {
  return { seen: Math.min(c.canary.requests, c.min_requests), needed: c.min_requests };
}

export type MemoryHow = 'deploy' | 'canary' | 'rollback';
export interface MemoryFix { reason: string; question: string; bad: string; fixed: string }
export interface MemoryEntry {
  entry_id: string; sequence: number; how: MemoryHow; model_version_id: string; previous_version_id: string | null;
  model_name: string; built_version?: BuiltVersionName | null; revision_no: number; actor: string; at: string;
  learned: {
    source?: 'self_improvement' | 'training_run' | 'rollback' | 'none';
    fix_count?: number; reasons?: Record<string, number>; fixes?: MemoryFix[]; text_expired?: boolean; example_count?: number;
    training_run_id?: string | null; dataset?: string; rows?: number | null; total_steps?: number; base_model?: string; verdict?: string | null;
  };
  scores: { candidate_accuracy?: number; baseline_accuracy?: number; sample_count?: number; improved_slices?: string[]; regressed_slices?: string[] };
  canary: { percent?: number; minutes?: number; requests?: number; bad?: number; live_requests?: number; live_bad?: number };
}
export interface ModelMemory {
  available: boolean; flag: string; live_sequence?: number | null; versions?: number; fixes?: number;
  first_accuracy?: number | null; latest_accuracy?: number | null; entries: MemoryEntry[];
}
export const loadMemory = (token: string, name: string, signal?: AbortSignal) =>
  apiRequest<ModelMemory>(`/api/v1/deployments/${encodeURIComponent(name)}/memory/`, token, { signal });

export const pct = (value: number | null | undefined) => typeof value === 'number' ? `${Math.round(value * 100)}%` : null;

/** The fix reasons of an entry, most common first, such as [["wrong", 8], ["too_long", 4]]. */
export function topReasons(entry: MemoryEntry, limit = 3): [string, number][] {
  return Object.entries(entry.learned.reasons ?? {}).sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0])).slice(0, limit);
}
