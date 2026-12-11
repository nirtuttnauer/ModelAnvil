import { apiRequest } from './client.ts';

/** Training on another computer at home (experimental, MODELANVIL_EXPERIMENTAL_HOME_TRAINING). */
export type HomeComputerState = 'ready' | 'busy' | 'offline' | 'needs_attention';

export interface HomeComputer {
  id: string; name: string; address: string; port: number; state: HomeComputerState; message: string;
  device: string | null; backend: string | null; device_count: number | null; memory_bytes: number | null; platform: string | null;
  last_seen_at: string | null; pool_id: number | null; pool_name: string; fingerprint: string;
}

export interface HelperMode {
  enabled: boolean; running: boolean; name?: string; port?: number; addresses?: string[]; code?: string | null;
  code_expires_at?: number; fingerprint?: string; paired?: { name: string; paired_at: string }[]; busy?: boolean;
}

export interface HomeComputerList { enabled: boolean; can_manage?: boolean; computers?: HomeComputer[]; helper?: HelperMode | null }
export interface FoundComputer { name: string; helper_id: string; address: string; port: number; paired: boolean }

const BASE = '/api/v1/home-computers/';
const json = (body: unknown): RequestInit => ({ method: 'POST', body: JSON.stringify(body) });

export const loadHomeComputers = (token: string, signal?: AbortSignal) => apiRequest<HomeComputerList>(BASE, token, { signal }, 'organization');
export const discoverHomeComputers = (token: string) => apiRequest<{ found: FoundComputer[] }>(`${BASE}discover/`, token, json({}), 'organization');
export const pairHomeComputer = (token: string, address: string, port: number, code: string) =>
  apiRequest<HomeComputer>(`${BASE}pair/`, token, json({ address, port, code }), 'organization');
export const checkHomeComputer = (token: string, id: string) => apiRequest<HomeComputer>(`${BASE}${id}/`, token, json({}), 'organization');
export const removeHomeComputer = (token: string, id: string) => apiRequest<void>(`${BASE}${id}/`, token, { method: 'DELETE' }, 'organization');
export const setHelperMode = (token: string, body: { enabled?: boolean; new_code?: boolean }) =>
  apiRequest<HelperMode>(`${BASE}helper/`, token, json(body), 'organization');

export const DEFAULT_HELPER_PORT = 47870;

/** "Apple GPU · 36 GiB" or "2 × NVIDIA RTX 4090 · 24 GiB" (memory per device). */
export function deviceSummary(computer: Pick<HomeComputer, 'device' | 'device_count' | 'memory_bytes'>): string {
  if (!computer.device) return '';
  const count = computer.device_count && computer.device_count > 1 ? `${computer.device_count} × ` : '';
  const memory = computer.memory_bytes ? ` · ${Math.round(computer.memory_bytes / 1024 ** 3)} GiB` : '';
  return `${count}${computer.device}${memory}`;
}

/** Whole minutes left on a pairing code, never below zero. */
export function minutesLeft(expiresAt: number | undefined, now = Date.now()): number {
  return expiresAt ? Math.max(0, Math.ceil((expiresAt * 1000 - now) / 60000)) : 0;
}

export const CODE_LENGTH = 16;

/** Accept "abcd efgh jklm npqr" and show it the way the helper does. */
export function formatCode(raw: string): string {
  const clean = raw.toUpperCase().replace(/[^0-9A-Z]/g, '').slice(0, CODE_LENGTH);
  return clean.match(/.{1,4}/g)?.join('-') ?? '';
}
