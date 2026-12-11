import { apiRequest } from './client.ts';

/** Phones as helpers (experimental, MODELANVIL_EXPERIMENTAL_PHONE_HELPER). */
export type PhoneState = 'working' | 'waiting' | 'offline' | 'needs_attention';
export const PHONE_REASONS = ['ready', 'unsupported', 'stopped', 'hidden', 'confirm_plugged', 'not_charging', 'charging_up', 'charger_weak', 'cooling'] as const;

export interface Phone {
  id: string; name: string; state: PhoneState; reason: string; charging: boolean | null; battery_percent: number | null;
  battery_supported: boolean; tokens_per_second: number | null; cases_done: number; model: string | null;
  last_seen_at: string | null; pool_id: number | null; pool_name: string | null;
}
export interface PhoneLinkState { enabled: boolean; running: boolean; port?: number; addresses?: string[]; fingerprint?: string; urls?: string[] }
export interface PhoneList { enabled: boolean; can_manage?: boolean; phones?: Phone[]; link?: PhoneLinkState | null; min_battery_percent?: number }
export interface PhonePairing { code: string; expires_at: string; urls: string[]; link: PhoneLinkState }

const BASE = '/api/v1/home-computers/phones/';
const json = (body: unknown): RequestInit => ({ method: 'POST', body: JSON.stringify(body) });

export const loadPhones = (token: string, signal?: AbortSignal) => apiRequest<PhoneList>(BASE, token, { signal }, 'organization');
export const addPhone = (token: string) => apiRequest<PhonePairing>(`${BASE}pairing/`, token, json({}), 'organization');
export const setPhoneLink = (token: string, enabled: boolean) => apiRequest<PhoneLinkState>(`${BASE}link/`, token, json({ enabled }), 'organization');
export const removePhone = (token: string, id: string) => apiRequest<void>(`${BASE}${id}/`, token, { method: 'DELETE' }, 'organization');

/** The reason key to show, or '' for one this version does not know. */
export type PhoneReason = typeof PHONE_REASONS[number];
export function reasonKey(reason: string): PhoneReason | '' {
  return (PHONE_REASONS as readonly string[]).includes(reason) ? reason as PhoneReason : '';
}

/** "4f1a 22c9" from a fingerprint prefix, for comparing with what the phone shows. */
export function groupFingerprint(fingerprint: string | undefined): string {
  return (fingerprint ?? '').slice(0, 8).match(/.{1,4}/g)?.join(' ') ?? '';
}

/** Whole minutes left until an ISO time, never below zero. */
export function minutesUntil(iso: string, now = Date.now()): number {
  return Math.max(0, Math.ceil((Date.parse(iso) - now) / 60000));
}
