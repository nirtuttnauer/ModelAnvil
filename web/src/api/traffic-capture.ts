// Record what a strong model answers your real users, then keep the good replies as training examples.
import { apiRequest } from './client.ts';
import type { ChatMessage } from './inference.ts';

export type CaptureStatus = 'new' | 'kept' | 'dismissed';
export interface CaptureSettings { enabled: boolean; model_ids: string[]; counts: Record<CaptureStatus, number>; limit: number }
export interface CapturedExchange {
  exchange_id: string; model_ref: string; model_name: string; messages: ChatMessage[]; reply: string;
  usage: { prompt_tokens?: number; completion_tokens?: number } | null; elapsed_seconds: number | null; status: CaptureStatus; created_at: string;
}

const PATH = '/api/v1/captured-exchanges/';

export const loadSettings = (token: string, signal?: AbortSignal) => apiRequest<CaptureSettings>(`${PATH}settings/`, token, { signal });
export const saveSettings = (token: string, value: { enabled: boolean; model_ids: string[] }) =>
  apiRequest<CaptureSettings>(`${PATH}settings/`, token, { method: 'PUT', body: JSON.stringify(value) });
export const loadExchanges = (token: string, signal?: AbortSignal) =>
  apiRequest<{ results: CapturedExchange[]; count?: number }>(`${PATH}?status=new`, token, { signal });
export const keepExchange = (token: string, id: string, reply?: string) =>
  apiRequest<CapturedExchange>(`${PATH}${id}/keep/`, token, { method: 'POST', body: JSON.stringify(reply === undefined ? {} : { reply }) });
export const dismissExchange = (token: string, id: string) => apiRequest<CapturedExchange>(`${PATH}${id}/dismiss/`, token, { method: 'POST' });
export const clearExchanges = (token: string) => apiRequest<{ deleted: number }>(`${PATH}clear/`, token, { method: 'POST' });

/** The question a reviewer needs to judge the reply: the last user turn. */
export function lastQuestion(messages: ChatMessage[]): string {
  return [...messages].reverse().find(m => m.role === 'user')?.content.trim() ?? '';
}

/** Earlier turns shown as context, without the system prompt (usually long and identical across rows). */
export function earlierTurns(messages: ChatMessage[]): ChatMessage[] {
  const last = messages.map(m => m.role).lastIndexOf('user');
  return messages.slice(0, Math.max(0, last)).filter(m => m.role !== 'system');
}

export function hasSystemPrompt(messages: ChatMessage[]): boolean {
  return messages.some(m => m.role === 'system' && m.content.trim());
}

export function toggle(ids: string[], id: string): string[] {
  return ids.includes(id) ? ids.filter(value => value !== id) : [...ids, id];
}

export function captureSnippet(baseUrl: string, model: string): string {
  return [
    'from openai import OpenAI',
    '',
    `client = OpenAI(base_url="${baseUrl}", api_key="<your-modelanvil-api-key>")`,
    `reply = client.chat.completions.create(model="${model}", messages=[{"role": "user", "content": "Hi"}])`,
  ].join('\n');
}
