import type { BuiltVersionName } from './model-names.ts';
import { apiPath, knownFault, ApiRequestError, getActiveProjectId, authHeaders } from './client.ts';

export interface ChatMessage { role: 'system' | 'user' | 'assistant'; content: string }
export interface LocalModel { modalities?: string[]; endpoint?: string; credential_id?: string; model?: string; id: string; name: string; built_version?: BuiltVersionName | null; format: string; load_tested: boolean; load_tested_devices?: string[]; chat_template: string; devices?: string[]; max_tokens?: number; context_limit?: number; tokenizer_kind?: string; base_model_id?: string | null; training_run_id?: string | null; owned_by?: string; deployment?: { name: string; model_version_id: string; model_name: string } }
/** The Playground lists model versions; deployment names are for connected apps. */
export function versionModels<T extends { deployment?: unknown }>(models: T[]): T[] { return models.filter(model => !model.deployment); }
export interface TokenUsage { prompt_tokens: number; completion_tokens: number; total_tokens: number }

export async function streamCompletion(token: string, body: Record<string, unknown>, signal: AbortSignal,
  onText: (text: string) => void, onUsage: (usage: TokenUsage) => void,
  fetchImpl: typeof fetch = fetch): Promise<string> {
  if (!token.trim()) throw new Error('Connect to your workspace before chatting.');
  const headers = authHeaders(token); headers.set('Content-Type', 'application/json');
  const project = getActiveProjectId();
  if (project) headers.set('X-Project-ID', project);
  const response = await fetchImpl(apiPath('/api/v1/inference/chat/completions'), { method: 'POST', headers,
    body: JSON.stringify({ ...body, stream: true, stream_options: { include_usage: true } }), signal, redirect: 'error' });
  if (!response.ok) {
    const error = await response.json().catch(() => null);
    throw new ApiRequestError(knownFault(error?.error) ?? (error?.error?.details?.map((d: { message: string }) => d.message).join(' ') || error?.error?.message || `Generation failed (${response.status}).`), response.status);
  }
  if (!response.headers.get('Content-Type')?.startsWith('text/event-stream') || !response.body) {
    throw new Error('The inference API did not return a token stream.');
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let pending = '', finished = false, requestId = '';
  try {
    while (!finished) {
      const { value, done } = await reader.read();
      pending += done ? decoder.decode() : decoder.decode(value, { stream: true });
      if (pending.length > 65536) throw new Error('Inference event exceeds its size limit.');
      let boundary;
      while ((boundary = pending.indexOf('\n\n')) !== -1) {
        const event = pending.slice(0, boundary); pending = pending.slice(boundary + 2);
        const data = event.split('\n').filter(line => line.startsWith('data: ')).map(line => line.slice(6)).join('\n');
        if (!data) continue;
        if (data === '[DONE]') { finished = true; break; }
        const chunk = JSON.parse(data);
        if (chunk.error) throw new Error(knownFault(chunk.error) ?? (chunk.error.message || 'Local generation failed.'));
        if (typeof chunk.id !== 'string' || !/^chatcmpl-[a-f0-9]{32}$/.test(chunk.id) || (requestId && requestId !== chunk.id)) {
          throw new Error('Inference stream returned an invalid request identity.');
        }
        requestId = chunk.id;
        const text = chunk.choices?.[0]?.delta?.content;
        if (typeof text === 'string') onText(text);
        if (chunk.usage) onUsage(chunk.usage);
      }
      if (done) {
        if (!finished) throw new Error('Inference stream ended before completion.');
        break;
      }
    }
  } finally {
    await reader.cancel().catch(() => undefined);
    reader.releaseLock();
  }
  if (!requestId) throw new Error('Inference stream returned no request identity.');
  return requestId.slice('chatcmpl-'.length);
}

/** One question, one whole answer. `servedBy` is the model version that answered, also when `model` is a name apps call. */
export async function askOnce(token: string, body: { model: string; message: string; max_tokens: number; temperature: number }, signal?: AbortSignal,
  fetchImpl: typeof fetch = fetch): Promise<{ text: string; servedBy: string }> {
  const headers = authHeaders(token); headers.set('Content-Type', 'application/json');
  const project = getActiveProjectId();
  if (project) headers.set('X-Project-ID', project);
  const { message, ...settings } = body;
  const response = await fetchImpl(apiPath('/api/v1/inference/chat/completions'), { method: 'POST', headers, signal, redirect: 'error',
    body: JSON.stringify({ ...settings, messages: [{ role: 'user', content: message }] }) });
  const value = await response.json().catch(() => null);
  if (!response.ok) throw new ApiRequestError(knownFault(value?.error) ?? (value?.error?.details?.map((d: { message: string }) => d.message).join(' ') || value?.error?.message || `Generation failed (${response.status}).`), response.status);
  const text = value?.choices?.[0]?.message?.content;
  if (typeof text !== 'string') throw new Error('The model returned no answer.');
  return { text, servedBy: /; model=([0-9a-f-]{36})/.exec(response.headers.get('X-ModelAnvil-Deployment') || '')?.[1] ?? body.model };
}
