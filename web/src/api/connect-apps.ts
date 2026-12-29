import type { BuiltVersionName } from './model-names.ts';
import { apiRequest } from './client.ts';

export type ConnectApp = 'curl' | 'python' | 'continue' | 'aider' | 'opencode' | 'open-webui';
export const CONNECT_APPS: { id: ConnectApp; label: string; note: string }[] = [
  { id: 'curl', label: 'curl', note: 'Check the connection from a terminal.' },
  { id: 'python', label: 'OpenAI Python SDK', note: 'Any OpenAI SDK works the same way: set the base URL and API key.' },
  { id: 'continue', label: 'Continue', note: 'Add this model to ~/.continue/config.yaml for chat in VS Code or JetBrains.' },
  { id: 'aider', label: 'Aider', note: 'Pair-program in your terminal. Set the key in your shell first.' },
  { id: 'opencode', label: 'OpenCode', note: 'Add this provider to opencode.json, then pick it with /models.' },
  { id: 'open-webui', label: 'Open WebUI', note: 'Admin settings → Connections → OpenAI API → add a connection.' },
];
export const KEY_PLACEHOLDER = '<your-modelanvil-api-key>';
/** Local runtimes answer with at most this many tokens per reply. */
export const MAX_OUTPUT_TOKENS = 256;

export interface ConnectModel { id: string; name: string; built_version?: BuiltVersionName | null; /** Set when `name` is the name an app calls. */ deployment?: { name: string; model_version_id: string }; context_limit?: number | null; max_tokens?: number | null }
export interface CreatedKey { id: string; name: string; secret: string }

export function inferenceBaseUrl(origin: string): string {
  return `${origin.replace(/\/+$/, '')}/api/v1/inference`;
}

export function loadConnectModels(token: string, signal?: AbortSignal) {
  return apiRequest<{ data: ConnectModel[] }>('/api/v1/inference/models/', token, { signal }).then(value => value.data);
}

/** An address on this computer answers nobody else, and only while ModelAnvil is open. Any other one is a server's. */
export function onlyThisComputer(origin: string): boolean {
  return /^(localhost|127(\.\d+){3}|\[::1\])$/i.test(new URL(origin).hostname);
}

/** A project-scoped engineer key, so the app can chat with this project's models and nothing in other projects. */
export function createAppKey(token: string, project: string, app: string, now = new Date()) {
  return apiRequest<CreatedKey>('/api/v1/api-keys/', token, { method: 'POST', body: JSON.stringify({
    name: `Connected app · ${app} · ${now.toISOString().slice(0, 10)}`, role: 'engineer', project }) }, 'organization');
}

const quote = (value: string) => `'${value.replaceAll("'", "'\\''")}'`;

/** One request in a code sample: what to ask, and the settings to ask it with. */
export interface SampleRequest { example?: string; max_tokens?: number; temperature?: number }

export function connectionSnippet(app: ConnectApp, { baseUrl, model, key, request = {} }: { baseUrl: string; model: ConnectModel; key?: string; request?: SampleRequest }): string {
  const secret = key || KEY_PLACEHOLDER, context = model.context_limit || 2048, output = Math.min(model.max_tokens || MAX_OUTPUT_TOKENS, MAX_OUTPUT_TOKENS);
  const message = { role: 'user', content: request.example || 'Say hello.' }, tokens = request.max_tokens ?? 64;
  const settings = request.temperature === undefined ? {} : { temperature: request.temperature };
  switch (app) {
    case 'curl': return [
      `curl ${quote(`${baseUrl}/chat/completions`)} \\`,
      `  -H ${quote(`Authorization: Bearer ${secret}`)} \\`,
      `  -H 'Content-Type: application/json' \\`,
      `  -d ${quote(JSON.stringify({ model: model.id, messages: [message], max_tokens: tokens, ...settings }))}`,
    ].join('\n');
    case 'python': return [
      'from openai import OpenAI',
      '',
      `client = OpenAI(base_url=${JSON.stringify(baseUrl)}, api_key=${JSON.stringify(secret)})`,
      'reply = client.chat.completions.create(',
      `    model=${JSON.stringify(model.id)},  # ${model.name.replaceAll('\n', ' ')}`,
      `    messages=[{"role": "user", "content": ${JSON.stringify(message.content)}}],`,
      `    max_tokens=${tokens},`,
      ...(request.temperature === undefined ? [] : [`    temperature=${request.temperature},`]),
      ')',
      'print(reply.choices[0].message.content)',
    ].join('\n');
    case 'continue': return [
      'models:',
      `  - name: ${JSON.stringify(`ModelAnvil · ${model.name}`)}`,
      '    provider: openai',
      `    model: ${JSON.stringify(model.id)}`,
      `    apiBase: ${JSON.stringify(baseUrl)}`,
      `    apiKey: ${JSON.stringify(secret)}`,
      '    defaultCompletionOptions:',
      `      contextLength: ${context}`,
      `      maxTokens: ${output}`,
      '    roles: [chat, edit]',
    ].join('\n');
    case 'aider': return [
      `export OPENAI_API_BASE=${quote(baseUrl)}`,
      `export OPENAI_API_KEY=${quote(secret)}`,
      `aider --model ${quote(`openai/${model.id}`)} --edit-format whole --no-stream`,
    ].join('\n');
    case 'opencode': return JSON.stringify({
      $schema: 'https://opencode.ai/config.json',
      provider: { modelanvil: { npm: '@ai-sdk/openai-compatible', name: 'ModelAnvil',
        options: { baseURL: baseUrl, apiKey: key ? key : '{env:MODELANVIL_API_KEY}' },
        models: { [model.id]: { name: model.name, limit: { context, output } } } } },
    }, null, 2);
    case 'open-webui': return [`URL: ${baseUrl}`, `Key: ${secret}`, `Model ID: ${model.id}`].join('\n');
  }
}
