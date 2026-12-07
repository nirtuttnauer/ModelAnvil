import test from 'node:test';
import assert from 'node:assert/strict';
import { CONNECT_APPS, KEY_PLACEHOLDER, MAX_OUTPUT_TOKENS, connectionSnippet, createAppKey, inferenceBaseUrl } from '../src/api/connect-apps.ts';

const model = { id: '0190a1b2-0000-7000-8000-000000000001', name: "Juniper's assistant", context_limit: 4096, max_tokens: 512 };
const baseUrl = inferenceBaseUrl('http://127.0.0.1:8000/');

test('the base URL is the inference prefix that OpenAI clients extend with /chat/completions and /models', () => {
  assert.equal(baseUrl, 'http://127.0.0.1:8000/api/v1/inference');
});

test('every app gets a snippet with the base URL and model, and a placeholder until a key exists', () => {
  for (const { id } of CONNECT_APPS) {
    const text = connectionSnippet(id, { baseUrl, model });
    assert.ok(text.includes(baseUrl), id);
    assert.ok(text.includes(model.id), id);
    if (id !== 'opencode') assert.ok(text.includes(KEY_PLACEHOLDER), id);
    assert.ok(connectionSnippet(id, { baseUrl, model, key: 'ma_secret' }).includes('ma_secret'), id);
  }
});

test('OpenCode config is valid JSON with output capped at the local reply limit', () => {
  const config = JSON.parse(connectionSnippet('opencode', { baseUrl, model }));
  const provider = config.provider.modelanvil;
  assert.equal(provider.npm, '@ai-sdk/openai-compatible');
  assert.equal(provider.options.apiKey, '{env:MODELANVIL_API_KEY}');
  assert.deepEqual(provider.models[model.id].limit, { context: 4096, output: MAX_OUTPUT_TOKENS });
});

test('shell snippets quote values that contain apostrophes', () => {
  const curl = connectionSnippet('curl', { baseUrl, model, key: "it's" });
  assert.ok(curl.includes("'Authorization: Bearer it'\\''s'"));
  const body = curl.split("-d '")[1].slice(0, -1).replaceAll("'\\''", "'");
  assert.equal(JSON.parse(body).model, model.id);
});

test('created keys are engineer keys scoped to the selected project', async () => {
  const original = globalThis.fetch; let sent;
  globalThis.fetch = async (input, init) => { sent = { url: String(input), body: JSON.parse(init.body), project: init.headers.get('X-Project-ID') }; return Response.json({ id: 'k', name: 'n', secret: 's' }, { status: 201 }); };
  try { await createAppKey('token', 'project-1', 'Continue', new Date('2026-12-07T00:00:00Z')); } finally { globalThis.fetch = original; }
  assert.deepEqual(sent, { url: '/api/v1/api-keys/', body: { name: 'Connected app · Continue · 2026-12-07', role: 'engineer', project: 'project-1' }, project: null });
});
