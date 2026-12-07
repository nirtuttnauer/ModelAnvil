import test from 'node:test';
import assert from 'node:assert/strict';
import { chatExamplesFile } from '../src/api/chat-examples.ts';
test('saved chat examples download as a JSONL file', async () => {
  let seen;
  const file = await chatExamplesFile('key', async (url, init) => { seen = { url, auth: init.headers.get('Authorization') }; return new Response('{"messages":[]}\n', { status: 200 }); });
  assert.equal(file.name, 'chat-examples.jsonl'); assert.match(seen.url, /chat-examples\/export\/$/); assert.match(seen.auth, /key/);
  assert.equal(await file.text(), '{"messages":[]}\n');
});
test('empty or failed downloads explain themselves', async () => {
  await assert.rejects(chatExamplesFile('key', async () => new Response('', { status: 200 })), /No examples/);
  await assert.rejects(chatExamplesFile('key', async () => new Response('x', { status: 403 })), /403/);
});
