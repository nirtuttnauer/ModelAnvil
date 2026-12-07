import test from 'node:test';
import assert from 'node:assert/strict';
import { captureSnippet, earlierTurns, hasSystemPrompt, lastQuestion, toggle } from '../src/api/traffic-capture.ts';

const convo = [
  { role: 'system', content: 'You are Acme support.' },
  { role: 'user', content: 'Hi' }, { role: 'assistant', content: 'Hello! How can I help?' },
  { role: 'user', content: '  Why was I charged twice?  ' },
];

test('shows the last question and earlier turns without the system prompt', () => {
  assert.equal(lastQuestion(convo), 'Why was I charged twice?');
  assert.deepEqual(earlierTurns(convo).map(m => m.content), ['Hi', 'Hello! How can I help?']);
  assert.deepEqual(earlierTurns([{ role: 'user', content: 'Only' }]), []);
  assert.equal(hasSystemPrompt(convo), true);
  assert.equal(hasSystemPrompt(convo.slice(1)), false);
  assert.equal(lastQuestion([]), '');
});

test('toggles model ids and writes a ready-to-paste client', () => {
  assert.deepEqual(toggle(['a'], 'b'), ['a', 'b']);
  assert.deepEqual(toggle(['a', 'b'], 'a'), ['b']);
  const snippet = captureSnippet('https://anvil.local/api/v1/inference', 'gpt-x');
  assert.match(snippet, /base_url="https:\/\/anvil\.local\/api\/v1\/inference"/);
  assert.match(snippet, /model="gpt-x"/);
});
