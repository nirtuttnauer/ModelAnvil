import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { chatReport, defaultKind, defaultSetName, fixRate, PICKABLE_REASONS, REASONS, reportSnippet, sourceLabel } from '../src/api/failure-inbox.ts';
import { readEnglishSource } from './english-source.mjs';

const history = [{ role: 'system', content: 'Be brief.' }, { role: 'user', content: 'Hours?' }];

test('a Chat report carries the conversation, and the model only when it is a ModelAnvil model', () => {
  const local = chatReport(history, 'We never close.', '0190f3c2-7a1b-7c3d-8e4f-1234567890ab', 'wrong', '  Made up  ');
  assert.deepEqual(local, { source: 'chat', messages: history, reply: 'We never close.', reason: 'wrong', note: 'Made up', model: '0190f3c2-7a1b-7c3d-8e4f-1234567890ab' });
  assert.equal('model' in chatReport(history, 'x', 'openai:gpt', 'wrong', ''), false);
  assert.equal(chatReport(history, 'x', undefined, 'other', 'n'.repeat(900)).note.length, 500);
});

test('people pick only the reasons the server cannot find by itself', () => {
  for (const reason of ['truncated', 'empty', 'repeating']) assert.ok(REASONS.includes(reason) && !PICKABLE_REASONS.includes(reason));
  assert.ok(PICKABLE_REASONS.every(reason => REASONS.includes(reason)));
});

test('defaults: unsafe and off-topic questions should be declined, sets are named after the deployment', () => {
  assert.equal(defaultKind('unsafe'), 'decline');
  assert.equal(defaultKind('off_topic'), 'decline');
  assert.equal(defaultKind('wrong'), 'help');
  assert.equal(defaultSetName({ deployment_name: 'support-bot', model_name: 'SmolLM2' }), 'support-bot failures');
  assert.equal(defaultSetName({ deployment_name: '', model_name: '' }), 'Inbox failures');
  assert.equal(defaultSetName({ deployment_name: '', model_name: 'm'.repeat(100) }).length, 80);
  assert.equal(sourceLabel({ source: 'auto', deployment_name: 'support-bot', model_name: '' }), 'Caught automatically on support-bot');
});

test('the fix rate counts fixes and tests among handled failures', () => {
  assert.equal(fixRate({ new: 4, trained: 0, tested: 0, dismissed: 0 }), null);
  assert.equal(fixRate({ new: 0, trained: 2, tested: 1, dismissed: 1 }), 75);
});

test('the app snippet reports to the failures route with the completion id', () => {
  const snippet = reportSnippet('https://anvil.example/api/v1/inference', 'support-bot');
  assert.match(snippet, /https:\/\/anvil\.example\/api\/v1\/failures\//);
  assert.match(snippet, /"completion_id": reply\.id/);
  assert.match(snippet, /"deployment": "support-bot"/);
});

test('the inbox page offers both outcomes and says a question is never used for both', () => {
  const page = readEnglishSource(new URL('../src/pages/InboxPage.tsx', import.meta.url));
  for (const phrase of ['Fix it', 'Make it a test', 'Dismiss', 'never both', 'Catch obvious failures']) assert.ok(page.includes(phrase), phrase);
});

test('a model that sorts is corrected with its labels, and other models keep the reply editor', () => {
  const page = readFileSync(new URL('../src/pages/InboxPage.tsx', import.meta.url), 'utf8');
  assert.match(page, /row\.answers && draft\?\.mode !== 'test'/);
  assert.match(page, /row\.answers\.labels\.map/);
  const english = readEnglishSource(new URL('../src/pages/InboxPage.tsx', import.meta.url));
  for (const phrase of ['Which label is right?', "This reply is not one of the model's labels", 'What it should have said']) assert.ok(english.includes(phrase), phrase);
});

test('self-improvement helpers: gate accuracy change and local schedule hour', async () => {
  const { accuracyChange, localHour, ACTIVE_CYCLE } = await import('../src/api/failure-inbox.ts');
  assert.equal(accuracyChange({ baseline_accuracy: 0.81, candidate_accuracy: 0.934 }), '81% → 93%');
  assert.equal(accuracyChange({ baseline_accuracy: null, candidate_accuracy: 0.9 }), '');
  assert.equal(accuracyChange({}), '');
  assert.match(localHour(2, 'en-US', new Date(Date.UTC(2026, 11, 11))), /\d{1,2}:00/);
  // The page treats exactly the server's unfinished cycle states as running.
  const server = readFileSync(new URL('../../modelanvil/runners/self_improvement.py', import.meta.url), 'utf8').match(/^ACTIVE = \(([^)]*)\)/m)[1];
  assert.deepEqual(ACTIVE_CYCLE, [...server.matchAll(/'(\w+)'/g)].map(m => m[1]));
});
