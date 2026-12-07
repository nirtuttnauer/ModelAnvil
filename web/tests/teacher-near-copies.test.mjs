import test from 'node:test';
import assert from 'node:assert/strict';
import { NEAR_COPY, generatorMessages, nearestCopy, similarity, verificationSummary } from '../src/api/teacher-data.ts';

test('similarity ignores case and punctuation and is symmetric', () => {
  assert.equal(similarity('Can I get a refund?', 'can i get a REFUND'), 1);
  assert.equal(similarity('a b', 'c d'), 0);
  assert.equal(similarity('', 'anything'), 0);
  const a = 'How do I reset my password today', b = 'How do I reset my password';
  assert.equal(similarity(a, b), similarity(b, a));
  assert.ok(similarity(a, b) >= NEAR_COPY);
});

test('nearestCopy returns the closest earlier message above the threshold', () => {
  const earlier = [{ id: '0', input: 'What are your opening hours on Sunday?' }, { id: '1', input: 'Can I return shoes I already wore outside?' }];
  assert.equal(nearestCopy('Can I return shoes that I already wore outside?', earlier)?.id, '1');
  assert.equal(nearestCopy('Do you ship to Canada?', earlier), null);
  assert.equal(nearestCopy('anything', []), null);
});

test('the generator is told what not to repeat', () => {
  const brief = { mode: 'assistant', task: 'Answer store questions', rules: '', count: 12, offTopicShare: 0.2 };
  const plan = { dimension: 'topic', value: 'returns', target: 'help' };
  assert.doesNotMatch(generatorMessages(brief, plan)[1].content, /already written/);
  assert.match(generatorMessages(brief, plan, [], '', 'Can I return worn shoes?')[1].content, /already written[\s\S]*Can I return worn shoes\?/);
});

test('the summary counts skipped near-copies', () => {
  const base = { plan: { dimension: 'd', value: 'v', target: 'help' }, answer: '', include: false, verdicts: [], rewritten: false };
  const summary = verificationSummary([{ ...base, id: '0', input: 'x', status: 'verified', include: true }, { ...base, id: '1', input: 'x', status: 'repeat', copyOf: '0' }]);
  assert.equal(summary.repeats, 1);
  assert.equal(summary.verified, 1);
});
