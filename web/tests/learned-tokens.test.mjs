import test from 'node:test';
import assert from 'node:assert/strict';
import { isConversation, learnedSummary } from '../src/api/learned-tokens.ts';

test('plain text samples report their size only', () => {
  const sample = { sample_id: 'p', text_preview: 'abc', token_count: 3, token_ids: [1, 2, 3] };
  assert.equal(isConversation(sample), false);
  assert.equal(learnedSummary(sample), '3 tokens');
});

test('conversation samples say how many reply tokens are learned', () => {
  const sample = { sample_id: 'c', text_preview: 'User: hi', token_count: 4, token_ids: [1, 2, 3, 4], learned: [false, false, true, true], learned_token_count: 2 };
  assert.equal(isConversation(sample), true);
  assert.equal(learnedSummary(sample), '4 tokens · learns 2 reply tokens (50%)');
  assert.equal(learnedSummary({ ...sample, learned_token_count: 1 }), '4 tokens · learns 1 reply token (25%)');
});
