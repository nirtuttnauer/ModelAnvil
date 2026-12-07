import test from 'node:test';
import assert from 'node:assert/strict';
import { formatRate, formatSeconds, newTiming, recordChunk, speedStats } from '../src/api/generation-stats.ts';
test('speed counts the decode phase and time to first token separately', () => {
  let t = newTiming(1000);
  t = recordChunk(t, 1500);   // first token after 500 ms
  for (let i = 1; i <= 10; i++) t = recordChunk(t, 1500 + i * 100);
  const live = speedStats(t);
  assert.equal(live.firstTokenSeconds, 0.5); assert.equal(live.estimated, true); assert.equal(live.outputTokens, 11);
  assert.equal(live.tokensPerSecond, 10);
  const final = speedStats(t, 21);
  assert.equal(final.estimated, false); assert.equal(final.tokensPerSecond, 20);
});
test('no tokens or one token gives no rate', () => {
  assert.deepEqual(speedStats(undefined, 5), { tokensPerSecond: null, firstTokenSeconds: null, outputTokens: 5, estimated: false });
  assert.equal(speedStats(recordChunk(newTiming(0), 10), 1).tokensPerSecond, null);
});
test('formatting', () => {
  assert.equal(formatRate(42.345), '42.3'); assert.equal(formatRate(123.4), '123'); assert.equal(formatRate(null), '—');
  assert.equal(formatSeconds(0.384), '384 ms'); assert.equal(formatSeconds(2.5), '2.50 s');
});
