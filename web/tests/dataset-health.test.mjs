import test from 'node:test';
import assert from 'node:assert/strict';
import { healthVerdict, labelShares, lengthSummary } from '../src/api/training-dataset.ts';

test('label shares are whole numbers that add up to 100', () => {
  const shares = labelShares([{ label: 'spam', count: 1 }, { label: 'ok', count: 1 }, { label: 'unsure', count: 1 }]);
  assert.deepEqual(shares.map(item => item.percent).sort(), [33, 33, 34]);
  assert.equal(shares.reduce((sum, item) => sum + item.percent, 0), 100);
  assert.deepEqual(labelShares([]), []);
});

test('length summary mentions examples that exceed the short window', () => {
  const length = { median_tokens: 40, p95_tokens: 120, max_tokens: 300, window_tokens: 128, over_window: 2, estimate: '' };
  assert.match(lengthSummary(length), /about 40 tokens.*2 examples are longer than 128 tokens/);
  assert.match(lengthSummary({ ...length, over_window: 0 }), /Every example fits in 128 tokens/);
  assert.equal(lengthSummary(null), '');
});

test('verdict counts near-copies and contradictions together', () => {
  const health = { checked_rows: 50, conflicting_rows: 2, near_duplicate_rows: 3, labels: null, length: null };
  assert.equal(healthVerdict(health), '5 of 50 unique examples look like near-copies or contradict another example.');
  assert.match(healthVerdict({ ...health, conflicting_rows: 0, near_duplicate_rows: 0 }), /^No near-copies/);
  assert.equal(healthVerdict(undefined), '');
});
