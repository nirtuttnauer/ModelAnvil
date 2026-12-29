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

test('health fixes name what they remove', async () => {
  const { healthFix, fixedMessage } = await import('../src/api/training-dataset.ts');
  const health = { checked_rows: 9, conflicting_rows: 1, near_duplicate_rows: 3, labels: null, length: null, fixable: { conflicting_replies: [4], near_duplicates: [5, 6, 7] } };
  assert.deepEqual(healthFix(health, 'conflicting_replies'), { code: 'conflicting_replies', rows: [4], label: 'Keep the first reply, remove the other' });
  assert.equal(healthFix(health, 'near_duplicates').label, 'Remove 3 near-copies');
  assert.equal(healthFix(health, 'label_imbalance'), null);
  assert.equal(healthFix(undefined, 'near_duplicates'), null);
  assert.equal(fixedMessage(1), 'Removed 1 row and checked the file again.');
});

test('a finding is told in the chosen language, and one the app does not know stays as the server wrote it', async () => {
  const { issueText, exampleText } = await import('../src/api/training-dataset.ts');
  const { setLocale } = await import('../src/i18n/index.ts');
  const missing = { code: 'missing_values', severity: 'error', count: 1, rows: [2], message: 'Column "reply" has missing or blank values. Fill every required value before previewing again.' };
  const unknown = { code: 'brand_new', severity: 'warning', count: 1, rows: [2], message: 'Something new.' };
  assert.equal(issueText(missing), missing.message);
  setLocale('he');
  try {
    assert.match(issueText(missing), /^בעמודה "reply"/);
    assert.equal(issueText(unknown), 'Something new.');
    assert.equal(exampleText(unknown, { row: 2, message: 'Bad role.' }), '\u2068Bad role.\u2069');
    assert.match(exampleText(unknown, { row: 2, duplicate_of: 1 }), /1/);
  } finally { setLocale('en'); }
});
