import test from 'node:test';
import assert from 'node:assert/strict';
import { formatWhen } from '../src/api/time.ts';

const now = new Date(2026, 11, 7, 14, 0);
test('today and yesterday read as words', () => {
  assert.equal(formatWhen(new Date(2026, 11, 7, 9, 58), now, 'en-US'), 'Today, 9:58 AM');
  assert.equal(formatWhen(new Date(2026, 11, 6, 15, 20), now, 'en-US'), 'Yesterday, 3:20 PM');
});
test('older dates drop the year only when it matches', () => {
  assert.equal(formatWhen(new Date(2026, 9, 9, 14, 5), now, 'en-US'), 'Oct 9, 2:05 PM');
  assert.equal(formatWhen(new Date(2025, 9, 9, 14, 5), now, 'en-US'), 'Oct 9, 2025, 2:05 PM');
});
test('bad input says so', () => { assert.equal(formatWhen('not a date', now), 'Unknown time'); });
test('today and yesterday follow the language', () => {
  assert.equal(formatWhen(new Date(2026, 11, 7, 9, 58), now, 'de').split(',')[0], 'Heute');
  assert.equal(formatWhen(new Date(2026, 11, 6, 9, 58), now, 'es').split(',')[0], 'Ayer');
});
