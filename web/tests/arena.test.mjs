import test from 'node:test';
import assert from 'node:assert/strict';
import { percent, ratingShare, record, rivalry } from '../src/api/arena.ts';
const row = (rating, extra = {}) => ({ rank: 1, model: 'm', name: 'M', rating, battles: 3, wins: 2, losses: 0, ties: 1, neither: 0, win_rate: 0.8333, provisional: true, head_to_head: [], ...extra });
test('leaderboard formatting', () => {
  assert.equal(percent(0.8333), '83%'); assert.equal(percent(null), '—');
  assert.equal(record(row(1000, { neither: 2 })), '2–0–3');
  assert.equal(rivalry(row(1000)), '');
  assert.equal(rivalry(row(1000, { head_to_head: [{ model: 'b', name: 'Base', battles: 1, score: 1 }] })), '100% against Base over 1 vote');
});
test('rating bars scale between the lowest and highest rating', () => {
  const rows = [row(1040), row(960)];
  assert.equal(ratingShare(1040, rows), 1);
  assert.ok(ratingShare(960, rows) > 0 && ratingShare(960, rows) < 0.3);
  assert.equal(ratingShare(1000, [row(1000)]), 1);
  assert.equal(ratingShare(1000, []), 0);
});
