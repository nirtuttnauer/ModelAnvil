import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { badRate, CANARY_DEFAULTS, canaryAvailable, canaryProgress, pct, topReasons } from '../src/api/canary.ts';
import { historyLabel } from '../src/api/deployments.ts';
import { rollout } from '../src/i18n/messages/areas/rollout.ts';

test('bad answer rates read as percents, and nothing before the first answer', () => {
  assert.equal(badRate({ requests: 0, bad: 0 }), null);
  assert.equal(badRate({ requests: 200, bad: 3 }), '1.5%');
  assert.equal(badRate({ requests: 5, bad: 5 }), '100%');
  assert.equal(badRate({ requests: 3, bad: 1 }), '33.3%');
});

test('progress counts toward the answers needed and stops there', () => {
  assert.deepEqual(canaryProgress({ canary: { requests: 7, bad: 0 }, min_requests: 20 }), { seen: 7, needed: 20 });
  assert.deepEqual(canaryProgress({ canary: { requests: 90, bad: 0 }, min_requests: 20 }), { seen: 20, needed: 20 });
});

test('the canary option shows only when the server lists canaries', () => {
  assert.equal(canaryAvailable(null), false);
  assert.equal(canaryAvailable([{ name: 'a' }]), false);
  assert.equal(canaryAvailable([{ name: 'a', canary: null }]), true);
});

test('defaults match the server', () => {
  const source = readFileSync(new URL('../../modelanvil/runners/canary.py', import.meta.url), 'utf8');
  assert.match(source, new RegExp(`DEFAULTS = \\{'percent': ${CANARY_DEFAULTS.percent}, 'min_requests': ${CANARY_DEFAULTS.min_requests}, 'minutes': ${CANARY_DEFAULTS.minutes}\\}`));
});

test('memory helpers', () => {
  assert.equal(pct(0.934), '93%');
  assert.equal(pct(null), null);
  const entry = { learned: { reasons: { too_long: 4, wrong: 8, empty: 4, other: 1 } } };
  assert.deepEqual(topReasons(entry), [['wrong', 8], ['empty', 4], ['too_long', 4]]);
  assert.equal(historyLabel({ action: 'canary', model_name: 'Bot', revision_no: 3 }), 'Promoted after a canary: Bot v3');
});

test('every rollout message has four languages and keeps its placeholders', () => {
  for (const [key, row] of Object.entries(rollout)) {
    assert.equal(row.length, 4, key);
    const names = text => [...text.matchAll(/\{(\w+)\}/g)].map(m => m[1]).sort().join();
    // A singular may spell out "one" instead of {count}, as Hebrew does.
    const expected = text => key.endsWith('.one') ? names(row[0]).split(',').filter(n => n !== 'count' || text.includes('{count}')).join() : names(row[0]);
    for (const text of row) assert.equal(names(text), expected(text), `${key}: ${text}`);
  }
});
