import test from 'node:test';
import assert from 'node:assert/strict';
import { buildsNeedingYou, markStopSeen, seenStops, titleWithCount } from '../src/api/build-notices.ts';

const now = Date.parse('2026-12-28T06:00:00Z');
const failed = (id, finished_at) => ({ build_id: id, status: 'failed', finished_at });

test('counts builds waiting for approval and stops not looked at yet', () => {
  const builds = [
    { build_id: 'a', status: 'waiting', finished_at: null },
    { build_id: 'b', status: 'running', finished_at: null },
    { build_id: 'c', status: 'completed', finished_at: '2026-12-28T05:00:00Z' },
    failed('d', '2026-12-28T04:00:00Z'), failed('e', '2026-12-28T03:00:00Z'), failed('old', '2026-12-26T03:00:00Z'),
  ];
  assert.equal(buildsNeedingYou(builds, [], now), 3);
  assert.equal(buildsNeedingYou(builds, ['d@2026-12-28T04:00:00Z'], now), 2);
});

test('a stop is seen once, and a second stop of the same build is new', () => {
  const store = new Map();
  globalThis.localStorage = { getItem: key => store.get(key) ?? null, setItem: (key, value) => store.set(key, value) };
  try {
    markStopSeen(failed('d', '2026-12-28T04:00:00Z')); markStopSeen(failed('d', '2026-12-28T04:00:00Z'));
    assert.deepEqual(seenStops(), ['d@2026-12-28T04:00:00Z']);
    assert.equal(buildsNeedingYou([failed('d', '2026-12-28T04:00:00Z')], seenStops(), now), 0);
    assert.equal(buildsNeedingYou([failed('d', '2026-12-28T05:30:00Z')], seenStops(), now), 1);
    store.set('modelanvil_seen_stopped_builds', '{broken');
    assert.deepEqual(seenStops(), []);
  } finally { delete globalThis.localStorage; }
});

test('the title carries the count only when there is one', () => {
  assert.equal(titleWithCount('Overview · ModelAnvil', 0), 'Overview · ModelAnvil');
  assert.equal(titleWithCount('Overview · ModelAnvil', 2), '(2) Overview · ModelAnvil');
});
