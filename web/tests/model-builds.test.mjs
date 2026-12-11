import test from 'node:test';
import assert from 'node:assert/strict';
import { approveBuild, buildProgress, elapsedMinutes, isActive, percent, startBuild } from '../src/api/model-builds.ts';

test('progress counts finished and skipped steps', () => {
  const steps = ['done', 'skipped', 'running', 'pending'].map((state, i) => ({ id: String(i), title: '', state, note: '', started_at: null, finished_at: null }));
  assert.deepEqual(buildProgress(steps), { done: 2, total: 4 });
});

test('helpers', () => {
  assert.equal(percent(0.8), '80%');
  assert.equal(percent(null), '');
  assert.equal(elapsedMinutes('2026-12-11T00:00:00Z', '2026-12-11T01:30:00Z'), 90);
  assert.equal(elapsedMinutes(null, null), null);
  assert.equal(isActive('waiting'), true);
  assert.equal(isActive('completed'), false);
});

test('starting and approving post to the build endpoints', async () => {
  const original = globalThis.fetch, calls = [];
  globalThis.fetch = async (input, init) => { calls.push([String(input), init.method, JSON.parse(init.body)]); return Response.json({ build_id: 'b1' }); };
  try {
    await startBuild('key', { name: 'x' }, { review: 'me', deploy: 'if_better' });
    await approveBuild('key', 'b1');
  } finally { globalThis.fetch = original; }
  assert.match(calls[0][0], /\/api\/v1\/model-builds\/$/);
  assert.deepEqual(calls[0][2], { spec: { name: 'x' }, review: 'me', deploy: 'if_better' });
  assert.match(calls[1][0], /\/model-builds\/b1\/approve\/$/);
});
