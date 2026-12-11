import test from 'node:test';
import assert from 'node:assert/strict';
import { approveBuild, buildHash, buildLine, buildProgress, elapsedMinutes, isActive, overnightBuilds, percent, startBuild } from '../src/api/model-builds.ts';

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

const NOW = Date.parse('2026-12-11T08:00:00Z');
const step = (id, state) => ({ id, title: id === 'train' ? 'Train' : id, state, note: '', started_at: null, finished_at: null });
const made = (name, status, finished, extra = {}) => ({ build_id: name, name, status, step: 'train', error: '', created_at: '2026-12-10T22:00:00Z',
  started_at: '2026-12-10T22:00:00Z', finished_at: finished, steps: [step('write', 'done'), step('train', 'running'), step('deploy', 'pending')],
  verdict: null, evaluation: null, deployment: null, ...extra });

test('overnight scorecard keeps the last day, needs-you first, newest next', () => {
  const builds = [
    made('old', 'completed', '2026-12-09T07:00:00Z'),
    made('done', 'completed', '2026-12-11T06:00:00Z'),
    made('cancelled', 'cancelled', '2026-12-11T07:00:00Z'),
    made('running', 'running', null),
    made('stopped', 'failed', '2026-12-11T02:00:00Z'),
    made('waiting', 'waiting', null, { started_at: '2026-12-10T23:00:00Z' }),
  ];
  assert.deepEqual(overnightBuilds(builds, NOW).map(b => b.name), ['stopped', 'waiting', 'done', 'running']);
  assert.deepEqual(overnightBuilds([made('old', 'completed', '2026-12-09T07:00:00Z')], NOW), []);
});

test('scorecard lines say what happened or what is needed', () => {
  assert.deepEqual(buildLine(made('a', 'waiting', null)), { kind: 'approve' });
  assert.deepEqual(buildLine(made('a', 'failed', 'x', { error: 'Only 3 examples passed review.' })), { kind: 'failed', error: 'Only 3 examples passed review.' });
  assert.deepEqual(buildLine(made('a', 'running', null)), { kind: 'step', done: 1, total: 3, title: 'Train' });
  const evaluation = { outcome: 'better', cases: 10, base_passed: 1, trained_passed: 10, wins: 9, losses: 0, base_score: 0.1, trained_score: 1 };
  assert.deepEqual(buildLine(made('a', 'completed', 'x', { evaluation, deployment: 'triage' })),
    { kind: 'verdict', verdict: 'better', trained: 10, base: 1, cases: 10, deployment: 'triage' });
  assert.deepEqual(buildLine(made('a', 'completed', 'x')), { kind: 'finished' });
  assert.equal(buildHash('a b'), '#training?tab=configure&build=a%20b');
});
