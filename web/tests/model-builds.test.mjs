import test from 'node:test';
import assert from 'node:assert/strict';
import { build as texts } from '../src/i18n/messages/areas/build.ts';
import { approveBuild, buildHash, buildLine, buildProgress, buildTimes, elapsedMinutes, isActive, overnightBuilds, percent, startBuild, deployBuildAnyway } from '../src/api/model-builds.ts';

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

test('working and waiting time are shown apart, and old builds have neither', () => {
  assert.deepEqual(buildTimes({ worked_seconds: 2531, waited_seconds: 3910 }), { worked: 42 * 60_000, waited: 65 * 60_000 });
  assert.deepEqual(buildTimes({ worked_seconds: 12, waited_seconds: 40 }), { worked: 12_000, waited: 0 });
  assert.deepEqual(buildTimes({ worked_seconds: 0, waited_seconds: null }), { worked: 0, waited: 0 });
  assert.equal(buildTimes({ worked_seconds: null, waited_seconds: null }), null);
  assert.equal(buildTimes({}), null);
  for (const key of ['build.worked', 'build.waited']) assert.equal(texts[key].filter(row => row.includes('{time}')).length, 4);
});

test('starting and approving post to the build endpoints', async () => {
  const original = globalThis.fetch, calls = [];
  globalThis.fetch = async (input, init) => { calls.push([String(input), init.method, JSON.parse(init.body)]); return Response.json({ build_id: 'b1' }); };
  try {
    await startBuild('key', { name: 'x' }, { review: 'me', deploy: 'if_better' });
    await approveBuild('key', 'b1');
    await deployBuildAnyway('key', 'b1', 'too_few_cases');
  } finally { globalThis.fetch = original; }
  assert.match(calls[0][0], /\/api\/v1\/model-builds\/$/);
  assert.deepEqual(calls[0][2], { spec: { name: 'x' }, review: 'me', deploy: 'if_better' });
  assert.match(calls[1][0], /\/model-builds\/b1\/approve\/$/);
  assert.match(calls[2][0], /\/model-builds\/b1\/deploy\/$/);
  assert.deepEqual(calls[2][2], { outcome: 'too_few_cases' });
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
  for (const [outcome, trained, cases, deployment] of [['better', 30, 30, 'triage'], ['worse', 8, 30, null], ['no_clear_difference', 21, 30, null], ['too_few_cases', 9, 9, null]]) {
    // A version that went live once is not live for good: the line goes by where it stands now.
    const standing = { state: deployment ? 'was_live' : 'not_live', name: null };
    const evaluation = { outcome, cases, base_passed: 4, trained_passed: trained, wins: 5, losses: 0, base_score: 0.1, trained_score: 1 };
    assert.deepEqual(buildLine(made('a', 'completed', 'x', { evaluation, deployment, standing })), { kind: 'verdict', verdict: outcome, trained, base: 4, cases, standing, next: false });
  }
  assert.deepEqual(buildLine(made('a', 'completed', 'x')), { kind: 'finished' });
  assert.equal(buildHash('a b'), '#model?build=a%20b');
});

test('each outcome has its own sentence, reason and next action in four languages', () => {
  const outcomes = ['better', 'worse', 'no_clear_difference', 'too_few_cases'];
  for (const part of ['', '.body', '.next']) {
    const rows = outcomes.map(outcome => texts[`build.verdict.${outcome}${part}`]);
    rows.forEach((row, i) => assert.equal(row?.filter(Boolean).length, 4, outcomes[i] + part));
    assert.equal(new Set(rows.map(row => row[0])).size, 4);
  }
  assert.doesNotMatch(Object.values(texts).flat().join('\n'), /clearly helped|klar geholfen|ayudó claramente|עזר בבירור/i);
  assert.match(texts['build.author.teacher'][0], /agreement with the teacher/);
});
