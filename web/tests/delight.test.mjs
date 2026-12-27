import test from 'node:test';
import assert from 'node:assert/strict';
import { arenaUpset, finishHeadline, milestones, readSmallWin, showdownWin, newlyEarned, readFunPrefs, shouldCelebrate, smarterReveal, streak, trainingLine } from '../src/api/delight.ts';

const DAY = 86_400_000;

test('fun touches default on, sounds default off, and turning fun off silences sounds', () => {
  assert.deepEqual(readFunPrefs(null, null), { fun: true, sounds: false });
  assert.deepEqual(readFunPrefs('on', 'on'), { fun: true, sounds: true });
  assert.deepEqual(readFunPrefs('off', 'on'), { fun: false, sounds: false });
});

test('the reveal needs two real losses and reports the change honestly', () => {
  assert.equal(smarterReveal(null), null);
  assert.equal(smarterReveal({ baseline_loss: null, validation_loss: 1 }), null);
  assert.equal(smarterReveal({ baseline_loss: 0, validation_loss: 1 }), null);
  const better = smarterReveal({ baseline_loss: 2.5, validation_loss: 1.5 });
  assert.equal(better.percent, 40); assert.equal(better.improved, true); assert.equal(better.afterWidth, 60);
  const worse = smarterReveal({ baseline_loss: 1, validation_loss: 1.25 });
  assert.equal(worse.improved, false); assert.equal(worse.percent, -25); assert.equal(worse.afterWidth, 100);
});

test('playful headlines appear only with fun on and a real improvement', () => {
  const better = smarterReveal({ baseline_loss: 2, validation_loss: 1 });
  const worse = smarterReveal({ baseline_loss: 1, validation_loss: 2 });
  assert.equal(finishHeadline(true, better, true), 'Your model learned your examples');
  assert.equal(finishHeadline(true, worse, true), 'Fresh from the forge: your model is ready');
  assert.equal(finishHeadline(true, better, false), 'Your trained model is ready.');
  assert.equal(finishHeadline(false, null, true), 'Training finished.');
});

test('training lines follow progress and stay put between ticks', () => {
  assert.match(trainingLine(null, 'pending', 0), /queued/);
  assert.equal(trainingLine(50, 'running', 1000), trainingLine(50, 'running', 8000));
  assert.notEqual(trainingLine(2, 'running', 0), trainingLine(98, 'running', 0));
});

test('streaks count consecutive local days ending today or yesterday', () => {
  const now = Date.UTC(2026, 11, 7, 12);
  const times = [now, now - DAY, now - 2 * DAY, now - 5 * DAY];
  const result = streak(times, now, 7, 0);
  assert.equal(result.current, 3);
  assert.deepEqual(result.days, [0, 1, 0, 0, 1, 1, 1]);
  assert.equal(streak([now - DAY, now - 2 * DAY], now, 7, 0).current, 2);
  assert.equal(streak([now - 3 * DAY], now, 7, 0).current, 0);
});

test('milestones come from existing runs and evaluations', () => {
  const now = Date.UTC(2026, 11, 7, 12);
  const iso = (offset) => new Date(now - offset * DAY).toISOString();
  const empty = milestones([], [], now, 0);
  assert.ok(empty.list.every(item => !item.earned));
  const runs = [
    { run_id: 'a', status: 'completed', created_at: iso(0), output_model_version: 2, quality_summary: { baseline_loss: 2, validation_loss: 1 } },
    { run_id: 'b', status: 'failed', created_at: iso(1) },
    { run_id: 'c', status: 'running', created_at: iso(2) },
  ];
  const record = milestones(runs, [{ run_id: 'e', status: 'completed', improvement_decision: { outcome: 'accept' } }], now, 0);
  const earned = Object.fromEntries(record.list.map(item => [item.id, item.earned]));
  assert.deepEqual(earned, { 'first-spark': true, forged: true, smarter: true, tested: true, accepted: true, 'giant-slayer': false, 'five-runs': false, 'ten-runs': false, 'streak-3': true });
  assert.equal(record.improved, 1);
  assert.deepEqual(record.list.find(item => item.id === 'five-runs').progress, { value: 3, goal: 5 });
});

test('the first visit records earned milestones quietly; later visits announce only new ones', () => {
  const list = [{ id: 'first-spark', earned: true }, { id: 'forged', earned: true }, { id: 'smarter', earned: false }];
  const first = newlyEarned(list, null);
  assert.deepEqual(first.fresh, []);
  assert.deepEqual(JSON.parse(first.store), ['first-spark', 'forged']);
  const later = newlyEarned([...list.slice(0, 2), { id: 'smarter', earned: true }], first.store);
  assert.deepEqual(later.fresh.map(item => item.id), ['smarter']);
  assert.deepEqual(newlyEarned(list, '{broken').fresh, []);
});

test('a celebration plays once per run', () => {
  const first = shouldCelebrate('run-1', null);
  assert.equal(first.play, true);
  assert.equal(shouldCelebrate('run-1', first.store).play, false);
  assert.equal(shouldCelebrate('run-2', first.store).play, true);
});

test('a small model wins the showdown only when clearly faster and judged as good', () => {
  assert.deepEqual(showdownWin(4.2, 9, 10), { speedup: 4.2, keptPercent: 90 });
  assert.equal(showdownWin(1.01, 10, 10), null);
  assert.equal(showdownWin(3, 7, 10), null);
  assert.equal(showdownWin(3, 2, 2), null);
  assert.equal(showdownWin(null, 10, 10), null);
});

test('an arena upset needs a fine-tuned model beating a stock model over enough votes', () => {
  const rows = [
    { model: 'ft', name: 'My SLM', provisional: false, head_to_head: [{ model: 'big', name: 'Big 8B', battles: 6, score: 0.67 }, { model: 'ft2', name: 'Other SLM', battles: 9, score: 0.9 }] },
    { model: 'big', name: 'Big 8B', provisional: false, head_to_head: [{ model: 'ft', name: 'My SLM', battles: 6, score: 0.33 }] },
  ];
  assert.deepEqual(arenaUpset(rows, new Set(['ft', 'ft2'])), { small: 'My SLM', big: 'Big 8B', score: 0.67, battles: 6 });
  assert.equal(arenaUpset(rows, new Set()), null);
  assert.equal(arenaUpset(rows, new Set(['ft', 'ft2']), 7), null);
});

test('a saved small win survives reloads and damaged values are ignored', () => {
  const win = { small: 'a', big: 'b', source: 'arena', at: 5 };
  assert.deepEqual(readSmallWin(JSON.stringify(win)), win);
  assert.equal(readSmallWin('{nope'), null);
  assert.equal(readSmallWin(JSON.stringify({ ...win, source: 'x' })), null);
  const record = milestones([], [], Date.now(), 0, win);
  assert.equal(record.list.find(item => item.id === 'giant-slayer').earned, true);
});
