import test from 'node:test';
import assert from 'node:assert/strict';
import { checkedAnswerHeadline, checkedAnswerProgress, percent } from '../src/api/checked-rl.ts';

test('only checked-answer runs report progress', () => {
  assert.equal(checkedAnswerProgress({ algorithm: 'dpo', total_steps: 3 }), null);
  const empty = checkedAnswerProgress({ algorithm: 'grpo', total_steps: 3 });
  assert.equal(checkedAnswerHeadline(empty), 'No answers checked yet. Pass rates appear after the first update.');
});

test('worker runs read pass rates from score stages and the latest answers', () => {
  const run = { algorithm: 'grpo', total_steps: 3, execution_pins: { runtime: 'modelanvil.smollm2-cpu-rlhf.v1' },
    metrics_history: [{ phase: 'rollout', generated_tokens: 8 }, { phase: 'score', pass_rate: 0.25 }, { phase: 'policy_update', pass_rate: 0.25 },
      { phase: 'score', pass_rate: 0.5 }, { phase: 'score', pass_rate: 0.75 }],
    rollouts_log: [{ answer: ' 12', reward: 1 }, { answer: '13', reward: 0 }] };
  const progress = checkedAnswerProgress(run);
  assert.deepEqual(progress.points, [{ x: 1, y: 0.25 }, { x: 2, y: 0.5 }, { x: 3, y: 0.75 }]);
  assert.equal(checkedAnswerHeadline(progress), 'Sampled answers checked correct went from 25% to 75% (up 50 points) over 3 updates.');
  assert.deepEqual(progress.answers, [{ answer: ' 12', passed: true }, { answer: '13', passed: false }]);
  assert.equal(progress.worker, true);
});

test('local runs also report held-out pass rates before and after', () => {
  const progress = checkedAnswerProgress({ algorithm: 'grpo', total_steps: 2, metrics_history: [{ pass_rate: 0.5 }, { pass_rate: 0.5 }],
    latest_metrics: { held_out_pass_rate: 0.6, initial_heldout_metrics: { held_out_pass_rate: 0.2 } } });
  assert.equal(progress.heldOutBefore, 0.2); assert.equal(progress.heldOutAfter, 0.6);
  assert.match(checkedAnswerHeadline(progress), /\(unchanged\)/);
  assert.equal(percent(null), 'Not measured');
});
