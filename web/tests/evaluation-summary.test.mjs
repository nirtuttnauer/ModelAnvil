import assert from 'node:assert/strict';
import test from 'node:test';
import { primaryMetric, summarizeEvaluation } from '../src/components/evaluation/evaluation-summary.ts';
import { evaluation as texts } from '../src/i18n/messages/areas/evaluation.ts';

const m = (key, slice_name, value, sample_count = 100, uncertainty_interval = {}) => ({ key, slice_name, value, sample_count, uncertainty_interval });
const full = { completed: 200, total: 200 };
const metrics = [m('pass_rate', 'all', .8)], baseline = [m('pass_rate', 'all', .6)];
const result = (outcome, slices = [], reason = 'Because.') => ({ outcome, reason, cases: 200, slices });

test('prefers a share-of-cases score that both models have', () => {
  assert.equal(primaryMetric([m('mean_score', 'a', .5), m('pass_rate', 'a', .7)], [m('pass_rate', 'a', .6)]), 'pass_rate');
  assert.equal(primaryMetric([m('mean_score', 'a', .5), m('token_f1', 'a', .7)], [m('mean_score', 'a', .4)]), 'mean_score');
  assert.equal(primaryMetric([], []), null);
});

test('the four outcomes come from the server, whatever the scores look like', () => {
  for (const outcome of ['better', 'worse', 'no_clear_difference', 'too_few_cases']) {
    const s = summarizeEvaluation({ status: 'completed', coverage: full, metrics, baseline, result: result(outcome) });
    assert.equal(s.verdict, outcome);
    assert.ok(Math.abs(s.delta - .2) < 1e-9);
    for (const key of [`evs.verdict.${outcome}`, `evs.verdict.${outcome}.body`, `evs.outcome.${outcome}`, `evs.short.${outcome}`, `evs.change.${outcome}`])
      assert.equal(texts[key]?.filter(Boolean).length, 4, key);
  }
});

test('no text calls a small gain "slightly better" in any language', () => {
  const all = Object.entries(texts).filter(([key]) => key.startsWith('evs.')).flatMap(([, row]) => row).join('\n');
  assert.doesNotMatch(all, /slightly|מעט יותר|algo mejor|algo peor|etwas besser|etwas schlechter/i);
  assert.equal(texts['evs.verdict.slightly_better'], undefined);
});

test('groups show the server outcome too', () => {
  const s = summarizeEvaluation({ status: 'completed', coverage: full, metrics: [m('accuracy', 'a', .9), m('accuracy', 'b', .4)], baseline: [m('accuracy', 'a', .6), m('accuracy', 'b', .6)],
    result: result('no_clear_difference', [{ slice: 'a', outcome: 'better' }, { slice: 'b', outcome: 'too_few_cases' }]) });
  assert.deepEqual(s.slices.map(row => [row.slice, row.outcome]), [['a', 'better'], ['b', 'too_few_cases']]);
  assert.deepEqual([s.better, s.worse], [1, 0]);
});

test('a result that is loading or cannot be judged is never guessed', () => {
  assert.equal(summarizeEvaluation({ status: 'completed', coverage: full, metrics, baseline }).verdict, 'checking');
  assert.equal(summarizeEvaluation({ status: 'completed', coverage: full, metrics, baseline, result: null }).verdict, 'undecided');
  const refused = summarizeEvaluation({ status: 'completed', coverage: full, metrics, baseline, result: result(null, [], 'Candidate and baseline must cover the same cases.') });
  assert.deepEqual([refused.verdict, refused.reason], ['undecided', 'Candidate and baseline must cover the same cases.']);
});

test('missing cases, no baseline, running and failed runs are named as such', () => {
  const better = result('better');
  assert.equal(summarizeEvaluation({ status: 'completed', coverage: { completed: 6, total: 640 }, metrics, baseline, result: better }).verdict, 'incomplete');
  assert.equal(summarizeEvaluation({ status: 'completed', coverage: full, metrics, result: result(null) }).verdict, 'no_baseline');
  assert.equal(summarizeEvaluation({ status: 'completed', coverage: full, metrics, baseline, compatible: false, result: better }).verdict, 'no_baseline');
  assert.equal(summarizeEvaluation({ status: 'running', coverage: full, metrics, baseline }).verdict, 'running');
  assert.equal(summarizeEvaluation({ status: 'failed', metrics: [] }).verdict, 'failed');
  assert.equal(summarizeEvaluation({ status: 'pending', metrics: [] }).verdict, 'not_started');
});

test('without an "all" slice the overall score weighs slices by their cases', () => {
  const s = summarizeEvaluation({ status: 'completed', coverage: full, metrics: [m('pass_rate', 'a', 1, 300), m('pass_rate', 'b', 0, 100)], baseline: [m('pass_rate', 'a', .5, 300), m('pass_rate', 'b', .5, 100)] });
  assert.equal(s.candidate, .75); assert.equal(s.baseline, .5);
});
