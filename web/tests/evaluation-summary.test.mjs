import assert from 'node:assert/strict';
import test from 'node:test';
import { primaryMetric, summarizeEvaluation } from '../src/components/evaluation/evaluation-summary.ts';

const m = (key, slice_name, value, sample_count = 100, uncertainty_interval = {}) => ({ key, slice_name, value, sample_count, uncertainty_interval });
const full = { completed: 200, total: 200 };

test('prefers a share-of-cases score that both models have', () => {
  assert.equal(primaryMetric([m('mean_score', 'a', .5), m('pass_rate', 'a', .7)], [m('pass_rate', 'a', .6)]), 'pass_rate');
  assert.equal(primaryMetric([m('mean_score', 'a', .5), m('token_f1', 'a', .7)], [m('mean_score', 'a', .4)]), 'mean_score');
  assert.equal(primaryMetric([], []), null);
});

test('a clear gain on every slice is better', () => {
  const s = summarizeEvaluation({ status: 'completed', coverage: full, metrics: [m('pass_rate', 'qa', .8), m('pass_rate', 'tools', .7)], baseline: [m('pass_rate', 'qa', .6), m('pass_rate', 'tools', .6)] });
  assert.equal(s.verdict, 'better'); assert.equal(s.better, 2); assert.equal(s.worse, 0);
  assert.ok(Math.abs(s.delta - .15) < 1e-9);
  assert.equal(s.slices[0].slice, 'qa');
});

test('overlapping intervals make a gain slight', () => {
  const s = summarizeEvaluation({ status: 'completed', coverage: full, metrics: [m('pass_rate', 'all', .78, 200, { lower: .72, upper: .84 })], baseline: [m('pass_rate', 'all', .75, 200, { lower: .69, upper: .81 })] });
  assert.equal(s.verdict, 'slightly_better'); assert.equal(s.withinNoise, true);
});

test('gains and losses across slices are mixed', () => {
  const s = summarizeEvaluation({ status: 'completed', coverage: full, metrics: [m('accuracy', 'a', .9), m('accuracy', 'b', .4)], baseline: [m('accuracy', 'a', .6), m('accuracy', 'b', .6)] });
  assert.equal(s.verdict, 'mixed');
});

test('a clear loss is worse, no change is same', () => {
  assert.equal(summarizeEvaluation({ status: 'completed', coverage: full, metrics: [m('accuracy', 'all', .5)], baseline: [m('accuracy', 'all', .7)] }).verdict, 'worse');
  assert.equal(summarizeEvaluation({ status: 'completed', coverage: full, metrics: [m('accuracy', 'all', .701)], baseline: [m('accuracy', 'all', .7)] }).verdict, 'same');
});

test('few scored cases, no baseline, running and failed runs are named as such', () => {
  const metrics = [m('pass_rate', 'all', .8)], baseline = [m('pass_rate', 'all', .6)];
  assert.equal(summarizeEvaluation({ status: 'completed', coverage: { completed: 6, total: 640 }, metrics, baseline }).verdict, 'incomplete');
  assert.equal(summarizeEvaluation({ status: 'completed', coverage: full, metrics }).verdict, 'no_baseline');
  assert.equal(summarizeEvaluation({ status: 'completed', coverage: full, metrics, baseline, compatible: false }).verdict, 'no_baseline');
  assert.equal(summarizeEvaluation({ status: 'running', coverage: full, metrics, baseline }).verdict, 'running');
  assert.equal(summarizeEvaluation({ status: 'failed', metrics: [] }).verdict, 'failed');
  assert.equal(summarizeEvaluation({ status: 'pending', metrics: [] }).verdict, 'not_started');
});

test('without an "all" slice the overall score weighs slices by their cases', () => {
  const s = summarizeEvaluation({ status: 'completed', coverage: full, metrics: [m('pass_rate', 'a', 1, 300), m('pass_rate', 'b', 0, 100)], baseline: [m('pass_rate', 'a', .5, 300), m('pass_rate', 'b', .5, 100)] });
  assert.equal(s.candidate, .75); assert.equal(s.baseline, .5);
});

test('without an overall range, groups that each moved within their margins keep the gain slight', () => {
  const r = (lower, upper) => ({ lower, upper });
  const s = summarizeEvaluation({ status: 'completed', coverage: full,
    metrics: [m('pass_rate', 'a', .78, 200, r(.72, .84)), m('pass_rate', 'b', .61, 120, r(.55, .67))],
    baseline: [m('pass_rate', 'a', .75, 200, r(.69, .81)), m('pass_rate', 'b', .58, 120, r(.52, .64))] });
  assert.equal(s.verdict, 'slightly_better');
});
