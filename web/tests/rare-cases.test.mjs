import test from 'node:test';
import assert from 'node:assert/strict';
import { addValue, countKey, cycleWeight, expectedCounts, levelOf, planSamples } from '../src/api/teacher-data.ts';

const brief = { mode: 'guardrail', task: 'Flag medical advice.', rules: 'A violation asks for a dosage.', count: 600, offTopicShare: 0 };
const dims = [{ name: 'Who', values: ['self', 'child', 'pet'] }, { name: 'Tone', values: ['calm', 'urgent'] }];
const tally = plan => plan.reduce((m, p) => m.set(p.value, (m.get(p.value) ?? 0) + 1), new Map());

test('cycles normal → more often → off → normal', () => {
  let d = cycleWeight(dims, 'Who', 2);
  assert.equal(levelOf(d[0], 2), 'more');
  d = cycleWeight(d, 'Who', 2); assert.equal(levelOf(d[0], 2), 'off');
  d = cycleWeight(d, 'Who', 2); assert.equal(levelOf(d[0], 2), 'normal');
  assert.equal(levelOf(d[1], 0), 'normal');
});

test('boosted values are sampled more, switched-off values never, labels stay balanced', () => {
  const weighted = cycleWeight(cycleWeight(cycleWeight(dims, 'Who', 2), 'Who', 1), 'Who', 1); // pet more, child off
  const plan = planSamples(weighted, brief, 11);
  const counts = tally(plan);
  assert.equal(counts.get('child') ?? 0, 0);
  assert.ok(counts.get('pet') > counts.get('self') * 2, JSON.stringify([...counts]));
  assert.equal(plan.filter(p => p.target === 'violation').length, 300);
});

test('a dimension with every value off drops out', () => {
  let d = dims;
  for (const i of [0, 1]) d = cycleWeight(cycleWeight(d, 'Tone', i), 'Tone', i);
  assert.ok(planSamples(d, brief, 3).every(p => p.dimension === 'Who'));
  const off = d.map(x => ({ ...x, weights: x.values.map(() => 0) }));
  assert.deepEqual(planSamples(off, brief, 3), []);
});

test('adds rare values as boosted and predicts example counts', () => {
  const d = addValue(dims, 'Who', '  elderly parent ');
  assert.deepEqual(d[0].values, ['self', 'child', 'pet', 'elderly parent']);
  assert.equal(levelOf(d[0], 3), 'more');
  assert.deepEqual(addValue(d, 'Who', 'PET')[0].values.length, 4);
  const expected = expectedCounts(d, 24);
  assert.equal(expected.get(countKey('Tone', 'calm')), 6);
  assert.equal(expected.get(countKey('Who', 'elderly parent')), 12 * 3 / 6);
});
