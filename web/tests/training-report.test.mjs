import test from 'node:test';
import assert from 'node:assert/strict';
import { bestRunsByData, loss, lossSeries, percent, rate } from '../src/components/run-detail/training-report-data.ts';

test('loss series keep recorded steps only and split validation from training', () => {
  const rows = [{ step: 0, loss: 3 }, { step: 10, loss: 2, validation_loss: 2.5 }, { step: 'x', loss: 1 }, { step: 20, loss: Number.NaN, validation_loss: 2.1 }];
  assert.deepEqual(lossSeries(rows), {
    training: [{ x: 0, y: 3 }, { x: 10, y: 2 }],
    validation: [{ x: 10, y: 2.5 }, { x: 20, y: 2.1 }],
  });
});

test('report numbers read naturally', () => {
  assert.equal(percent(0.583), '58%');
  assert.equal(percent(0.073), '7.3%');
  assert.equal(percent(-0.2), '20%');
  assert.equal(percent(null), '');
  assert.equal(loss(1.92149), '1.921');
  assert.equal(loss(null), 'Not reported');
  assert.equal(rate(0.0002), '2e-4');
  assert.equal(rate(0.01), '0.01');
});

test('a run is only best next to finished runs on the same examples', () => {
  const run = (id, data, best, status = 'completed') => ({ run_id: id, status, dataset_revision: data, outcome: { verdict: 'healthy', best_step: 1, best_validation_loss: best, validation_improvement: null, duration_seconds: null } });
  const best = bestRunsByData([run('a', 1, 1.5), run('b', 1, 1.2), run('c', 1, 0.9, 'running'), run('d', 2, 0.5), run('e', 3, null), run('f', 3, 2.0)]);
  assert.deepEqual([...best], ['b']);
});
