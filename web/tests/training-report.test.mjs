import test from 'node:test';
import assert from 'node:assert/strict';
import { loss, lossSeries, percent, rate } from '../src/components/run-detail/training-report-data.ts';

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
