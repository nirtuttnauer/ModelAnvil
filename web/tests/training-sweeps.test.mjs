import test from 'node:test';
import assert from 'node:assert/strict';
import { parseSweepValues, sweepGrid, groupSweeps, trialScore, bestTrial, sweepProgress, sweepTitle } from '../src/api/training-sweeps.ts';

test('parses sweep values and refuses bad ones with a clear reason', () => {
  assert.deepEqual(parseSweepValues('1e-4, 3e-4  1e-3', 'learning_rate'), { values: [1e-4, 3e-4, 1e-3], error: '' });
  assert.match(parseSweepValues('0', 'learning_rate').error, /above 0/);
  assert.match(parseSweepValues('10, 2.5', 'total_steps').error, /whole numbers/);
  assert.match(parseSweepValues('10, 5000', 'total_steps').error, /3000/);
  assert.match(parseSweepValues('1, 1', 'initialization_seed').error, /twice/);
  assert.match(parseSweepValues('abc', 'initialization_seed').error, /not a number/);
});

test('counts the grid and caps it at eight runs', () => {
  assert.deepEqual(sweepGrid({ learning_rate: '1e-4, 3e-4', initialization_seed: '1 2', total_steps: '' }),
    { vary: { learning_rate: [1e-4, 3e-4], initialization_seed: [1, 2] }, trials: 4, error: '' });
  assert.equal(sweepGrid({}).trials, 0);
  assert.match(sweepGrid({ learning_rate: '1e-4 2e-4 3e-4', initialization_seed: '1 2 3' }).error, /9 trials/);
});

const tag = (id, index, label, varied = ['initialization_seed']) => ({ id, index, size: 3, values: {}, varied, label });
const run = (id, sweep, extra = {}) => ({ run_id: id, status: 'completed', created_at: '2026-12-07T01:00:00Z', current_step: 10, total_steps: 10,
  latest_loss: 1, metrics_log: [], runtime: sweep ? { sweep } : {}, ...extra });

test('groups tagged runs into sweeps in grid order and skips untagged runs', () => {
  const sweeps = groupSweeps([
    run('b', tag('s1', 1, 'seed 2')), run('plain', null), run('a', tag('s1', 0, 'seed 1')),
    run('c', tag('s2', 0, 'seed 1'), { created_at: '2026-12-07T02:00:00Z' }),
  ]);
  assert.deepEqual(sweeps.map(s => s.id), ['s2', 's1']);
  assert.deepEqual(sweeps[1].trials.map(t => t.run.run_id), ['a', 'b']);
});

test('scores by validation loss when measured and picks the best finished trial', () => {
  assert.deepEqual(trialScore(run('a', null, { quality_summary: { validation_loss: 0.4 } })), { value: 0.4, kind: 'validation' });
  assert.deepEqual(trialScore(run('a', null, { metrics_log: [{ step: 1, loss: 2, validation_loss: 1.5 }, { step: 2, loss: 1 }] })), { value: 1.5, kind: 'validation' });
  assert.deepEqual(trialScore(run('a', null, { latest_loss: null })), { value: null, kind: null });
  const [sweep] = groupSweeps([
    run('a', tag('s', 0, 'seed 1'), { latest_loss: 0.9, quality_summary: { validation_loss: 0.7 } }),
    run('b', tag('s', 1, 'seed 2'), { latest_loss: 0.5, quality_summary: { validation_loss: 0.8 } }),
    run('c', tag('s', 2, 'seed 3'), { status: 'running', latest_loss: 0.1 }),
  ]);
  assert.equal(bestTrial(sweep).run_id, 'a');
  assert.deepEqual(sweepProgress(sweep), { finished: 2, active: 1, failed: 0 });
});

test('falls back to training loss when some finished trials have no validation loss', () => {
  const [sweep] = groupSweeps([
    run('a', tag('s', 0, 'x'), { latest_loss: 0.9, quality_summary: { validation_loss: 0.2 } }),
    run('b', tag('s', 1, 'y'), { latest_loss: 0.5 }),
  ]);
  assert.equal(bestTrial(sweep).run_id, 'b');
  assert.equal(bestTrial(groupSweeps([run('a', tag('s', 0, 'x'), { status: 'running' })])[0]), null);
});

test('titles name the varied settings', () => {
  assert.equal(sweepTitle(['learning_rate']), 'Compare learning rate');
  assert.equal(sweepTitle(['learning_rate', 'total_steps', 'initialization_seed']), 'Compare learning rate, steps and seed');
});
