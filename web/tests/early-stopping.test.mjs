import test from 'node:test';
import assert from 'node:assert/strict';
import { checkEvery, earlyStopBlocker, earlyStopSummary, earlyStoppingHyperparameters } from '../src/api/early-stopping.ts';
import { trainingDefaults, trainingLaunchPayload } from '../src/api/training-workspace.ts';

const ok = { synthetic: false, referenceRuntime: false, preset: 'recommended', validation: 120, steps: 900 };

test('early stopping explains when it cannot be used', () => {
  assert.equal(earlyStopBlocker(ok), '');
  assert.match(earlyStopBlocker({ ...ok, synthetic: true }), /Synthetic/);
  assert.match(earlyStopBlocker({ ...ok, preset: 'quick' }), /too short/);
  assert.match(earlyStopBlocker({ ...ok, validation: 0 }), /validation examples/);
  assert.match(earlyStopBlocker({ ...ok, steps: 5 }), /at least 8/);
  assert.match(earlyStopBlocker({ ...ok, referenceRuntime: true }), /own validation/);
  assert.equal(checkEvery(900), 113);
});

test('the run request carries early stopping only when it applies', () => {
  assert.deepEqual(earlyStoppingHyperparameters(true, '3', ''), { early_stopping: { evaluations: 8, patience: 3 } });
  assert.equal(earlyStoppingHyperparameters(true, '3', 'blocked'), null);
  assert.equal(earlyStoppingHyperparameters(false, '3', ''), null);
  const config = { ...trainingDefaults, base: '1', tokenizer: '1', earlyStop: 'on', earlyPatience: '2' };
  assert.deepEqual(trainingLaunchPayload(config, 900, false, 120).hyperparameters, { early_stopping: { evaluations: 8, patience: 2 } });
  assert.equal(trainingLaunchPayload(config, 900, false, 0).hyperparameters, undefined);
  assert.equal(trainingLaunchPayload({ ...config, mode: 'simulation' }, 900, false, 120).hyperparameters, undefined);
  assert.deepEqual(trainingLaunchPayload({ ...config, teacher: '2' }, 900, false, 120).hyperparameters,
    { distillation: { teacher_model_version: 2, temperature: 2, alpha: 0.5 }, early_stopping: { evaluations: 8, patience: 2 } });
});

test('a stopped run says what it saved and which checkpoint it kept', () => {
  assert.equal(earlyStopSummary(null), '');
  assert.equal(earlyStopSummary({ stopped_at_step: 600, planned_steps: 1500, best_step: 375, best_validation_loss: 1.23456, evaluations_without_improvement: 2, steps_saved: 900 }),
    'Stopped early at step 600 of 1500 (60% of steps saved). Kept step 375, which had the lowest validation loss (1.235).');
});
