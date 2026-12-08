import test from 'node:test';
import assert from 'node:assert/strict';
import { retrainHash, retrainSuggestion } from '../src/api/retrain.ts';

const run = (verdict, extra = {}) => ({ run_id: 'r1', recipe_type: 'full_sft', total_steps: 60, tokenizer_version: 4, base_model_version: 7, dataset_revision: 9, outcome: { verdict }, ...extra });

test('every suggestion keeps the model, tokenizer and examples of the run', () => {
  for (const verdict of ['healthy', 'still_improving', 'overfitting', 'barely_learned', 'diverged', 'stopped_early']) {
    const { changes } = retrainSuggestion(run(verdict));
    assert.equal(changes.base, '7'); assert.equal(changes.tokenizer, '4'); assert.equal(changes.selectedDataset, '9'); assert.equal(changes.preset, 'custom');
  }
});

test('each verdict gets the fix that addresses it', () => {
  assert.deepEqual([retrainSuggestion(run('still_improving')).fix, retrainSuggestion(run('still_improving')).changes.steps], ['more_steps', '120']);
  const overfit = retrainSuggestion(run('overfitting'));
  assert.equal(overfit.fix, 'early_stopping'); assert.equal(overfit.changes.earlyStop, 'on'); assert.equal(overfit.changes.steps, '60');
  assert.deepEqual([retrainSuggestion(run('barely_learned')).fix, retrainSuggestion(run('barely_learned')).changes.recipe], ['lora', 'lora_adapter']);
  assert.equal(retrainSuggestion(run('barely_learned', { recipe_type: 'lora_adapter' })).fix, 'more_steps');
  assert.deepEqual(retrainSuggestion(run('diverged', { hyperparameters: { learning_rate: 0.001 } })).changes.learningRate, '0.0005');
  assert.equal(retrainSuggestion(run('diverged')).fix, 'same');
  assert.equal(retrainSuggestion(run('healthy')).fix, 'same');
});

test('suggestions stay within the step limit', () => {
  assert.equal(retrainSuggestion(run('still_improving', { total_steps: 2000 })).changes.steps, '3000');
  assert.equal(retrainSuggestion(run('still_improving', { total_steps: 3000 })).fix, 'same');
  assert.equal(retrainHash('a b'), '#training?tab=configure&retrain=a%20b');
});
