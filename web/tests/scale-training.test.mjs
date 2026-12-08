import test from 'node:test';
import assert from 'node:assert/strict';
import { isScaleModel, parseScaleSettings, runDuration, tokensPerStep, updateScaleSettings, formatTokens } from '../src/api/scale-training.ts';
import { trainingDefaults, trainingLaunchPayload } from '../src/api/training-workspace.ts';
import { adviceChanges } from '../src/api/training-advice.ts';

const imported = { id: 7, model_name: 'Qwen2.5 1.5B', revision_no: 1, architecture_ref: 'modelanvil.safetensors.v1',
  capabilities: { train: { eligible: true, recipes: ['full_sft', 'lora_adapter', 'qlora_adapter'], reason: '' } } };

test('only eligible imported Hugging Face models use the any-model settings', () => {
  assert.equal(isScaleModel(imported), true);
  assert.equal(isScaleModel({ ...imported, capabilities: { train: { eligible: false, recipes: [], reason: 'off' } } }), false);
  assert.equal(isScaleModel({ ...imported, architecture_ref: 'modelanvil.smollm2-gpu-sft.v1' }), false);
  assert.equal(isScaleModel(undefined), false);
});

test('settings merge field by field and devices pick a strategy', () => {
  let value = updateScaleSettings({}, { lora: { r: 32, alpha: 64 } });
  assert.deepEqual(value.lora, { r: 32, alpha: 64, dropout: 0, target_modules: 'all-linear' });
  value = updateScaleSettings(value, { devices: 4 });
  assert.equal(value.strategy, 'ddp');
  value = updateScaleSettings({ ...value, strategy: 'fsdp' }, { devices: 2 });
  assert.equal(value.strategy, 'fsdp');
  assert.equal(updateScaleSettings(value, { devices: 1 }).strategy, 'single');
  assert.deepEqual(parseScaleSettings('not json'), {});
  assert.deepEqual(parseScaleSettings('[1]'), {});
});

test('throughput helpers count tokens per update and turn them into time', () => {
  assert.equal(tokensPerStep({ micro_batch_size: 4, gradient_accumulation_steps: 4, devices: 2, sequence_length: 2048 }), 65536);
  assert.equal(runDuration(600, { tokens_per_step: 65536, tokens_per_second: 6553.6 }), 100);
  assert.equal(runDuration(0, { tokens_per_step: 1, tokens_per_second: 1 }), null);
  assert.equal(formatTokens(65536), '66K');
  assert.equal(formatTokens(131072), '131K');
  assert.equal(formatTokens(1_500_000), '1.5M');
});

test('the run request carries every setting in hyperparameters.training, next to early stopping', () => {
  const config = { ...trainingDefaults, mode: 'worker', recipe: 'lora_adapter', base: '7', tokenizer: '8', selectedDataset: '9', selectedPool: '1',
    selectedPolicy: 'p', runner: '2', scaleSettings: JSON.stringify({ micro_batch_size: 4, packing: true }), earlyStop: 'on', earlyPatience: '2' };
  const payload = trainingLaunchPayload(config, 400, false, 50);
  assert.deepEqual(payload.hyperparameters.training, { micro_batch_size: 4, packing: true });
  assert.ok(payload.hyperparameters.early_stopping);
  assert.equal(trainingLaunchPayload({ ...config, scaleSettings: '' }, 400, false, 50).hyperparameters.training, undefined);
});

test('advice offers the whole plan for imported models', () => {
  const advice = { apply: { recipe_type: 'lora_adapter', total_steps: 400, learning_rate: 2e-4, hyperparameters: { training: { micro_batch_size: 8 } } } };
  const changes = adviceChanges(advice, { recipe: 'lora_adapter', steps: 400, learningRate: '', training: '{}' }, false);
  assert.deepEqual(changes.map(c => c.field), ['training']);
  assert.deepEqual(adviceChanges(advice, { recipe: 'lora_adapter', steps: 400, learningRate: '' }, false), []);
});
