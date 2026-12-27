import test from 'node:test';
import assert from 'node:assert/strict';
import { BLOCK_PRESETS, architectureFields, cloneBlockSpec, createBlock, layerCount, specsEqual, validateBlockSpec } from '../src/api/architecture-blocks.ts';
import { trainingDefaults, trainingLaunchPayload } from '../src/api/training-workspace.ts';

test('a block stack counts one layer per attention block in each repeat', () => {
  const nano = cloneBlockSpec(BLOCK_PRESETS['hammerhead-nano']);
  assert.deepEqual(architectureFields(nano), { n_layer: 6, n_head: 8, n_embd: 256 });
  assert.deepEqual(validateBlockSpec(nano), []);
  nano.blocks.push(createBlock('attention', 'gqa', nano.hidden));
  assert.equal(layerCount(nano), 12);
  assert.equal(specsEqual(nano, BLOCK_PRESETS['hammerhead-nano']), false);
});

test('a stack the server would refuse says why before launch', () => {
  const broken = { ...cloneBlockSpec(BLOCK_PRESETS['hammerhead-nano']), hidden: 0, repeat: 0 };
  const errors = validateBlockSpec(broken);
  assert.ok(errors.includes('Set a positive hidden width.'));
  assert.ok(errors.includes('Repeat the block stack at least once.'));
});

test('scratch launches send the edited stack, without the vocabulary, as the architecture', () => {
  const spec = { ...cloneBlockSpec(BLOCK_PRESETS['hammerhead-nano']), repeat: 4 };
  const payload = trainingLaunchPayload({ ...trainingDefaults, mode: 'simulation', recipe: 'scratch_pretraining', archSpec: JSON.stringify(spec) }, 10, false);
  const { architecture } = payload.hyperparameters;
  assert.equal(architecture.repeat, 4);
  assert.equal(architecture.n_layer, 4);
  assert.equal('vocab' in architecture, false);
  const fallback = trainingLaunchPayload({ ...trainingDefaults, mode: 'simulation', recipe: 'scratch_pretraining' }, 10, false);
  assert.deepEqual(fallback.hyperparameters.architecture, { n_layer: 6, n_head: 8, n_embd: 256 });
  assert.equal('hyperparameters' in trainingLaunchPayload({ ...trainingDefaults, mode: 'simulation' }, 10, false), false);
});
