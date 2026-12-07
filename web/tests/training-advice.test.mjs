import test from 'node:test';
import assert from 'node:assert/strict';
import { adviceHardware, adviceChanges, formatParameters, formatRate, formatMinutes, formatGiB, memoryBars } from '../src/api/training-advice.ts';

const GIB = 1024 ** 3;
const worker = (name, capabilities, extra = {}) => ({ id: 1, name, pool: 1, pool_name: 'p', status: 'available', connection_state: 'connected', capabilities, ...extra });

test('picks the strongest connected GPU, using unified memory on Apple and skipping offline workers', () => {
  assert.deepEqual(adviceHardware([
    worker('cpu box', { memory_bytes: 64 * GIB }),
    worker('mac', { gpu_backend: 'mps', memory_bytes: 32 * GIB }),
    worker('offline rig', { gpu_backend: 'cuda', gpu_memory_bytes: 80 * GIB, memory_bytes: 128 * GIB }, { connection_state: 'stale' }),
  ]), { backend: 'mps', memory_bytes: 32 * GIB, name: 'mac' });
  assert.deepEqual(adviceHardware([worker('rig', { gpu_backend: 'CUDA 12', gpu_memory_bytes: 24 * GIB, memory_bytes: 64 * GIB })]),
    { backend: 'cuda', memory_bytes: 24 * GIB, name: 'rig' });
  assert.equal(adviceHardware([worker('unknown', {})]), null);
  assert.equal(adviceHardware([]), null);
});

test('formats sizes, rates and time ranges for people', () => {
  assert.equal(formatParameters(135_000_000), '135M');
  assert.equal(formatParameters(1_700_000_000), '1.7B');
  assert.equal(formatRate(0.0002), '2e-4');
  assert.equal(formatRate(0.00005), '5e-5');
  assert.equal(formatMinutes([4, 17]), '4 min to 17 min');
  assert.equal(formatMinutes([90, 90]), 'About 1.5 h');
  assert.equal(formatMinutes(null), 'Add a dataset to estimate');
  assert.equal(formatGiB(3.5 * GIB), '3.5 GB');
  assert.equal(formatGiB(24 * GIB), '24 GB');
});

const advice = {
  apply: { recipe_type: 'lora_adapter', total_steps: 900, learning_rate: 0.0002 },
  memory: { total_bytes: 4 * GIB, parts: { weights: 1 * GIB, gradients: 0, optimizer: 1 * GIB, activations: 1 * GIB, overhead: 1 * GIB }, fit: { usable_bytes: 8 * GIB } },
};

test('lists only the settings that would change, and the learning rate only where the runtime allows it', () => {
  assert.deepEqual(adviceChanges(advice, { recipe: 'full_sft', steps: 300, learningRate: '' }, false).map(c => [c.field, c.value]),
    [['recipe', 'lora_adapter'], ['steps', '900']]);
  assert.deepEqual(adviceChanges(advice, { recipe: 'lora_adapter', steps: 900, learningRate: '' }, true).map(c => c.field), ['learningRate']);
  assert.deepEqual(adviceChanges(advice, { recipe: 'lora_adapter', steps: 900, learningRate: '0.0002' }, true), []);
});

test('memory bars are shares of usable memory in a stable order', () => {
  const bars = memoryBars(advice);
  assert.deepEqual(bars.map(b => b.key), ['weights', 'gradients', 'optimizer', 'activations', 'overhead']);
  assert.equal(bars[0].share, 0.125);
  assert.equal(memoryBars({ ...advice, memory: { ...advice.memory, fit: null } })[0].share, 0.25);
});
