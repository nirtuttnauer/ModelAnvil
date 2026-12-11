// The phone runtime (modelanvil/compute/phone/llama.js) against PyTorch references.
// Fixtures: python scripts/phone_runtime_fixtures.py (tiny random models, logits recorded with transformers).
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, readdirSync } from 'node:fs';
import { Llama, parseSafetensors, unsupported } from '../../modelanvil/compute/phone/llama.js';

const ROOT = new URL('./fixtures/phone-llama/', import.meta.url);
const CASES = readdirSync(ROOT).filter((name) => !name.startsWith('.'));

function load(name, options) {
  const dir = new URL(`${name}/`, ROOT);
  const config = JSON.parse(readFileSync(new URL('config.json', dir), 'utf8'));
  const tensors = parseSafetensors(readFileSync(new URL('model.safetensors', dir)));
  const expected = JSON.parse(readFileSync(new URL('expected.json', dir), 'utf8'));
  return { model: new Llama(config, tensors, options), expected, config };
}

function maxDifference(a, b) {
  let worst = 0;
  for (let i = 0; i < b.length; i++) worst = Math.max(worst, Math.abs(a[i] - b[i]));
  return worst;
}

test('there are reference models for every supported layout', () => {
  assert.ok(CASES.length >= 4, CASES.join(', '));
});

for (const name of CASES) {
  test(`${name}: logits match PyTorch through the prompt and the cache`, () => {
    for (const chunk of [64, 5, 1]) {  // one prefill, several chunks, and token by token
      const { model, expected } = load(name);
      let logits;
      for (let i = 0; i < expected.prompt.length; i += chunk) logits = model.forward(expected.prompt.slice(i, i + chunk));
      const steps = [logits];
      for (const token of expected.follow) steps.push(model.forward([token]));
      steps.forEach((row, step) => {
        const scale = Math.max(...expected.logits[step].map(Math.abs));
        assert.ok(maxDifference(row, expected.logits[step]) <= 1e-4 * Math.max(1, scale),
          `chunk ${chunk}, step ${step}: max difference ${maxDifference(row, expected.logits[step])}`);
      });
    }
  });

  test(`${name}: greedy tokens match PyTorch`, () => {
    const { model, expected } = load(name);
    const result = model.generate(expected.prompt, expected.tokens.length, []);
    assert.deepEqual(result.tokens, expected.tokens);
    assert.equal(result.finish, 'length');
    assert.equal(result.promptTokens, expected.prompt.length);
  });
}

test('generation stops on an end token without returning it, and can pause', () => {
  const { model, expected } = load(CASES.find((name) => name.includes('untied')));
  const stopAt = expected.tokens[3];
  const first = expected.tokens.indexOf(stopAt);
  const stopped = model.generate(expected.prompt, 12, [stopAt]);
  assert.deepEqual(stopped.tokens, expected.tokens.slice(0, first));
  assert.equal(stopped.finish, 'stop');
  let calls = 0;
  const paused = model.generate(expected.prompt, 12, [], { shouldStop: () => ++calls > 4 });
  assert.equal(paused.finish, 'paused');
  assert.ok(paused.tokens.length < 12);
  assert.deepEqual(paused.tokens, expected.tokens.slice(0, paused.tokens.length));
  const again = model.generate(expected.prompt, 12, []);  // a fresh run after a pause starts over cleanly
  assert.deepEqual(again.tokens, expected.tokens);
});

test('refuses what it cannot run', () => {
  assert.match(unsupported({ architectures: ['GPT2LMHeadModel'] }), /supports/);
  assert.match(unsupported({ architectures: ['LlamaForCausalLM'], rope_scaling: { rope_type: 'yarn' } }), /yarn/);
  assert.match(unsupported({ architectures: ['LlamaForCausalLM'], quantization_config: {} }), /Quantized/);
  assert.equal(unsupported({ architectures: ['Qwen2ForCausalLM'] }), null);
  const { model, expected } = load(CASES[0], { maxTokens: 8 });
  assert.throws(() => model.forward(expected.prompt), /exceed 8 tokens/);
  model.reset();
  assert.throws(() => model.forward([9999]), /outside the vocabulary/);
  assert.throws(() => parseSafetensors(new Uint8Array([1, 2, 3])), /Not a safetensors/);
});

test('counts parameters like the model does', () => {
  const { config, model } = load(CASES.find((name) => name.includes('untied')));
  const actual = model.embed.length + model.head.length + model.norm.length + model.layers.reduce((sum, layer) =>
    sum + ['inputNorm', 'postNorm', 'q', 'k', 'v', 'o', 'gate', 'up', 'down'].reduce((s, key) => s + layer[key].length, 0), 0);
  assert.equal(Llama.parameterCount(config), actual);
});
