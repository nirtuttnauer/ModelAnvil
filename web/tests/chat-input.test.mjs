import test from 'node:test';
import assert from 'node:assert/strict';
import { DEFAULT_COMPLETION_TEMPERATURE, completionSuggestions, composerModelSummary, defaultTemperature, promptSuggestions, isBaseCompletionModel, modelDefaults, modelDisplayName, referenceInputError } from '../src/api/chat-input.ts';
test('guided candidates have readable names without changing other model names', () => {
 assert.equal(modelDisplayName('smollm2-gpu-sft-a83fc687-c592-44bf-a7ff-dc114baa4773'), 'SmolLM2 fine-tune · a83fc687');
 assert.equal(modelDisplayName('My custom model'), 'My custom model');
 assert.equal(modelDisplayName('smollm2-gpu-sft-custom'), 'smollm2-gpu-sft-custom');
 assert.equal(modelDisplayName('Managed SmolLM2-1.7B-Instruct · aae63eae-caeb-4ed2-8e56-f0df9888a766'), 'SmolLM2-1.7B Instruct');
 assert.equal(modelDisplayName('Managed SmolLM2-135M-Instruct · aae63eae-caeb-4ed2-8e56-f0df9888a766'), 'SmolLM2-135M Instruct');
 assert.equal(modelDisplayName('Managed custom model'), 'Managed custom model');
});
test('CPU character and UTF-8 byte context counts include BOS/EOS and output reserve',()=>{
 const model={format:'cpu-reference',tokenizer_kind:'character-v1',context_limit:8};
 assert.equal(referenceInputError(model,[{role:'user',content:'abc'}],3,0,'plain'),null);
 assert.match(referenceInputError(model,[{role:'user',content:'abc'}],4,0,'plain'),/5 tokens/);
 assert.equal(referenceInputError({...model,tokenizer_kind:'byte-v1'},[{role:'user',content:'é'}],4,0,'plain'),null);
 assert.match(referenceInputError({...model,tokenizer_kind:'byte-v1'},[{role:'user',content:'é'}],5,0,'plain'),/4 tokens/);
 assert.match(referenceInputError(model,[{role:'system',content:'rules'},{role:'user',content:'abc'}],1,0,'plain'),/one user prompt/);
 assert.match(referenceInputError(model,[{role:'user',content:'a'}],1,1,'plain'),/greedy/);
 assert.equal(referenceInputError({format:'safetensors'},[{role:'user',content:'text'}],128,0,'model'),null);
});
test('vision questions preserve processor bounds and do not accept text overrides', () => {
 const model={format:'vision'};
 assert.equal(referenceInputError(model,[{role:'user',content:'What color?'}],8,0,'model'),null);
 assert.match(referenceInputError(model,[{role:'user',content:'What color?'}],17,0,'model'),/1–16/);
 assert.match(referenceInputError(model,[{role:'user',content:'What color?'}],8,0,'plain'),/native processor/);
 assert.match(referenceInputError(model,[{role:'system',content:'Rules'},{role:'user',content:'What color?'}],8,0,'model'),/one visual question/);
 assert.match(referenceInputError(model,[{role:'user',content:'x'.repeat(513)}],8,0,'model'),/512/);
});
test('untemplated models are base completions and start with sampling instead of a greedy loop', () => {
 assert.equal(isBaseCompletionModel({ format: 'safetensors', chat_template: '' }), true);
 assert.equal(isBaseCompletionModel({ format: 'gguf', chat_template: '   ' }), true);
 assert.equal(isBaseCompletionModel({ format: 'safetensors', chat_template: '{{x}}' }), false);
 assert.equal(isBaseCompletionModel({ format: 'external', chat_template: '' }), false);
 assert.equal(isBaseCompletionModel({ format: 'vision', chat_template: '' }), false);
 assert.equal(isBaseCompletionModel(undefined), false);
 assert.equal(defaultTemperature({ format: 'safetensors', chat_template: '' }), DEFAULT_COMPLETION_TEMPERATURE);
 assert.ok(defaultTemperature({ format: 'gguf', chat_template: '' }) > 0);
 assert.equal(defaultTemperature({ format: 'safetensors', chat_template: '{{x}}' }), 0);
 assert.equal(defaultTemperature({ format: 'cpu-reference', chat_template: '' }), 0);
 assert.equal(defaultTemperature({ format: 'vision', chat_template: '' }), 0);
 assert.equal(defaultTemperature(undefined), 0);
});
test('external providers default to their own device and native formatting', () => {
 assert.deepEqual(modelDefaults({ format: 'external', devices: ['external'], chat_template: '' }), { device: 'external', promptFormat: 'model' });
 assert.deepEqual(modelDefaults({ format: 'mlx', devices: ['mlx:0'], chat_template: '{{x}}' }), { device: 'mlx:0', promptFormat: 'model' });
 assert.deepEqual(modelDefaults({ format: 'gguf', devices: ['cpu', 'vulkan:0'], chat_template: '' }), { device: 'cpu', promptFormat: 'plain' });
 assert.deepEqual(modelDefaults({ format: 'vision', devices: ['mps:0'] }), { device: 'mps:0', promptFormat: 'plain' });
 assert.deepEqual(modelDefaults({ format: 'gguf', devices: ['mps:0', 'cpu', 'vulkan:0'], chat_template: '{{x}}' }), { device: 'mps:0', promptFormat: 'model' });
 assert.deepEqual(modelDefaults({ format: 'gguf', devices: ['cuda:0', 'cpu'], chat_template: '' }), { device: 'cpu', promptFormat: 'plain' });
 assert.deepEqual(modelDefaults({ format: 'safetensors', devices: ['mps:0', 'cpu'], chat_template: '' }), { device: 'cpu', promptFormat: 'plain' });
 assert.deepEqual(modelDefaults({ format: 'safetensors', devices: ['cpu'], chat_template: '  ' }), { device: 'cpu', promptFormat: 'plain' });
 assert.deepEqual(modelDefaults(undefined), { device: 'cpu', promptFormat: 'plain' });
});

test('base completion models offer continuation starters and chat models offer none', () => {
 assert.ok(completionSuggestions({ format: 'safetensors', chat_template: '' }).length > 0);
 assert.deepEqual(completionSuggestions({ format: 'safetensors', chat_template: '{{x}}' }), []);
 assert.deepEqual(completionSuggestions(undefined), []);
});

test('the empty playground offers continuations for base models and short tasks for chat models', () => {
  assert.ok(promptSuggestions({ format: 'safetensors', chat_template: '' }).every(text => !/[?]$/.test(text)));
  assert.match(promptSuggestions({ format: 'safetensors', chat_template: '' })[0], /Once upon a time/);
  assert.match(promptSuggestions({ format: 'safetensors', chat_template: '{{x}}' })[0], /fine-tuning/);
  assert.deepEqual(promptSuggestions(undefined), []);
});

test('the composer summary names the model, its kind and the device', () => {
  assert.equal(composerModelSummary({ name: 'Tiny base', format: 'safetensors', chat_template: '' }, 'cpu'), 'Tiny base · base completion · cpu');
  assert.equal(composerModelSummary({ name: 'Chat model', format: 'safetensors', chat_template: '{{x}}' }, 'mlx:0'), 'Chat model · chat · mlx:0');
  assert.equal(composerModelSummary(undefined, 'cpu'), null);
  assert.equal(composerModelSummary({ format: 'safetensors' }, 'cpu'), null);
});
