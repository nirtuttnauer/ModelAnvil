import test from 'node:test';
import assert from 'node:assert/strict';
import { fitPreset, matchesPreset, presetSummary } from '../src/api/chat-presets.ts';
const preset = { system_prompt: 'Be brief.', temperature: 0.7, max_tokens: 200, seed: 7, prompt_format: 'chatml' };
test('presets match only when every setting is the same', () => {
  assert.ok(matchesPreset(preset, { ...preset }));
  assert.ok(!matchesPreset(preset, { ...preset, temperature: 0.8 }));
  assert.ok(!matchesPreset(preset, { ...preset, system_prompt: '' }));
});
test('presets are fitted to model limits', () => {
  assert.equal(fitPreset(preset, { max_tokens: 64 }).max_tokens, 64);
  assert.deepEqual(fitPreset(preset, { format: 'cpu-reference', max_tokens: 32 }), { ...preset, max_tokens: 32, temperature: 0, prompt_format: 'plain' });
  assert.equal(fitPreset(preset, undefined).max_tokens, 200);
});
test('summary names what the preset sets', () => {
  assert.equal(presetSummary(preset), 'System prompt · Temperature 0.7 · 200 tokens');
  assert.equal(presetSummary({ ...preset, system_prompt: ' ' }), 'Temperature 0.7 · 200 tokens');
});
