import test from 'node:test';
import assert from 'node:assert/strict';
import {
  EMPTY_FILTERS, bestCapacity, compactCount, compactParameters, defaultQuantization, estimateRunBytes, filterByFit,
  hubFit, modelFit, needsHub, pickAsHubModel, presetFor, relativeDate, searchPath,
} from '../src/api/model-hub.ts';

const gib = 1024 ** 3;
const now = Date.now();
const target = { id: '1', name: 'Studio', hostBytes: 32 * gib, acceleratorBytes: null, backend: '', runtimeContract: '', connected: true, busy: false, observedAt: now, maxAgeSeconds: 60 };
const row = { repo_id: 'unsloth/Qwen3-8B-GGUF', revision: 'a'.repeat(40), task: 'text-generation', license: 'apache-2.0', gated: false, downloads: 1, likes: 1,
  architecture: 'qwen3', parameters: 8.2e9, context_length: 40960, formats: ['gguf'], quantizations: ['Q4_K_M', 'Q8_0'], gguf_files: 2,
  gguf_variants: [{ quantization: 'Q4_K_M', filename: 'Qwen3-8B-Q4_K_M.gguf' }, { quantization: 'Q8_0', filename: 'Qwen3-8B-Q8_0.gguf' }], base_model: null, last_modified: null };

test('search paths carry only chosen filters and browse trending without a query', () => {
  assert.equal(searchPath(' qwen ', EMPTY_FILTERS), '/api/v1/model-imports/search/?q=qwen');
  assert.equal(searchPath('', { ...EMPTY_FILTERS, format: 'gguf', size: 'small' }), '/api/v1/model-imports/search/?size=small&format=gguf&sort=trending');
  assert.equal(needsHub('', { ...EMPTY_FILTERS, fits: true }), false);
  assert.equal(needsHub('', { ...EMPTY_FILTERS, license: 'mit' }), true);
});

test('newcomers start at Q4_K_M and memory estimates follow bits per weight', () => {
  assert.equal(defaultQuantization(['Q8_0', 'Q4_K_M', 'BF16']), 'Q4_K_M');
  assert.equal(defaultQuantization(['BF16', 'Q8_0']), 'Q8_0');
  assert.equal(defaultQuantization([], 'safetensors'), 'BF16');
  assert.equal(estimateRunBytes(8e9, 'BF16'), Math.round(8e9 * 2 * 1.2 + 0.5 * gib));
  assert.ok(estimateRunBytes(8e9, 'Q4_K_M') < estimateRunBytes(8e9, 'Q8_0'));
  assert.equal(estimateRunBytes(null, 'Q4_K_M'), null);
  assert.equal(estimateRunBytes(8e9, 'MYSTERY'), null);
});

test('fit compares with the biggest fresh machine and prefers reported GPU memory', () => {
  const gpu = { ...target, id: '2', name: 'GPU box', hostBytes: 64 * gib, acceleratorBytes: 24 * gib };
  assert.deepEqual(bestCapacity([target, gpu], now), { bytes: 32 * gib, name: 'Studio', kind: 'host' });
  assert.equal(bestCapacity([{ ...target, connected: false }], now), null);
  assert.equal(bestCapacity([{ ...target, observedAt: now - 120000 }], now), null);
  const capacity = { bytes: 16 * gib, name: 'x', kind: 'host' };
  assert.equal(hubFit(8 * gib, capacity), 'fits');
  assert.equal(hubFit(14 * gib, capacity), 'tight');
  assert.equal(hubFit(20 * gib, capacity), 'too-big');
  assert.equal(hubFit(null, capacity), 'unknown');
  assert.equal(modelFit(row, capacity).fit, 'fits');
  assert.equal(modelFit({ ...row, parameters: 70e9 }, capacity).fit, 'too-big');
  assert.deepEqual(filterByFit([row, { ...row, parameters: 70e9 }], capacity, true).length, 1);
  assert.equal(filterByFit([row, { ...row, parameters: 70e9 }], null, true).length, 2);
});

test('a hub pick opens the import pinned to the recommended GGUF file', () => {
  const pick = { repo_id: 'Qwen/Qwen3-8B', name: 'Qwen3 8B', publisher: 'Qwen', collection: 'reasoning', summary: 's', parameters: 8.2e9, license: 'apache-2.0', task: 'text-generation', tags: [], recommended_format: 'gguf', gguf_repo: 'unsloth/Qwen3-8B-GGUF' };
  assert.deepEqual(presetFor({ model: row, pick }), { repo: 'unsloth/Qwen3-8B-GGUF', revision: 'a'.repeat(40), name: 'Qwen3 8B Q4_K_M', format: 'gguf', filename: 'Qwen3-8B-Q4_K_M.gguf' });
  const plain = { ...row, repo_id: 'owner/tiny', formats: ['safetensors'], gguf_variants: [] };
  assert.deepEqual(presetFor({ model: plain }), { repo: 'owner/tiny', revision: 'a'.repeat(40), name: 'tiny', format: 'safetensors' });
  assert.equal(pickAsHubModel({ ...pick, recommended_format: 'safetensors' }).revision, null);
});

test('compact labels', () => {
  assert.equal(compactParameters(8190735360), '8.2B');
  assert.equal(compactParameters(11950000000), '12B');
  assert.equal(compactParameters(135e6), '135M');
  assert.equal(compactCount(1234567), '1.2M');
  assert.equal(compactCount(null), '–');
  assert.equal(relativeDate(new Date(now - 3 * 86400000).toISOString(), now), '3 days ago');
  assert.equal(relativeDate('nope', now), '');
});

import { downloadOptions, presetForOption, benchmarkScale, runBytesFromFile, quantizationDetail } from '../src/api/model-hub.ts';

const card = { ...row, tags: [], languages: [], datasets: [], files: [], safetensors_bytes: null, import_limit_bytes: 8 * gib, benchmarks: [], readme: null, readme_truncated: false, training_supported: false,
  gguf_variants: [{ quantization: 'Q4_K_M', filename: 'Qwen3-8B-Q4_K_M.gguf', byte_size: 5 * gib }, { quantization: 'Q8_0', filename: 'Qwen3-8B-Q8_0.gguf', byte_size: 8.1 * gib }] };

test('download options put importable files first, recommend Q4_K_M and block files over the import limit', () => {
  const options = downloadOptions(card, { bytes: 12 * gib, name: 'x', kind: 'host' });
  assert.deepEqual(options.map(item => [item.label, item.recommended, !!item.blocked, item.fit]), [['Q4_K_M', true, false, 'fits'], ['Q8_0', false, true, 'tight']]);
  assert.equal(options[0].required, runBytesFromFile(5 * gib));
  assert.deepEqual(presetForOption(card, options[0], 'Qwen3 8B'), { repo: card.repo_id, revision: card.revision, name: 'Qwen3 8B Q4_K_M', format: 'gguf', filename: 'Qwen3-8B-Q4_K_M.gguf' });
  assert.equal(presetForOption(card, options[0]).name, 'Qwen3-8B Q4_K_M');
});

test('plain weights over the limit hand the recommendation to an importable file', () => {
  const big = { ...card, formats: ['safetensors'], gguf_variants: [], safetensors_bytes: 16 * gib };
  const options = downloadOptions(big, null);
  assert.equal(options.length, 1); assert.match(options[0].blocked, /8 GiB import limit/); assert.equal(options[0].recommended, false);
  const small = downloadOptions({ ...big, safetensors_bytes: 1 * gib }, null);
  assert.equal(small[0].recommended, true); assert.equal(small[0].fit, 'unknown');
});

test('benchmark scale and quality labels', () => {
  assert.equal(benchmarkScale(0.712), 71.2);
  assert.equal(benchmarkScale(71.2), 71.2);
  assert.equal(benchmarkScale(940), null);
  assert.match(quantizationDetail('Q4_K_M'), /recommended/);
  assert.match(quantizationDetail('BF16'), /Full quality/);
});

test('avatarTone is stable per publisher and stays in the four chart tints', async () => {
  const { avatarTone } = await import('../src/api/model-hub.ts');
  assert.equal(avatarTone('Qwen'), avatarTone('qwen'));
  for (const name of ['google', 'Qwen', 'meta-llama', 'microsoft', 'HuggingFaceTB', '']) assert.match(avatarTone(name), /^[1-4]$/);
});
