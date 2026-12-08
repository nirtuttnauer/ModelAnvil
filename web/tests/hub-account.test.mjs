import test from 'node:test';
import assert from 'node:assert/strict';
import { connectionSummary, parseHubReference, tokenProblem } from '../src/api/hub-account.ts';

test('pasted Hugging Face links and IDs resolve to a model repo', () => {
  const model = repoId => ({ kind: 'model', repoId });
  assert.deepEqual(parseHubReference('https://huggingface.co/Qwen/Qwen3-8B'), model('Qwen/Qwen3-8B'));
  assert.deepEqual(parseHubReference('huggingface.co/unsloth/Qwen3-8B-GGUF/tree/main'), model('unsloth/Qwen3-8B-GGUF'));
  assert.deepEqual(parseHubReference('https://hf.co/acme/private-model/blob/main/config.json?x=1#top'), model('acme/private-model'));
  assert.deepEqual(parseHubReference('https://www.huggingface.co/google/gemma-4-E4B-it'), model('google/gemma-4-E4B-it'));
  assert.deepEqual(parseHubReference('hf://HuggingFaceTB/SmolLM2-135M-Instruct'), model('HuggingFaceTB/SmolLM2-135M-Instruct'));
  assert.deepEqual(parseHubReference('  meta-llama/Llama-3.2-3B-Instruct '), model('meta-llama/Llama-3.2-3B-Instruct'));
});

test('datasets and spaces are recognised but not treated as models', () => {
  assert.equal(parseHubReference('https://huggingface.co/datasets/acme/chats').kind, 'dataset');
  assert.equal(parseHubReference('https://huggingface.co/spaces/acme/demo').kind, 'space');
});

test('plain searches and other sites are not links', () => {
  for (const value of ['qwen3', 'qwen 3/8b', '', 'https://evil.example/Qwen/Qwen3-8B', 'https://huggingface.co.evil.example/a/b',
    'https://huggingface.co/settings/tokens', 'https://huggingface.co/Qwen', 'a/b/c', '../x/y', 'owner/..', 'https://huggingface.co/docs/hub']) {
    assert.equal(parseHubReference(value), null, value);
  }
});

test('connection summary never shows the token and says what connecting unlocks', () => {
  const base = { connected: false, source: null, username: null, organizations: [], token_name: null, token_role: null, token_hint: null, verified_at: null, needs_reconnect: false, can_manage: true };
  assert.match(connectionSummary(base), /Public models only/);
  assert.match(connectionSummary({ ...base, connected: true, source: 'project', username: 'nir', organizations: ['acme'] }), /@nir.*acme/);
  assert.match(connectionSummary({ ...base, connected: true, source: 'environment', username: 'ops', can_manage: false }), /administrator/);
  assert.match(connectionSummary({ ...base, needs_reconnect: true }), /Connect again/);
  assert.match(connectionSummary(null), /Checking/);
});

test('token text is checked before it is sent', () => {
  assert.equal(tokenProblem('hf_' + 'a'.repeat(30)), '');
  assert.match(tokenProblem(''), /Paste/);
  assert.match(tokenProblem('ghp_abc12345'), /hf_/);
  assert.match(tokenProblem('hf_ab cd ef'), /incomplete/);
});

test('owner filter lists only owners that have models', async () => {
  const { ownerOptions } = await import('../src/api/hub-account.ts');
  const rows = [{ owner: 'nir' }, { owner: 'nir' }, { owner: 'acme' }];
  assert.deepEqual(ownerOptions(['nir', 'acme', 'empty-org'], rows).map(o => o.label), ['All (3)', 'nir (2)', 'acme (1)']);
});

test('Data Lab dataset references accept dataset links and bare IDs only', async () => {
  const { datasetReference, defaultFile, importName, filePath } = await import('../src/api/hub-datasets.ts');
  assert.equal(datasetReference('https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k/tree/main'), 'HuggingFaceH4/ultrachat_200k');
  assert.equal(datasetReference('acme/support-chats'), 'acme/support-chats');
  assert.equal(datasetReference('https://huggingface.co/Qwen/Qwen3-8B'), null);
  assert.equal(datasetReference('https://huggingface.co/spaces/a/b'), null);
  assert.equal(datasetReference('ultrachat'), null);
  const dataset = { repo_id: 'acme/support-chats', revision: 'b'.repeat(40), pretty_name: null, files: [
    { filename: 'big.csv', importable: false, split: 'train' }, { filename: 'data/test.jsonl', importable: true, split: 'test' }] };
  assert.equal(defaultFile(dataset).filename, 'data/test.jsonl');
  assert.equal(importName(dataset, dataset.files[1]), 'support-chats (test)');
  assert.match(filePath(dataset, 'data/test.jsonl'), /filename=data%2Ftest\.jsonl/);
});

test('publish target checks owner and name before sending', async () => {
  const { repoProblem, blockerLink } = await import('../src/api/hub-publish.ts');
  assert.equal(repoProblem('nir/support-slm', ['nir', 'acme']), '');
  assert.equal(repoProblem('acme/support-slm', ['nir', 'acme']), '');
  assert.match(repoProblem('other/x', ['nir', 'acme']), /one of nir, acme/);
  assert.match(repoProblem('nir', ['nir']), /owner\/name/);
  assert.match(repoProblem('nir/a b', ['nir']), /letters/);
  assert.equal(blockerLink('Allow https://huggingface.co under Workspace settings › Privacy to publish.'), null);
  assert.equal(blockerLink('The connected token can only read. Reconnect…').href, '#models?tab=discover');
});
