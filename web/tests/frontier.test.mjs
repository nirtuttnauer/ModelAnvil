import test from 'node:test';
import assert from 'node:assert/strict';
import { bundleFileOrder, parseParameterTarget } from '../src/api/frontier.ts';

test('parameter targets parse SLM to frontier sizes with optional units', () => {
  assert.equal(parseParameterTarget('135M'), 135_000_000);
  assert.equal(parseParameterTarget('7B'), 7_000_000_000);
  assert.equal(parseParameterTarget('7b'), 7_000_000_000);
  assert.equal(parseParameterTarget('1.5T'), 1_500_000_000_000);
  assert.equal(parseParameterTarget('500 million'.replace(' million', 'M')), 500_000_000);
  assert.equal(parseParameterTarget('1,000,000'), 1_000_000);
  assert.equal(parseParameterTarget('12.5'), 13);
  for (const bad of ['', 'seven B', '7BB', '-1B', 'large', '1e9']) assert.equal(parseParameterTarget(bad), null);
});

test('bundle files put the readable and runtime-specific files first', () => {
  const files = { 'torchrun.sh': '', 'k8s-jobset.yaml': '', 'README.md': '', 'frontier-plan.json': '', 'custom-runner.sh': '', 'notes.txt': '' };
  assert.equal(bundleFileOrder({ ...files, 'pretrain.sh': 'bash script' })[0], 'pretrain.sh');
  assert.deepEqual(bundleFileOrder(files), ['README.md', 'frontier-plan.json', 'k8s-jobset.yaml', 'custom-runner.sh', 'torchrun.sh', 'notes.txt']);
});
