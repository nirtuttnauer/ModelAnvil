import test from 'node:test';
import assert from 'node:assert/strict';
import { filterRuns } from '../src/api/run-filter.ts';

const runs = [
  { id: 'r1', method: 'LoRA adapter', status: 'completed' },
  { id: 'r2', method: 'Full SFT', status: 'failed' },
];
const text = run => [run.id, run.method, run.status];

test('runs filter by any visible field, case-insensitively, keeping order', () => {
  assert.deepEqual(filterRuns(runs, '', text), runs);
  assert.deepEqual(filterRuns(runs, '  ', text), runs);
  assert.deepEqual(filterRuns(runs, ' lora ', text).map(run => run.id), ['r1']);
  assert.deepEqual(filterRuns(runs, 'FAILED', text).map(run => run.id), ['r2']);
  assert.deepEqual(filterRuns(runs, 'sft', text).map(run => run.id), ['r2']);
  assert.deepEqual(filterRuns(runs, 'zzz', text), []);
});

test('missing fields never match or break the filter', () => {
  const sparse = [{ id: 'r3', method: null, status: undefined }];
  assert.deepEqual(filterRuns(sparse, 'r3', run => [run.id, run.method, run.status]).map(run => run.id), ['r3']);
  assert.deepEqual(filterRuns(sparse, 'null', run => [run.id, run.method, run.status]), []);
});
