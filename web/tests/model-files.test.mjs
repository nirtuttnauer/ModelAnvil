import test from 'node:test';
import assert from 'node:assert/strict';
import { modelFilesNotice, nextFilesPoll } from '../src/components/shell/modelFilesStatus.ts';

const quiet = { connected: true, can_move: true, ready: null, operation: null, outcome: null };

test('a missing drive is said first, then how a move ended, then a copy that waits', () => {
  const everything = { ...quiet, connected: false, ready: { folder: '/x', bytes: 1 }, outcome: { result: 'failed', reason: 'x' } };
  assert.equal(modelFilesNotice(null), 'none');
  assert.equal(modelFilesNotice(quiet), 'none');
  assert.equal(modelFilesNotice(everything), 'away');
  assert.equal(modelFilesNotice({ ...everything, connected: true }), 'failed');
  assert.equal(modelFilesNotice({ ...everything, connected: true, outcome: null }), 'ready');
  assert.equal(modelFilesNotice({ ...everything, connected: true, outcome: null, can_move: false }), 'none');
  assert.equal(modelFilesNotice({ ...everything, connected: true, operation: { state: 'running' } }), 'none');
});

test('a running copy and a missing drive are looked at more often', () => {
  assert.ok(nextFilesPoll({ ...quiet, operation: { state: 'running' } }, false) < nextFilesPoll({ ...quiet, connected: false }, false));
  assert.ok(nextFilesPoll({ ...quiet, connected: false }, false) < nextFilesPoll(quiet, false));
});
