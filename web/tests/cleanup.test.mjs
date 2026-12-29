import assert from 'node:assert/strict';
import test from 'node:test';
import { cleanupProblem } from '../src/api/cleanup.ts';

const row = (kind, state, at) => ({ kind, state, finished_at: at, succeeded_at: at });

test('a failed clean-up is said first and names each kind once', () => {
  const said = cleanupProblem([row('uploads', 'failed', null), row('partial_files', 'failed', null), row('failures', 'late', '2027-01-01T00:00:00Z')]);
  assert.deepEqual([said.tone, said.key, said.kinds], ['error', 'cleanup.failed', ['uploads']]);
});

test('a missing run names the oldest one, and nothing is said while all is well or new', () => {
  const late = cleanupProblem([row('failures', 'late', '2027-01-03T00:00:00Z'), row('replays', 'late', '2027-01-01T00:00:00Z'), row('feedback', 'ok', '2026-01-01T00:00:00Z')]);
  assert.deepEqual([late.tone, late.key, late.at], ['caution', 'cleanup.late', '2027-01-01T00:00:00Z']);
  assert.equal(cleanupProblem([row('failures', 'ok', '2027-01-03T00:00:00Z'), row('replays', 'waiting', null)]), null);
});
