import test from 'node:test';
import assert from 'node:assert/strict';
import { diskShare, downloadPhase, formatBytes, formatEta, formatRate, importProgress } from '../src/api/model-downloads.ts';

const base = { status: 'running', job_status: 'running', files: { a: {}, b: {} }, acquired_files: { a: {} } };

test('byte progress wins over file counts and completion is always full', () => {
  assert.deepEqual(importProgress({ ...base, progress: { bytes_done: 25, bytes_total: 100 } }), { done: 25, total: 100, fraction: 0.25, byFiles: false });
  assert.deepEqual(importProgress(base), { done: 1, total: 2, fraction: 0.5, byFiles: true });
  assert.equal(importProgress({ ...base, status: 'completed', progress: { bytes_done: 99, bytes_total: 100 } }).fraction, 1);
  assert.equal(importProgress({ ...base, progress: { bytes_done: 120, bytes_total: 100 } }).done, 100);
});

test('phases read the job and the bytes', () => {
  assert.equal(downloadPhase(base), 'downloading');
  assert.equal(downloadPhase({ ...base, progress: { bytes_done: 100, bytes_total: 100 } }), 'verifying');
  assert.equal(downloadPhase({ ...base, job_status: 'queued' }), 'queued');
  assert.equal(downloadPhase({ ...base, job_status: 'cancelled' }), 'paused');
  assert.equal(downloadPhase({ ...base, job_status: 'failed' }), 'failed');
  assert.equal(downloadPhase({ ...base, status: 'completed', job_status: 'succeeded' }), 'done');
});

test('human units', () => {
  assert.equal(formatBytes(4_600_000_000), '4.6 GB');
  assert.equal(formatBytes(512), '512 B');
  assert.equal(formatBytes(null), '–');
  assert.equal(formatRate(42_000_000), '42 MB/s');
  assert.equal(formatRate(0), '');
  assert.equal(formatEta(30), 'less than a minute left');
  assert.equal(formatEta(600), '10 min left');
  assert.equal(formatEta(3900), '1 h 5 min left');
  assert.equal(formatEta(null), '');
});

test('disk share needs a filesystem report', () => {
  assert.deepEqual(diskShare({ filesystem: true, free_bytes: 600, total_bytes: 1000, models_bytes: 100, partial_bytes: 50, partial_files: 1 }), { used: 0.4, models: 0.1, partial: 0.05 });
  assert.equal(diskShare({ filesystem: false, free_bytes: null, total_bytes: null, models_bytes: 0, partial_bytes: 0, partial_files: 0 }), null);
});
