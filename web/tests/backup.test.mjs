import test from 'node:test';
import assert from 'node:assert/strict';
import { backupNotice, nextBackupPoll, operationPercent, timeInName } from '../src/components/shell/backupStatus.ts';

const quiet = { can_restore: true, weekly: false, error: null, overdue: false, next_at: null, waiting_for: null, operation: null, restore_ready: null, outcome: null, reminder: false };

test('the notice shows a restore first, then a weekly backup that failed or is late, then the reminder', () => {
  const everything = { ...quiet, weekly: true, reminder: true, overdue: true, next_at: 5, waiting_for: 'A build is working.',
    error: { at: 4, reason: 'The drive is not connected.', scheduled: true }, outcome: { result: 'failed', reason: 'x', report: null }, restore_ready: {} };
  assert.equal(backupNotice(null).kind, 'none');
  assert.equal(backupNotice(quiet).kind, 'none');
  assert.equal(backupNotice(everything).kind, 'ready');
  assert.equal(backupNotice({ ...everything, restore_ready: null }).kind, 'restore-failed');
  assert.notEqual(backupNotice({ ...everything, can_restore: false }).kind, 'ready', 'only an owner can restart into a restored workspace');
  const late = { ...everything, restore_ready: null, outcome: null };
  assert.deepEqual(backupNotice(late), { kind: 'failed', at: 4, reason: 'The drive is not connected.' });
  assert.deepEqual(backupNotice({ ...late, error: null }), { kind: 'overdue', due: 5, reason: 'A build is working.' });
  assert.equal(backupNotice({ ...late, error: null, overdue: false }).kind, 'reminder');
});

test('a backup that a person started and that failed is shown where they started it, not at the top', () => {
  assert.equal(backupNotice({ ...quiet, weekly: true, error: { at: 4, reason: 'x', scheduled: false } }).kind, 'none');
});

test('nothing interrupts while a backup is running', () => {
  assert.equal(backupNotice({ ...quiet, reminder: true, operation: { state: 'running' } }).kind, 'none');
  assert.ok(nextBackupPoll({ operation: { state: 'running' } }, true) < nextBackupPoll(quiet, true));
  assert.ok(nextBackupPoll(quiet, true) < nextBackupPoll(quiet, false));
});

test('times come from the name, and progress never passes 100', () => {
  assert.equal(timeInName('20261227T183005Z-1a2b3c4d'), Date.UTC(2026, 11, 27, 18, 30, 5) / 1000);
  assert.equal(timeInName('something else'), null);
  assert.equal(operationPercent({ done: 5, total: 0 }), 0);
  assert.equal(operationPercent({ done: 12, total: 10 }), 100);
  assert.equal(operationPercent({ done: 999, total: 1000 }), 99);
});
