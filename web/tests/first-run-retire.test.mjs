import assert from 'node:assert/strict';
import test from 'node:test';
import { firstRunFinished, firstRunKey, retireFirstRun } from '../src/api/first-run.ts';

function memory() { const data = new Map(); return { getItem: k => data.get(k) ?? null, setItem: (k, v) => data.set(k, v) }; }

test('work elsewhere retires an unfinished guide once', () => {
  const storage = memory();
  assert.equal(firstRunFinished('p1', storage), false);
  assert.equal(retireFirstRun('p1', storage), true);
  assert.equal(firstRunFinished('p1', storage), true);
  assert.equal(retireFirstRun('p1', storage), false);
  assert.equal(firstRunFinished('p2', storage), false);
});

test('a guide that reached its first reply keeps its record', () => {
  const storage = memory();
  storage.setItem(firstRunKey('p1'), JSON.stringify({ startedAt: 10, replyAt: 20 }));
  assert.equal(retireFirstRun('p1', storage), false);
  assert.deepEqual(JSON.parse(storage.getItem(firstRunKey('p1'))), { startedAt: 10, replyAt: 20 });
});
