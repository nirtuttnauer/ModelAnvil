import test from 'node:test';
import assert from 'node:assert/strict';
import { deviceSummary, formatCode, minutesLeft } from '../src/api/home-computers.ts';

test('pairing codes are shown in groups of four however they are typed', () => {
  assert.equal(formatCode('abcd efgh jklm npqr'), 'ABCD-EFGH-JKLM-NPQR');
  assert.equal(formatCode('ab-cd'), 'ABCD');
  assert.equal(formatCode('ABCD-EFGH-JKLM-NPQR-STVW'), 'ABCD-EFGH-JKLM-NPQR');
  assert.equal(formatCode(''), '');
});

test('device summary names the device, the count and memory per device', () => {
  assert.equal(deviceSummary({ device: 'Apple M5 Pro', device_count: 1, memory_bytes: 36 * 1024 ** 3 }), 'Apple M5 Pro · 36 GiB');
  assert.equal(deviceSummary({ device: 'NVIDIA RTX 4090', device_count: 2, memory_bytes: 24 * 1024 ** 3 }), '2 × NVIDIA RTX 4090 · 24 GiB');
  assert.equal(deviceSummary({ device: null, device_count: null, memory_bytes: null }), '');
});

test('code lifetime counts down in whole minutes', () => {
  const now = Date.parse('2026-12-11T12:00:00Z');
  assert.equal(minutesLeft(now / 1000 + 541, now), 10);
  assert.equal(minutesLeft(now / 1000 - 5, now), 0);
  assert.equal(minutesLeft(undefined, now), 0);
});
