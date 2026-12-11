// Phones panel helpers (src/api/phones.ts).
import test from 'node:test';
import assert from 'node:assert/strict';
import { PHONE_REASONS, groupFingerprint, minutesUntil, reasonKey } from '../src/api/phones.ts';

test('reasons the phone page reports have panel strings; unknown ones are dropped', () => {
  for (const reason of PHONE_REASONS) assert.equal(reasonKey(reason), reason);
  assert.equal(reasonKey('something-new'), '');
});

test('fingerprint groups and minutes left', () => {
  assert.equal(groupFingerprint('4f1a22c9e0b3aa11'), '4f1a 22c9');
  assert.equal(groupFingerprint(undefined), '');
  assert.equal(minutesUntil('2026-12-11T10:10:00Z', Date.parse('2026-12-11T10:00:01Z')), 10);
  assert.equal(minutesUntil('2026-12-11T10:00:00Z', Date.parse('2026-12-11T11:00:00Z')), 0);
});

test('the phone page and the panel agree on the reasons', async () => {
  const { readFileSync } = await import('node:fs');
  const policy = readFileSync(new URL('../../modelanvil/compute/phone/policy.js', import.meta.url), 'utf8');
  const block = policy.match(/reason is one of: ([\s\S]*?)\*\//)[1];
  const documented = block.replace(/\*/g, ' ').split(',').map((r) => r.trim()).filter(Boolean);
  assert.deepEqual([...documented].sort(), [...PHONE_REASONS].sort());
});
