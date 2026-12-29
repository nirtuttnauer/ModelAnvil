import assert from 'node:assert/strict';
import test from 'node:test';
import { readFileSync } from 'node:fs';
import { deletion } from '../src/i18n/messages/areas/deletion.ts';

const read = path => readFileSync(new URL(path, import.meta.url), 'utf8');

test('every kind of thing the server names as a user has words on screen', () => {
  const server = read('../../modelanvil/ops/deletion.py');
  const who = server.slice(server.indexOf('\nWHO:'), server.indexOf('\ndef describe('));
  const kinds = [...new Set([...who.matchAll(/': \('([a-z_]+)', lambda/g)].map(match => match[1]))];
  const known = read('../src/components/deletion/users.ts').match(/USERS = \[([^\]]+)\]/)[1];
  assert.ok(kinds.length > 10);
  assert.deepEqual(kinds.filter(kind => !deletion[`delete.user.${kind}`] || !known.includes(`'${kind}'`)), []);
});
