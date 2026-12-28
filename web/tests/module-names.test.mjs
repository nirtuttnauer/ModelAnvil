import assert from 'node:assert/strict';
import { readdirSync } from 'node:fs';
import test from 'node:test';

test('no two modules in a folder differ only in upper and lower case', () => {
  // On macOS and Windows './Backup' and './backup' are the same file, so such a pair only builds on Linux.
  const seen = new Map();
  for (const entry of readdirSync(new URL('../src', import.meta.url), { recursive: true })) {
    if (!/\.tsx?$/.test(entry)) continue;
    const name = entry.replace(/\.tsx?$/, '');
    const other = seen.get(name.toLowerCase());
    assert.ok(other === undefined || other === name, `${other} and ${name} are one file on macOS and Windows`);
    seen.set(name.toLowerCase(), name);
  }
});
