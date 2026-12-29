import assert from 'node:assert/strict';
import test from 'node:test';
import { readFileSync } from 'node:fs';
import { inDays, lastClean, losses, validDays } from '../src/api/kept.ts';
import { privacy } from '../src/i18n/messages/areas/privacy.ts';

const run = (state, at = null) => ({ kind: 'x', state, finished_at: at, succeeded_at: at });

test('days are written with the plural of each language', () => {
  assert.deepEqual([inDays(1, 'en'), inDays(7, 'en'), inDays(7, 'es'), inDays(7, 'de')], ['1 day', '7 days', '7 días', '7 Tage']);
});

test('only a whole number of days inside the range counts', () => {
  assert.deepEqual(['', ' ', '0', '1', '7.5', '365', '366', 'x'].map(text => validDays(text, [1, 365])), [null, null, null, 1, null, 365, null, null]);
});

test('the warning adds up what a period deletes and leaves builds out, which get a notice first', () => {
  assert.deepEqual(losses({ failures: 2, feedback: 0, measurements: 5, builds: 3 }), { kinds: [['failures', 2], ['measurements', 5]], total: 7 });
});

test('a kind with two clean-ups shows the worse one, else the older time', () => {
  assert.equal(lastClean([]).state, 'none');
  assert.equal(lastClean([run('ok', '2027-01-02'), run('failed')]).state, 'failed');
  assert.deepEqual(lastClean([run('ok', '2027-01-02'), run('ok', '2027-01-01')]), { state: 'ok', at: '2027-01-01' });
});

test('every kind the server lists has a name', () => {
  const source = readFileSync(new URL('../../modelanvil/ops/stored_text.py', import.meta.url), 'utf8');
  const names = [...source.matchAll(/^    Kind\('([a-z_]+)'/gm)].map(match => match[1]);
  assert.ok(names.length > 10);
  assert.deepEqual(names.filter(name => !privacy[`kept.kind.${name}`]), []);
});
