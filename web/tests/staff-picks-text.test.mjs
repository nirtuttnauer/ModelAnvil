import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { pickText } from '../src/api/model-hub.ts';
import { setLocale } from '../src/i18n/index.ts';
import { picks } from '../src/i18n/messages/areas/picks.ts';

const file = JSON.parse(readFileSync(new URL('../../modelanvil/runners/staff_picks.json', import.meta.url), 'utf8'));
const written = [file.note, ...file.collections.flatMap(item => [item.title, item.description]), ...file.picks.flatMap(item => [item.summary, ...item.tags])];

test('every text about a recommended model has its translations', () => {
  const known = new Set(Object.values(picks).map(row => row[0]));
  assert.deepEqual([...new Set(written)].filter(text => !known.has(text)), [], 'Add the new text to web/src/i18n/messages/areas/picks.ts.');
});

test('a recommended model is described in the chosen language, and unknown text stays as written', () => {
  assert.equal(pickText('Vision'), 'Vision');
  setLocale('he');
  try {
    assert.equal(pickText('Vision'), 'תמונות');
    assert.equal(pickText('Something new'), 'Something new');
  } finally { setLocale('en'); }
});
