import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { buildWords } from '../src/api/build-words.ts';
import { madeName } from '../src/api/made-names.ts';
import { pickText } from '../src/api/model-hub.ts';
import { exampleText } from '../src/api/training-dataset.ts';
import { setLocale } from '../src/i18n/index.ts';
import { picks } from '../src/i18n/messages/areas/picks.ts';

const python = path => readFileSync(new URL(`../../modelanvil/${path}`, import.meta.url), 'utf8');
const plain = text => text.replace(/[\u2068\u2069]/g, '');
const inHebrew = run => { setLocale('he'); try { run(); } finally { setLocale('en'); } };

test('names that a build made are shown in the chosen language, and names people chose stay', () => {
  const rows = 'support-topics (training rows, build 1a2b3c4d-99887766)';
  assert.equal(madeName(rows), rows);
  inHebrew(() => {
    assert.equal(plain(madeName('Blind test of support-topics')), 'המבחן העיוור של support-topics');
    assert.equal(plain(madeName('Blind test of support-topics (0123456789ab)')), 'המבחן העיוור של support-topics (0123456789ab)');
    assert.equal(plain(madeName(rows)), 'support-topics (שורות אימון, בנייה 1a2b3c4d-99887766)');
    assert.equal(plain(madeName(`${rows} 2`)), 'support-topics (שורות אימון, בנייה 1a2b3c4d-99887766) 2');
    assert.equal(plain(madeName('a (teacher examples, build 1a2b3c4d-99887766)')), 'a (דוגמאות ממודל מורה, בנייה 1a2b3c4d-99887766)');
    assert.equal(madeName('My tickets (May)'), 'My tickets (May)');
    assert.equal(madeName(''), '');
    assert.match(plain(buildWords('Version 1 of "Blind test of support-topics", 30 cases.')), /המבחן העיוור של support-topics/);
  });
  assert.match(python('builds/fixed_tests.py'), /name = f'Blind test of \{build\.name\}'/, 'The name changed: update made-names.ts.');
  assert.match(python('builds/steps/train.py'), /ending = f' \(\{kind\}, build \{build\.build_id\.hex\[-8:\]\}-\{digest\}\)'/, 'The name changed: update made-names.ts.');
});

test('every reason why a row cannot be read has its translations', () => {
  const source = python('data/training_import.py');
  const part = name => source.slice(source.indexOf(`def ${name}(`)).split(/\n(?=def )/)[0];
  const reasons = ['mapped_record', '_training_records'].flatMap(name => [...part(name).matchAll(/raise SourceImportError\(f(['"])(.*)\1\)/g)].map(found => found[2]));
  assert.ok(reasons.length >= 14, `found ${reasons.length}`);
  inHebrew(() => {
    for (const reason of reasons) {
      const message = reason.replace('{number}', '3').replace('{index + 1}', '2').replace(/\{[^}]+\}/g, 'subject');
      assert.match(message, /^Example 3[,:]/);
      const shown = plain(exampleText({ code: 'formatting' }, { row: 3, message }));
      assert.notEqual(shown, message, `Add to 'rows.bad.*' in rows.ts: ${message}`);
      assert.match(shown, /[\u0590-\u05ff]/);
      assert.doesNotMatch(shown, /Example|\{/);
    }
  });
});

test('the model the guide recommends is described in the chosen language', () => {
  const known = new Set(Object.values(picks).map(row => row[0]));
  const line = python('api/views/guided_training.py').match(/'description': '([^']+)' if large else '([^']+)'/);
  assert.ok(line);
  for (const text of [line[1], line[2]]) { assert.ok(known.has(text), `Add to picks.ts: ${text}`); inHebrew(() => assert.match(pickText(text), /[\u0590-\u05ff]/)); }
});
