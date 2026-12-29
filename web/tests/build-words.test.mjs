import test from 'node:test';
import assert from 'node:assert/strict';
import { buildWords, checkWords, languageName } from '../src/api/build-words.ts';
import { toolWords } from '../src/api/tool-words.ts';
import { setLocale } from '../src/i18n/index.ts';
import { steps } from '../src/i18n/messages/areas/steps.ts';

const inLanguage = (locale, check) => { setLocale(locale); try { check(); } finally { setLocale('en'); } };
const places = text => [...text.matchAll(/\{(\w+)\}/g)].map(match => match[1]).sort();

test('every sentence about a build keeps its values in every language', () => {
  for (const [key, row] of Object.entries(steps)) for (const text of row) {
    assert.deepEqual(places(text), places(row[0]), key);
  }
  const english = Object.values(steps).map(row => row[0]);
  assert.equal(new Set(english).size, english.length, 'two rows for one sentence');
});

test('English is shown exactly as the server sent it', () => {
  assert.equal(buildWords('Finished 30 steps.'), 'Finished 30 steps.');
});

test('names and notes of steps are shown in the chosen language', () => {
  inLanguage('he', () => {
    assert.equal(buildWords('Train'), 'אימון');
    assert.equal(buildWords('Finished 30 steps.'), 'הסתיימו 30 צעדים.');
    assert.equal(buildWords('Compare with version 3, the live one'), 'השוואה מול גרסה 3, הפעילה');
    assert.equal(buildWords('Uses version 2 of "Is it 5 cases? yes": 40 cases.'), 'גרסה 2 של "\u2068Is it 5 cases? yes\u2069" בשימוש: 40 מקרים.');
    assert.equal(buildWords('Serving as "tickets" because a person chose to. Blind test: worse than the base model.'), 'פעיל בשם "\u2068tickets\u2069" לפי בחירה של אדם. המבחן העיוור: גרוע יותר מאשר מודל הבסיס.');
  });
  inLanguage('de', () => {
    assert.equal(buildWords('Better than the live version: 30 of 40 passed, version 2 25, base model 12. 6 newly right, 1 newly wrong.'),
      'Besser als die Live-Version: 30 von 40 bestanden, Version 2: 25, Basismodell: 12. Neu richtig: 6, neu falsch: 1.');
    assert.equal(buildWords('48 of 60 written, 41 kept. Writing more to replace the ones that were dropped. The GPU could not run it, so it runs on the CPU, which is slower.'),
      `48 von 60 geschrieben, 41 behalten. ${steps['steps.note.replacing'][3]} ${steps['steps.note.onCpu'][3]}`);
  });
  inLanguage('es', () => {
    assert.equal(buildWords('1 row without a message or an answer. The build leaves them out.'), 'Filas sin mensaje o sin respuesta: 1. La construcción las descarta.');
    assert.equal(buildWords('Too few rows to train on: billing (3 more), refunds (12 more).'), 'Muy pocas filas para entrenar: \u2068billing (3 más), refunds (12 más)\u2069.');
    assert.equal(buildWords('Too few rows to train on: billing (1 more). A teacher model writes the missing ones, for training only. Your own rows would teach it better.'),
      `Muy pocas filas para entrenar: \u2068billing (1 más)\u2069. ${steps['steps.check.teacherWrites'][2]} ${steps['steps.check.ownBetter'][2]}`);
    assert.equal(buildWords('Too few rows to train on: billing (1 more). Something new.'), '\u2068Too few rows to train on: billing (1 more). Something new.\u2069');
    assert.equal(buildWords('Live as "a", chosen by J. Smith.'), 'En uso como «\u2068a\u2069», elegido por \u2068J. Smith\u2069.');
    assert.equal(buildWords('A teacher model writes 40 German test cases first, spread over the labels. Training never sees them.'),
      'Un modelo profesor escribe primero 40 casos de prueba en alemán, repartidos entre las etiquetas. El entrenamiento nunca los ve.');
  });
});

test('decimals are written as the reader writes them', () => {
  const disk = 'Waiting for disk space: this step needs about 13.0 GB of free disk space and 3.5 GB is free.';
  inLanguage('de', () => { const text = buildWords(disk); assert.ok(text.includes('13,0') && text.includes('3,5'), text); });
  inLanguage('he', () => assert.ok(buildWords(disk).includes('3.5')));
});

test('labels that hold "and" are not taken apart', () => {
  const check = { code: 'similar_labels', message: 'returns and refunds and Returns and Refunds differ only in capitals or spacing. Join them if they mean the same.',
    action: { kind: 'merge', labels: ['returns and refunds'], into: 'Returns and Refunds' } };
  inLanguage('de', () => assert.equal(checkWords(check),
    `\u2068returns and refunds\u2069 und \u2068Returns and Refunds\u2069 unterscheiden sich nur in Großschreibung oder Leerzeichen. ${steps['steps.check.joinSame'][3]}`));
  assert.equal(checkWords(check), check.message);
});

test('text with a part that is not known stays whole, in English', () => {
  inLanguage('he', () => {
    assert.equal(buildWords('Finished 30 steps. Something new.'), '\u2068Finished 30 steps. Something new.\u2069');
    assert.equal(buildWords(''), '');
  });
});

test('languages and tools have their names in the chosen language', () => {
  inLanguage('es', () => assert.deepEqual([languageName('German'), languageName('German', true)], ['alemán', 'Alemán']));
  inLanguage('he', () => {
    assert.equal(languageName('German'), 'גרמנית');
    assert.equal(languageName('Klingon'), 'Klingon');
    assert.match(toolWords('Choose which tools chat may use in Settings > Connect agents.'), /^בחרו בהגדרות/);
    assert.equal(toolWords('My server'), 'My server');
  });
});

test('every sentence is found alone and beside another one, with nothing left in English', () => {
  const sample = { other: 'the base model', outcome: 'No clear difference', writer: 'A teacher model writes', metric: 'a pattern match', language: 'German', names: 'a (3), b (2)', name: 'Foo', who: 'Foo', reason: 'Foo', into: 'Foo' };
  const texts = Object.entries(steps).filter(([key]) => /^steps\.(note|warn|plan|check)\./.test(key) && key !== 'steps.warn.noAdvice')
    .map(([, row]) => row[0].replace(/\{(\w+)\}/g, (_, place) => sample[place] ?? '7'));
  inLanguage('de', () => {
    for (const text of texts) for (const whole of [text, `${text} Not needed.`, `Not needed. ${text}`]) {
      const shown = buildWords(whole);
      assert.ok(!shown.includes('Not needed.') && shown !== `\u2068${whole}\u2069`, `${whole} -> ${shown}`);
    }
  });
});
