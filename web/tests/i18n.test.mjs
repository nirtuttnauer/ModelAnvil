import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { en } from '../src/i18n/messages/en.ts';
import { he } from '../src/i18n/messages/he.ts';
import { es } from '../src/i18n/messages/es.ts';
import { de } from '../src/i18n/messages/de.ts';
import { detectLocale, format, LOCALES, localeDirection, setLocale, t, tp, translate } from '../src/i18n/index.ts';

const catalogs = { he, es, de };
const placeholders = text => [...text.matchAll(/\{(\w+)\}/g)].map(match => match[1]).sort();

for (const [code, catalog] of Object.entries(catalogs)) {
  test(`${code} translates every English key with the same placeholders`, () => {
    assert.deepEqual(Object.keys(catalog).sort(), Object.keys(en).sort());
    for (const [key, text] of Object.entries(catalog)) {
      assert.ok(text.trim(), `${code} ${key} is empty`);
      // Plural forms may drop {count} where the language spells "one" out.
      if (/\.(one|two)$/.test(key)) continue;
      assert.deepEqual(placeholders(text), placeholders(en[key]), `${code} ${key} placeholders`);
    }
  });
}

test('the saved language wins, then the browser languages, then English', () => {
  assert.equal(detectLocale('de', ['he-IL']), 'de');
  assert.equal(detectLocale(null, ['fr-FR', 'es-MX']), 'es');
  assert.equal(detectLocale(null, ['iw-IL']), 'he');
  assert.equal(detectLocale('xx', ['ja']), 'en');
});

test('Hebrew is the only right-to-left language and every language names itself', () => {
  assert.deepEqual(LOCALES.filter(locale => locale.dir === 'rtl').map(locale => locale.code), ['he']);
  assert.equal(localeDirection('he'), 'rtl');
  assert.equal(new Set(LOCALES.map(locale => locale.name)).size, LOCALES.length);
});

test('placeholders and plurals follow the active language', () => {
  assert.equal(format('{a} of {b}', { a: 1, b: 'x' }), '1 of x');
  assert.equal(translate('de', 'setup.readyCount', { ready: 2, total: 6 }), '2 von 6 bereit.');
  setLocale('en');
  assert.equal(tp('overview.running', 1), '1 comparison running');
  assert.equal(tp('overview.running', 3), '3 comparisons running');
  setLocale('he');
  assert.equal(tp('overview.running', 1), 'השוואה אחת רצה');
  assert.equal(tp('overview.running', 4), '4 השוואות רצות');
  assert.equal(t('nav.overview'), 'סקירה');
  setLocale('en');
  assert.equal(t('nav.overview'), 'Overview');
});

test('the shell reads page names from the catalog, not hard-coded text', () => {
  const main = [
    readFileSync(new URL('../src/main.tsx', import.meta.url), 'utf8'),
    readFileSync(new URL('../src/app/navigation.ts', import.meta.url), 'utf8'),
  ].join('\n');
  assert.doesNotMatch(main, /const descriptions: Record<Page, string>/);
  assert.match(main, /t\(`nav\.\$\{slugFor\(name\)\}`/);
});
