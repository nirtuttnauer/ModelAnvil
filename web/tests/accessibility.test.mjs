import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { announcementText } from '../src/components/primitives/announce.ts';
import { tabKeyTarget } from '../src/components/primitives/keyboard.ts';

test('announcements collapse whitespace and cut long replies at a word', () => {
  assert.equal(announcementText('  Hello\n\n there  '), 'Hello there');
  const long = 'word '.repeat(400);
  const text = announcementText(long, 100);
  assert.ok(text.length <= 101);
  assert.ok(text.endsWith('word…'));
});

test('tab arrows follow the reading direction and wrap', () => {
  assert.equal(tabKeyTarget('ArrowRight', 0, 3, false), 1);
  assert.equal(tabKeyTarget('ArrowLeft', 0, 3, false), 2);
  assert.equal(tabKeyTarget('ArrowRight', 0, 3, true), 2);
  assert.equal(tabKeyTarget('ArrowLeft', 2, 3, true), 0);
  assert.equal(tabKeyTarget('Home', 2, 3, false), 0);
  assert.equal(tabKeyTarget('End', 0, 3, true), 2);
  assert.equal(tabKeyTarget('a', 0, 3, false), null);
});

// WCAG 2.2 AA contrast for the Forge tokens in both themes. Fails when a token change breaks a pair.
const tokens = readFileSync(new URL('../src/design-system/tokens.css', import.meta.url), 'utf8');
const [lightBlock, darkBlock] = tokens.split(':root[data-theme="dark"]');
const parse = block => Object.fromEntries([...block.matchAll(/--color-([\w-]+):\s*(#[0-9a-f]{6})/gi)].map(([, name, hex]) => [name, hex]));
const light = parse(lightBlock), dark = { ...light, ...parse(darkBlock) };
const channel = value => { const c = value / 255; return c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4; };
const luminance = hex => { const [r, g, b] = [1, 3, 5].map(i => channel(parseInt(hex.slice(i, i + 2), 16))); return 0.2126 * r + 0.7152 * g + 0.0722 * b; };
const contrast = (a, b) => { const [hi, lo] = [luminance(a), luminance(b)].sort((x, y) => y - x); return (hi + 0.05) / (lo + 0.05); };

const TEXT = 4.5, UI = 3;
const pairs = [
  ['text-primary', 'surface', TEXT], ['text-secondary', 'surface', TEXT], ['text-muted', 'surface', TEXT], ['text-muted', 'surface-subtle', TEXT], ['text-muted', 'canvas', TEXT],
  ['action-text', 'surface', TEXT], ['action-text', 'accent-surface', TEXT], ['on-action', 'action', TEXT], ['on-action', 'action-hover', TEXT], ['on-action', 'action-pressed', TEXT],
  ['success', 'success-surface', TEXT], ['caution', 'caution-surface', TEXT], ['error', 'error-surface', TEXT], ['error', 'surface', TEXT],
  ['rail-text', 'rail', TEXT], ['rail-secondary', 'rail', TEXT], ['rail-muted', 'rail', TEXT],
  // Non-text contrast: control outlines and the focus ring against every surface they sit on.
  ['control-border', 'surface', UI], ['control-border', 'surface-subtle', UI], ['control-border', 'canvas', UI],
  ['action', 'surface', UI], ['action', 'surface-subtle', UI], ['action', 'canvas', UI],
];
for (const [theme, values] of [['light', light], ['dark', dark]]) {
  test(`${theme} theme tokens meet WCAG AA contrast`, () => {
    const failures = pairs.filter(([fg, bg, need]) => contrast(values[fg], values[bg]) < need)
      .map(([fg, bg, need]) => `${fg} on ${bg}: ${contrast(values[fg], values[bg]).toFixed(2)} < ${need}`);
    assert.deepEqual(failures, []);
  });
}

test('the light primary gradient never lightens behind white label text', () => {
  const semantic = readFileSync(new URL('../src/design-system/semantic.css', import.meta.url), 'utf8');
  const rootBlock = semantic.split(':root[data-theme="dark"]')[0];
  const gradient = rootBlock.match(/--primary-gradient:\s*([^;]+);/)[1];
  assert.doesNotMatch(gradient, /white/, 'mixing white into the light action colour drops white text below 4.5:1');
});
