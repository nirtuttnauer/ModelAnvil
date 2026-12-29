import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { en } from '../src/i18n/messages/en.ts';

const page = readFileSync(new URL('../../docs/product/newcomer-sessions.md', import.meta.url), 'utf8');
const tasks = page.split('<!-- tasks:start -->')[1].split('<!-- tasks:end -->')[0].replace(/\s+/g, ' ').toLowerCase();

test('the tasks for newcomers never say what a button, link or page is called', () => {
  // Every short text of two to six words on the screens: buttons, links, tabs, headings and page names.
  const names = [...new Set(Object.values(en))].filter(text => !text.includes('{') && /^\S+( \S+){1,5}$/.test(text) && !/[.:?]$/.test(text));
  assert.ok(names.length > 1000);
  const named = names.map(text => text.toLowerCase()).filter(text => new RegExp(`(^|[^a-z])${text.replace(/[^\w\s]/g, '\\$&')}($|[^a-z])`).test(tasks));
  assert.deepEqual(named, []);
  for (const place of ['playground', 'inbox', 'blind test', 'get started', 'click', 'press', 'button', 'menu']) assert.ok(!tasks.includes(place), place);
  assert.equal((tasks.match(/### task/g) ?? []).length, 4);
});
