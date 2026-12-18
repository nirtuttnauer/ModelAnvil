import test from 'node:test';
import assert from 'node:assert/strict';
import { describeHash, draftSpec, formatSize, guessedFields, minutesRange, parseLabels, sizeChoices } from '../src/api/model-spec.ts';

test('sizes read the way people write them', () => {
  assert.equal(formatSize(135e6), '135M');
  assert.equal(formatSize(1.5e9), '1.5B');
  assert.equal(formatSize(7e9), '7B');
  assert.deepEqual(sizeChoices(300e6).map(formatSize), ['135M', '300M', '360M', '500M', '1.5B', '3B', '7B']);
  assert.equal(sizeChoices(360e6).length, 6);
});

test('labels split on commas and lines, without blanks or repeats', () => {
  assert.deepEqual(parseLabels('billing, bugs ,, other\nBilling'), ['billing', 'bugs', 'other']);
  assert.deepEqual(parseLabels(''), []);
});

test('guessed fields and time ranges', () => {
  assert.deepEqual([...guessedFields([{ field: 'device', reason: '' }, { field: 'language', reason: '' }])], ['device', 'language']);
  assert.deepEqual(minutesRange([2.2, 8.4]), { low: 2, high: 8, unit: 'minutes' });
  assert.deepEqual(minutesRange([50, 300]), { low: 1, high: 5, unit: 'hours' });
});

test('drafting posts either the words or the edited spec', async () => {
  const original = globalThis.fetch, bodies = [];
  globalThis.fetch = async (input, init) => { bodies.push([String(input), JSON.parse(init.body)]); return Response.json({ spec: {}, assumptions: [], plan: {}, compute: {} }); };
  try {
    await draftSpec('key', { description: 'Sort emails into urgent and not urgent' });
    await draftSpec('key', { spec: { name: 'x' } });
  } finally { globalThis.fetch = original; }
  assert.match(bodies[0][0], /\/api\/v1\/model-specs\/draft\/$/);
  assert.deepEqual(Object.keys(bodies[0][1]), ['description']);
  assert.deepEqual(Object.keys(bodies[1][1]), ['spec']);
});

test('a description from Overview travels to Training in the address, trimmed and encoded', () => {
  assert.equal(describeHash('  Sort tickets into billing & bugs?  '), '#training?describe=Sort%20tickets%20into%20billing%20%26%20bugs%3F');
  const query = new URLSearchParams(describeHash('מיון פניות, בעברית').split('?')[1]);
  assert.equal(query.get('describe'), 'מיון פניות, בעברית');
});
