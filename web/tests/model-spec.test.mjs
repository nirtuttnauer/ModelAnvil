import test from 'node:test';
import assert from 'node:assert/strict';
import { PREVIEW_TASKS, SPEC_TASKS, describeHash, differences, differencesKey, draftSpec, formatSize, guessedFields, minutesRange, parseLabels } from '../src/api/model-spec.ts';

test('sizes read the way people write them', () => {
  assert.equal(formatSize(135e6), '135M');
  assert.equal(formatSize(1.5e9), '1.5B');
  assert.equal(formatSize(7e9), '7B');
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

test('only unmet requests need a confirmation, and accepting them does not accept others', () => {
  const size = { code: 'model_size', status: 'different', requested: 300e6, actual: 135e6, text: '' };
  const speed = { code: 'response_time', status: 'not_measured', requested: 100, actual: null, text: '' };
  const met = { code: 'device', status: 'met', requested: 'laptop', actual: 'this_computer', text: '' };
  assert.deepEqual(differences({ comparison: [size, speed, met] }), [size]);
  assert.deepEqual(differences({ comparison: [speed, met] }), []);
  assert.equal(differencesKey({ comparison: [speed, met] }), '');
  assert.notEqual(differencesKey({ comparison: [size] }), differencesKey({ comparison: [{ ...size, actual: 1.71e9 }] }));
  assert.deepEqual(differences(null), []);
});

test('replies and extraction are the only previews', () => {
  assert.deepEqual(SPEC_TASKS.filter(task => PREVIEW_TASKS.includes(task)), ['extraction', 'chat']);
});

test('a short time never reads as the same number twice', () => {
  assert.deepEqual(minutesRange([0.1, 0.4]), { low: 1, high: 2, unit: 'minutes' });
  assert.deepEqual(minutesRange([110, 121]), { low: 2, high: 3, unit: 'hours' });
});
