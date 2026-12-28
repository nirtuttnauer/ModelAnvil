import test from 'node:test';
import assert from 'node:assert/strict';
import { modelHash, modelStates, parseModelRoute, startingVersion } from '../src/api/built-models.ts';
import { buildHash, movedBuildLink } from '../src/api/model-builds.ts';

const ID = '01a2becb-4e5c-758c-b8cf-18be97090661';
const version = (number, status, live = false) => ({ version: number, status, live });

test('the address keeps the model and the version', () => {
  assert.deepEqual(parseModelRoute(modelHash(ID, 2)), { model: ID, version: 2 });
  assert.deepEqual(parseModelRoute(modelHash(ID)), { model: ID, version: null });
  assert.deepEqual(parseModelRoute(`#model/${ID}?version=x`), { model: ID, version: null });
  assert.deepEqual(parseModelRoute(buildHash(ID)), { build: ID });
  for (const bad of ['#models', '#model', '#model/../secrets', `#model/${ID}/more`, '#model?build=nope']) assert.equal(parseModelRoute(bad), null, bad);
});

test('links to a build from before the model page lead to it', () => {
  assert.equal(movedBuildLink(`#training?build=${ID}`), buildHash(ID));
  assert.equal(movedBuildLink(`#overview?build=${ID}`), buildHash(ID));
  for (const other of ['#training', `#training?run=${ID}`, `#model?build=${ID}`]) assert.equal(movedBuildLink(other), null, other);
});

test('a page without a version opens the one a person most likely came for', () => {
  const pick = (...versions) => startingVersion({ versions })?.version ?? null;
  assert.equal(pick(version(3, 'waiting'), version(2, 'completed', true)), 3);
  assert.equal(pick(version(3, 'failed'), version(2, 'completed'), version(1, 'completed', true)), 1);
  assert.equal(pick(version(2, 'failed'), version(1, 'completed')), 1);
  assert.equal(pick(version(1, 'failed')), 1);
  assert.equal(pick(), null);
});

test('a live model stays live next to any newer version', () => {
  const live = { version: 1 }, current = version(1, 'completed');
  const states = (latest, extra = {}) => modelStates({ live: null, current: null, latest, ...extra });
  assert.deepEqual(states(version(2, 'failed'), { live, current }), ['live']);
  assert.deepEqual(states(version(2, 'waiting'), { live, current }), ['live', 'waiting']);
  assert.deepEqual(states(version(2, 'running'), { current }), ['building']);
  assert.deepEqual(states(version(2, 'failed'), { current }), ['ready']);
  assert.deepEqual(states(version(1, 'failed')), ['stopped']);
  assert.deepEqual(states(version(1, 'cancelled')), ['cancelled']);
});
