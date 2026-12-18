import test from 'node:test';
import assert from 'node:assert/strict';
import { ratingKey, readRatings, setRating } from '../src/api/message-ratings.ts';

function storage(initial = null) {
  let value = initial;
  return { getItem: () => value, setItem: (_key, next) => { value = next; } };
}

test('ratings round-trip per reply and can be cleared', () => {
  const store = storage();
  assert.deepEqual(readRatings(store), {});
  setRating(store, ratingKey('conv-1', 3), 'up');
  assert.deepEqual(readRatings(store), { 'conv-1:3': 'up' });
  setRating(store, ratingKey('conv-1', 3), 'down');
  assert.deepEqual(readRatings(store), { 'conv-1:3': 'down' });
  setRating(store, ratingKey('conv-1', 3), null);
  assert.deepEqual(readRatings(store), {});
  assert.equal(ratingKey('', 0), 'new:0');
});

test('malformed stored ratings are ignored', () => {
  assert.deepEqual(readRatings(storage('not json')), {});
  assert.deepEqual(readRatings(storage('["up"]')), {});
  assert.deepEqual(readRatings(storage('{"a":"up","b":"sideways","c":2}')), { a: 'up' });
});
