import assert from 'node:assert/strict';
import test from 'node:test';
import { answerWords, batches, boxFrom, clock, emptyAnswer, moveBox, pieces, ready, roomInHash, startingAnswer, splitLabels, trimmed } from '../src/api/labeling.ts';

test('text splits at the edges of its marks, and an emoji is one character', () => {
  const first = { start: 0, end: 4, label: 'a' }, second = { start: 3, end: 6, label: 'b' };
  const found = pieces('Hi 😀 Dana', [first, second]);
  assert.deepEqual(found.map(piece => piece.text), ['Hi ', '😀', ' D', 'ana']);
  assert.deepEqual(found.map(piece => piece.marks), [[first], [first, second], [second], []]);
  assert.equal(pieces('', []).length, 0);
});

test('a chosen stretch loses the spaces around it, and spaces alone are nothing', () => {
  assert.deepEqual(trimmed('a red car ', 1, 10), { start: 2, end: 9 });
  assert.equal(trimmed('a   b', 1, 4), null);
});

test('a box stays inside the picture whichever corner it starts from', () => {
  assert.deepEqual(boxFrom(0.75, 0.5, 0.25, -1), { x: 0.25, y: 0, w: 0.5, h: 0.5 });
  assert.deepEqual(moveBox({ x: 0.5, y: 0.5, w: 0.25, h: 0.25 }, 1, -1), { x: 0.75, y: 0, w: 0.25, h: 0.25 });
});

test('files go in requests of at most twenty, and a large one goes alone', () => {
  const file = size => ({ size });
  assert.deepEqual(batches(Array.from({ length: 45 }, () => file(1))).map(part => part.length), [20, 20, 5]);
  assert.deepEqual(batches([file(1), file(60e6), file(1)]).map(part => part.length), [1, 1, 1]);
});

test('an address opens a room at an item, and anything else opens the list', () => {
  const room = '90000000-0000-4000-8000-000000000001';
  assert.deepEqual(roomInHash(`#label/${room}/12`), { room, number: 12 });
  assert.deepEqual(roomInHash(`#label/${room}`), { room, number: 0 });
  assert.deepEqual(roomInHash('#label/../../x'), { room: '', number: 0 });
  assert.deepEqual(roomInHash(`#datasets/${room}`), { room: '', number: 0 });
});

test('labels can be pasted as a list, once each', () => {
  assert.deepEqual(splitLabels('Car, House;Car\n Person '), ['Car', 'House', 'Person']);
});

test('nothing to mark is an answer, nothing chosen or written is not', () => {
  assert.equal(ready(emptyAnswer('mark')), true);
  assert.equal(ready(emptyAnswer('choose')), false);
  assert.equal(ready({ text: '  ' }), false);
  assert.equal(ready({ unsure: true }), true);
});

test('a suggested label is never chosen for anybody, while suggested marks are there to correct', () => {
  const marks = { marks: [{ start: 0, end: 2, label: 'a' }] }, one = { labels: ['a'] };
  assert.deepEqual(startingAnswer({ tool: 'choose', several: false }, { suggestion: { value: one } }), { labels: [] });
  assert.deepEqual(startingAnswer({ tool: 'choose', several: true }, { suggestion: { value: one } }), one);
  assert.deepEqual(startingAnswer({ tool: 'mark', several: false }, { suggestion: { value: marks } }), marks);
  assert.deepEqual(startingAnswer({ tool: 'mark', several: false }, { mine: { marks: [] }, suggestion: { value: marks } }), { marks: [] });
});

test('a moment is read as minutes and seconds', () => {
  assert.equal(clock(1.5), '0:01.5');
  assert.equal(clock(61), '1:01.0');
});

test('an answer has plain words for a check message', () => {
  assert.equal(answerWords({ labels: ['bill', 'bug'] }), 'bill, bug');
  assert.equal(answerWords({ text: 'Two  words' }), 'Two  words');
  assert.equal(answerWords({ marks: [{ start: 0, end: 1, label: 'name' }] }), 'name');
  assert.equal(answerWords({ unsure: true }), '');
});
