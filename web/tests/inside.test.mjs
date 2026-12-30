import test from 'node:test';
import assert from 'node:assert/strict';
import { arrange, average, distances, downhill, hardest, linkedTo, logScale, mergeRows, outcome, placed, project, resample, smooth, thin } from '../src/api/inside.ts';

const look = (extra = {}) => ({ kind: 'look', step: 4, n: 3, far: 2, z: [9, 9, 9, 3, 2, 1.5, 9, 9, 9], err: Array(9).fill(.1), here: 2, own_here: 2.2,
  own: [3, 2.2, 1.2], heights: 'held_out', done: true, ...extra });

test('a row that arrives again replaces the first one, and steps stay in order', () => {
  const rows = mergeRows([look({ done: false }), { kind: 'start', step: 0 }], [look({ step: 2 }), look()]);
  assert.deepEqual(rows.map(row => [row.kind, row.step, row.done]), [['start', 0, undefined], ['look', 2, true], ['look', 4, true]]);
  assert.equal(mergeRows(rows, []), rows);
  const inside = arrange(rows);
  assert.deepEqual([inside.looks.length, inside.start.step, inside.trend], [2, 0, null]);
});

test('the way down the gradient is the middle row, with the model in its middle', () => {
  assert.deepEqual(distances(look()), [-2, 0, 2]);
  assert.deepEqual(downhill(look()).map(point => point.y), [3, 2, 1.5]);
});

test('a gain on new examples has to be bigger than chance', () => {
  assert.equal(outcome(look()).code, 'both');
  assert.equal(outcome(look({ err: Array(9).fill(.4) })).code, 'own');
  assert.equal(outcome(look({ err: Array(9).fill(null) })).code, 'own');
  assert.equal(outcome(look({ own: [3, 2.2, 2.4] })).code, 'nothing');
  assert.equal(outcome(look({ heights: 'trained' })).code, 'one_group');
  assert.equal(outcome(look({ z: [null, null, null, null, 2, null, null, null, null], err: Array(9).fill(null) })).other, 0);
});

test('rounded ground keeps every measured height and leaves unmeasured places open', () => {
  const z = [4, 1, 5, 2, 0, 3, 6, 2, 7], fine = smooth(z, 3, 4);
  assert.equal(fine.n, 9);
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) assert.ok(Math.abs(fine.z[i * 4 * 9 + j * 4] - z[i * 3 + j]) < 1e-9);
  const flat = smooth([0, 1, 2, 1, 2, 3, 2, 3, 4], 3, 2);
  assert.ok(Math.abs(flat.z[1] - .5) < 1e-9);
  const open = smooth([null, null, null, null, 0, 3, null, 2, 7], 3, 2);
  assert.equal(open.z[0], null);
  assert.equal(open.z[3 * 5 + 3] != null, true);
});

test('sheets of different sizes can be compared point by point', () => {
  const wide = resample([0, 1, 1, 2], 2, 3);
  assert.deepEqual(wide, [0, .5, 1, .5, 1, 1.5, 1, 1.5, 2]);
  assert.equal(resample([null, 1, 1, 2], 2, 3)[4], null);
});

test('from above the picture is flat, and equal steps of color are equal factors', () => {
  const above = { yaw: 0, tilt: Math.PI / 2 };
  assert.ok(Math.abs(project(.5, .25, 0, above).y - project(.5, .25, 1, above).y) < 1e-9);
  const scale = logScale([.01, null, 0, .1, 1]);
  assert.deepEqual([scale.at(.01), scale.at(1), scale.at(null), scale.at(0)], [0, 1, null, null]);
  assert.ok(Math.abs(scale.at(.1) - .5) < 1e-9);
  assert.deepEqual([logScale([]).low, logScale([3]).at(3)], [0, .5]);
});

test('thinned rows keep the first and the newest', () => {
  const rows = Array.from({ length: 500 }, (_, k) => k), few = thin(rows, 60);
  assert.deepEqual([few.length, few[0], few.at(-1), new Set(few).size], [60, 0, 499, 60]);
});

test('a map fits its picture without being stretched, and names what is hardest', () => {
  const map = { x: [0, 4, 4], y: [0, 0, 1], links: [[0, 1], [1, 2]], wrong: [0, .5, .5], error: [1, 1, 2] };
  const spots = placed(map, 220, 120, 10);
  assert.deepEqual(spots, [{ x: 10, y: 35 }, { x: 210, y: 35 }, { x: 210, y: 85 }]);
  assert.ok(placed({ x: [3, 3], y: [1, 1] }, 100, 100, 10).every(p => p.x === 50 && p.y === 50));
  assert.deepEqual(hardest(map, 5), [2, 1]);
  assert.deepEqual(linkedTo(map, 1), [0, 2]);
  assert.equal(average([]), 0);
});
