import test from 'node:test';
import assert from 'node:assert/strict';
import { applyLive, colorSlot, emptyLive, fromShared, initials, people, resourceLabel, toShared } from '../src/api/live.ts';

const peer = (id, user, name, page = 'datasets') => ({ id, user, name, role: 'viewer', page, title: 'Datasets', cursor: null, focus: null });

test('the room state follows joins, moves, focus, page changes and leaves', () => {
  let state = applyLive(emptyLive, { t: 'welcome', you: peer('c1', 'u1', 'Olga'), peers: [peer('c2', 'u2', 'Vera')] }, 1);
  assert.equal(state.you.name, 'Olga');
  state = applyLive(state, { t: 'join', peer: peer('c3', 'u3', 'Eli', 'models') }, 2);
  state = applyLive(state, { t: 'cursor', id: 'c2', page: 'datasets', x: 0.5, y: 120 }, 3);
  assert.deepEqual(state.peers.c2.cursor, { x: 0.5, y: 120 });
  assert.equal(state.peers.c2.seen, 3);
  state = applyLive(state, { t: 'focus', id: 'c2', page: 'datasets', field: '#dataset-name' });
  assert.equal(state.peers.c2.focus, '#dataset-name');
  state = applyLive(state, { t: 'state', id: 'c2', page: 'training', title: 'Training' });
  assert.deepEqual([state.peers.c2.page, state.peers.c2.cursor, state.peers.c2.focus], ['training', null, null]);
  state = applyLive(state, { t: 'cursor', id: 'c2', page: 'training', x: null, y: null });
  assert.equal(state.peers.c2.cursor, null);
  const unchanged = applyLive(state, { t: 'cursor', id: 'nobody', page: 'x', x: 0, y: 0 });
  assert.equal(unchanged, state);
  state = applyLive(state, { t: 'leave', id: 'c3' });
  assert.deepEqual(Object.keys(state.peers), ['c2']);
});

test('a teammate with two tabs shows once, and your own other tabs are not listed', () => {
  const state = applyLive(emptyLive, { t: 'welcome', you: peer('c1', 'u1', 'Olga'),
    peers: [peer('c2', 'u2', 'Vera'), peer('c3', 'u2', 'Vera', 'models'), peer('c4', 'u1', 'Olga'), peer('c5', 'u3', 'Ann')] });
  assert.deepEqual(people(state).map(p => p.name), ['Ann', 'Vera']);
});

test('colours are stable per person and names become initials', () => {
  assert.equal(colorSlot('user-1'), colorSlot('user-1'));
  assert.ok(colorSlot('user-1') >= 0 && colorSlot('user-1') < 8);
  assert.ok(new Set(['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j'].map(colorSlot)).size > 3);
  assert.equal(initials('Vera Levi'), 'VL');
  assert.equal(initials('olga'), 'OL');
  assert.equal(initials('dana.cohen'), 'DC');
  assert.equal(initials(''), '?');
  assert.equal(resourceLabel('data-sources'), 'data sources');
});

test('pointer positions agree between screens of different widths and directions', () => {
  const wide = { left: 100, right: 1100, top: -300, width: 1000 };
  const shared = toShared(600, 100, wide, false);
  assert.deepEqual(shared, { x: 0.5, y: 400 });
  assert.deepEqual(fromShared(shared, 500), { inlineStart: 250, top: 400 });
  // In a right-to-left screen, x is measured from the right edge.
  assert.deepEqual(toShared(1000, 0, wide, true), { x: 0.1, y: 300 });
  assert.equal(toShared(50, 100, wide, false), null);
  assert.equal(toShared(600, -400, wide, false), null);
});
