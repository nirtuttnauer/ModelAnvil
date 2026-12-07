import test from 'node:test';
import assert from 'node:assert/strict';
import { addVersion, allVersions, chooseVersion, readBranches, variantsAt, MAX_BRANCHES } from '../src/api/chat-branches.ts';

const u = content => ({ role: 'user', content });
const a = content => ({ role: 'assistant', content });

test('editing a message keeps the old version and makes the new one active', () => {
  const first = { messages: [u('hi'), a('hello'), u('weather?'), a('sunny')], branches: [], slot: 0 };
  const edited = addVersion(first, [u('hi'), a('hello'), u('weather in Paris?')]);
  assert.equal(edited.slot, 1);
  assert.deepEqual(edited.branches, [first.messages]);
  const variants = variantsAt(edited, 2);
  assert.deepEqual(variants, { count: 2, position: 1, targets: [0, 1] });
  assert.equal(variantsAt(edited, 0).count, 1);
});

test('switching versions keeps a stable order', () => {
  let state = { messages: [u('one')], branches: [], slot: 0 };
  state = addVersion(state, [u('two')]);
  state = addVersion(state, [u('three')]);
  assert.deepEqual(allVersions(state).map(v => v[0].content), ['one', 'two', 'three']);
  state = chooseVersion(state, 0);
  assert.equal(state.messages[0].content, 'one');
  assert.deepEqual(allVersions(state).map(v => v[0].content), ['one', 'two', 'three']);
  assert.equal(variantsAt(state, 0).position, 0);
});

test('a continued conversation still offers its sibling versions', () => {
  let state = addVersion({ messages: [u('q'), a('first answer')], branches: [], slot: 0 }, [u('q'), a('second answer')]);
  state = { ...state, messages: [...state.messages, u('follow up'), a('more')] };
  const variants = variantsAt(state, 1);
  assert.equal(variants.count, 2); assert.equal(variants.position, 1);
  assert.equal(chooseVersion(state, variants.targets[0]).messages[1].content, 'first answer');
});

test('versions are capped and duplicates are not kept twice', () => {
  let state = { messages: [u('0')], branches: [], slot: 0 };
  for (let i = 1; i <= MAX_BRANCHES + 3; i++) state = addVersion(state, [u(String(i))]);
  assert.equal(state.branches.length, MAX_BRANCHES);
  const again = addVersion(state, state.branches[0]);
  assert.equal(allVersions(again).length, MAX_BRANCHES + 1);
});

test('saved configuration is read defensively', () => {
  assert.deepEqual(readBranches(undefined), { branches: [], slot: 0 });
  assert.deepEqual(readBranches({ branches: [[u('x')], 'bad'], branch_slot: 9 }), { branches: [[u('x')]], slot: 1 });
});
