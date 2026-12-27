import test from 'node:test';
import assert from 'node:assert/strict';
import { filterConversations, orderConversations, readFavorites, toggleFavorite } from '../src/api/saved-conversations.ts';

const rows = [
  { conversation_id: 'c1', title: 'Pricing page review' },
  { conversation_id: 'c2', title: 'billing triage' },
  { conversation_id: 'c3', title: 'Empty states' },
];

test('saved conversations filter by title and keep recent order by default', () => {
  assert.deepEqual(filterConversations(rows, '').map(r => r.conversation_id), ['c1', 'c2', 'c3']);
  assert.deepEqual(filterConversations(rows, '  BILLING ').map(r => r.conversation_id), ['c2']);
  assert.deepEqual(filterConversations(rows, 'missing'), []);
  // The input list is not mutated.
  assert.deepEqual(rows.map(r => r.conversation_id), ['c1', 'c2', 'c3']);
});

test('saved conversations can be ordered by title, case-insensitively', () => {
  assert.deepEqual(filterConversations(rows, '', 'title').map(r => r.title), ['billing triage', 'Empty states', 'Pricing page review']);
  assert.deepEqual(filterConversations(rows, 'e', 'title').map(r => r.conversation_id), ['c2', 'c3', 'c1']);
});

test('favorites are remembered and ordered first without losing the rest', () => {
  const rows = [
    { conversation_id: 'c1', title: 'Pricing page review' },
    { conversation_id: 'c2', title: 'billing triage' },
    { conversation_id: 'c3', title: 'Empty states' },
  ];
  let value = null;
  const store = { getItem: () => value, setItem: (_key, next) => { value = next; } };
  assert.deepEqual([...readFavorites(store)], []);
  assert.deepEqual([...toggleFavorite(store, 'c2')], ['c2']);
  assert.deepEqual(orderConversations(rows, readFavorites(store)).map(r => r.conversation_id), ['c2', 'c1', 'c3']);
  assert.deepEqual([...toggleFavorite(store, 'c2')], []);
  assert.deepEqual(orderConversations(rows, readFavorites(store)).map(r => r.conversation_id), ['c1', 'c2', 'c3']);
  value = '{broken';
  assert.deepEqual([...readFavorites(store)], []);
});

test('saved conversations also match what was said in them', () => {
  const rows = [
    { conversation_id: 'c1', title: 'Pricing page review', messages: [{ content: 'Use a 4px grid.' }] },
    { conversation_id: 'c2', title: 'billing triage', messages: [{ content: 'Check the invoice total.' }] },
  ];
  assert.deepEqual(filterConversations(rows, 'invoice').map(r => r.conversation_id), ['c2']);
  assert.deepEqual(filterConversations(rows, 'PRICING').map(r => r.conversation_id), ['c1']);
  assert.deepEqual(filterConversations(rows, 'zzz'), []);
});
