import assert from 'node:assert/strict';
import test from 'node:test';
import { describeActor } from '../src/api/audit.ts';

const dana = { id: 'p1', name: 'Dana' };
const actor = (values) => ({ recorded: true, type: 'person', name: '', person: null, reason: '', ...values });

test('the history names the person, the key and its creator, the agent, the worker or the reason', () => {
  assert.deepEqual(describeActor(actor({ person: dana })), { who: 'Dana', how: '' });
  assert.deepEqual(describeActor(actor({ type: 'key', name: 'Night script', person: dana })), { who: 'Night script', how: 'API key created by Dana' });
  assert.deepEqual(describeActor(actor({ type: 'agent', name: 'Desk', person: dana })), { who: 'Desk', how: 'Agent connected by Dana' });
  assert.deepEqual(describeActor(actor({ type: 'worker', name: 'Garage' })), { who: 'Garage', how: 'Worker' });
  assert.deepEqual(describeActor(actor({ type: 'system', reason: 'Daily clean-up' })), { who: 'ModelAnvil', how: 'Daily clean-up' });
});

test('an old event says not recorded and a missing name is never guessed', () => {
  assert.equal(describeActor(actor({ recorded: false, type: null })).who, 'Not recorded');
  assert.equal(describeActor(undefined).who, 'Not recorded');
  assert.equal(describeActor(actor({ person: { id: 'p2', name: '' } })).who, 'A person without a name');
  assert.equal(describeActor(actor({ person: { id: 'p2', name: '', email: 'a@example.invalid' } })).who, 'a@example.invalid');
  assert.deepEqual(describeActor(actor({ type: 'key' })), { who: 'A key that was removed', how: 'API key' });
});
