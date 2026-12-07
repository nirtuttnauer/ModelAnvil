import test from 'node:test';
import assert from 'node:assert/strict';
import { AGENT_CLIENTS, agentRequestFromHash, relativeTime, scopeLabel } from '../src/api/agent-access.ts';

test('the sign-in request id is read only from the authorize-agent route', () => {
  const id = 'a'.repeat(43);
  assert.equal(agentRequestFromHash(`#authorize-agent?request=${id}`), id);
  assert.equal(agentRequestFromHash(`#training?request=${id}`), null);
  assert.equal(agentRequestFromHash('#authorize-agent?request=short'), null);
  assert.equal(agentRequestFromHash('#authorize-agent?request=<script>alert(1)</script>xxxxxxxxxxxxxxx'), null);
});

test('every setup snippet contains the server address', () => {
  const url = 'https://anvil.example/mcp';
  for (const client of AGENT_CLIENTS) assert.ok(client.snippet(url).includes(url), client.id);
  assert.deepEqual(JSON.parse(AGENT_CLIENTS.find(c => c.id === 'json').snippet(url)), { mcpServers: { modelanvil: { type: 'http', url } } });
});

test('last use reads as a short relative time', () => {
  const now = Date.parse('2026-12-07T12:00:00Z');
  assert.equal(relativeTime(null, now), 'Never used');
  assert.equal(relativeTime('2026-12-07T11:59:30Z', now), 'Just now');
  assert.equal(relativeTime('2026-12-07T11:55:00Z', now), '5 min ago');
  assert.equal(relativeTime('2026-12-07T09:00:00Z', now), '3 h ago');
  assert.equal(relativeTime('2026-12-05T12:00:00Z', now), '2 d ago');
});

test('scope labels fall back to the raw name', () => {
  const scopes = [{ name: 'training:write', label: 'Train models', description: '', requested: true, allowed: true, role: 'engineer' }];
  assert.equal(scopeLabel('training:write', scopes), 'Train models');
  assert.equal(scopeLabel('other:write', scopes), 'other:write');
});
