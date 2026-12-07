import test from 'node:test';
import assert from 'node:assert/strict';
import { answerToolCall, describeCall, loadApprovalRules, removeApprovalRule, ruleLabel } from '../src/api/tool-approvals.ts';

async function capture(run, reply = () => Response.json({ decision: 'approve' })) {
  const original = globalThis.fetch, calls = [];
  globalThis.fetch = async (input, init = {}) => { calls.push({ url: String(input), method: init.method || 'GET', body: init.body }); return reply(); };
  try { await run(); } finally { globalThis.fetch = original; }
  return calls;
}

test('answers post the exact call and decision for the waiting run', async () => {
  const calls = await capture(() => answerToolCall('key', 'run-1', 'call_0_0', 'always'));
  assert.deepEqual(calls, [{ url: '/api/v1/tools/jobs/run-1/approval/', method: 'POST', body: JSON.stringify({ call_id: 'call_0_0', decision: 'always' }) }]);
});

test('standing rules can be listed and removed', async () => {
  const listed = await capture(() => loadApprovalRules('key'), () => Response.json([]));
  assert.equal(listed[0].url, '/api/v1/tools/approval-rules/');
  const removed = await capture(() => removeApprovalRule('key', 7), () => new Response(null, { status: 204 }));
  assert.deepEqual(removed.map(c => [c.url, c.method]), [['/api/v1/tools/approval-rules/7/delete/', 'POST']]);
});

test('prompts and rule labels read plainly', () => {
  assert.equal(describeCall({ id: 'c', name: 'python', arguments: {}, kind: 'python', target: null }), 'Run Python code in the offline sandbox');
  assert.equal(describeCall({ id: 'c', name: 'search', arguments: {}, kind: 'mcp', target: 't' }, 'Docs'), 'Call search on Docs');
  assert.equal(describeCall({ id: 'c', name: 'search', arguments: {}, kind: 'mcp', target: 't' }), 'Call search');
  assert.equal(ruleLabel({ id: 1, binding: 'python', tool_name: 'python', created_at: '' }, {}), 'Isolated Python');
  assert.equal(ruleLabel({ id: 2, binding: 't', tool_name: 'search', created_at: '' }, { t: 'Docs' }), 'search · Docs');
  assert.equal(ruleLabel({ id: 3, binding: 'gone', tool_name: 'search', created_at: '' }, {}), 'search · removed MCP target');
});
