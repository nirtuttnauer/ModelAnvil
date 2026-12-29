import { expect, openPage, test, type Page } from './fixtures';

/**
 * Tool runs need the pinned Qwen3 CPU tool model and a worker, which CI does not
 * have. This stubs the tool-run API in the browser with a small state machine that
 * behaves like the worker: it pauses before each call until the owner answers.
 * The backend side of approvals is covered by modelanvil/runners/test_tool_approvals.py.
 */
const TARGET = 'mcp-calculator';
const RUN = 'run-1';

type Call = { id: string; name: string; arguments: Record<string, unknown>; kind: 'mcp' | 'python'; target: string | null };

async function stubToolRuns(page: Page) {
  const state = {
    submitted: null as Record<string, unknown> | null,
    answers: [] as { call_id: string; decision: string }[],
    rules: [] as { id: number; binding: string; tool_name: string; created_at: string }[],
    pending: [
      { id: 'call-1', name: 'add', arguments: { a: 17, b: 25 }, kind: 'mcp', target: TARGET },
      { id: 'call-2', name: 'add', arguments: { a: 42, b: 1 }, kind: 'mcp', target: TARGET },
    ] as Call[],
  };
  const run = () => {
    const done = !state.pending.length;
    return {
      request_id: RUN, job_id: 'job-1', status: done ? 'completed' : 'running', attempt_count: 1, approval: 'ask',
      awaiting_approval: state.pending[0] ?? null, can_approve: true,
      answer: done ? (state.answers.some(a => a.decision === 'deny') ? 'I could not check the second sum because you declined it.' : '17 plus 25 is 42.') : undefined,
      trace: state.answers.map(a => ({ kind: a.decision === 'deny' ? 'tool_denied' : 'tool_result', id: a.call_id, name: 'add' })),
    };
  };
  await page.route('**/api/v1/tools/', route => route.fulfill({ json: {
    models: [{ id: 'qwen3-tools', name: 'Qwen3 tools (CPU)' }],
    installed_mcp_targets: [{ id: TARGET, name: 'Calculator', kind: 'mcp', available: true, allowed_tools: ['add'] }],
    mcp_targets: [TARGET], code_execution: false, sandbox: { available: false, reason: 'Sandbox not installed.' },
  } }));
  await page.route('**/api/v1/worker-pools/**', route => route.fulfill({ json: { results: [{ id: 7, name: 'CPU tools' }], next: null } }));
  await page.route('**/api/v1/budget-policies/**', route => route.fulfill({ json: { results: [
    { policy_id: 'p-1', name: 'Tool tokens', unit: 'generated_tokens', enabled: true, currency: '' }], next: null } }));
  await page.route('**/api/v1/tools/approval-rules/**', async route => {
    const match = /approval-rules\/(\d+)\/delete\/$/.exec(route.request().url());
    if (match) { state.rules = state.rules.filter(r => r.id !== Number(match[1])); return route.fulfill({ status: 204, body: '' }); }
    return route.fulfill({ json: state.rules });
  });
  await page.route('**/api/v1/tools/jobs/**', async route => {
    const request = route.request(), url = new URL(request.url());
    if (url.pathname.endsWith('/tools/jobs/')) {
      if (request.method() === 'POST') { state.submitted = request.postDataJSON(); return route.fulfill({ status: 201, json: run() }); }
      return route.fulfill({ json: state.submitted ? [run()] : [] });
    }
    if (url.pathname.endsWith('/approval/')) {
      const body = request.postDataJSON() as { call_id: string; decision: string };
      if (body.call_id !== state.pending[0]?.id) return route.fulfill({ status: 409, json: { detail: 'This call is no longer waiting.' } });
      state.answers.push(body); state.pending.shift();
      if (body.decision === 'always') state.rules.push({ id: 1, binding: TARGET, tool_name: 'add', created_at: new Date().toISOString() });
      return route.fulfill({ json: { decision: body.decision } });
    }
    return route.fulfill({ json: run() });
  });
  return state;
}

test.describe('tool-call approvals', () => {
  test('ask before each call: always approve one tool, deny the next, then ask again', async ({ devPage: page }) => {
    const state = await stubToolRuns(page);
    await openPage(page, 'chat', 'Playground');
    await page.getByRole('radio', { name: 'Tools' }).or(page.getByRole('button', { name: 'Tools', exact: true })).first().click();

    const tools = page.locator('.tools-chat');
    await tools.getByText('Technical details').click();
    await tools.getByLabel('Worker pool').selectOption({ label: 'CPU tools' });
    await tools.getByLabel('Generated-token quota').selectOption({ label: 'Tool tokens' });
    await tools.getByLabel(/^Calculator · add/).check();
    await expect(tools.getByLabel('Ask me before each tool call')).toBeChecked();
    await tools.getByRole('button', { name: 'Ask with tools' }).click();
    await expect.poll(() => state.submitted?.approval).toBe('ask');
    expect(state.submitted).toMatchObject({ model: 'qwen3-tools', targets: [TARGET], pool: 7, budget_policy: 'p-1' });

    const prompt = page.getByRole('alert', { name: 'Tool call waiting for approval' });
    await expect(prompt.getByText('Call add on Calculator?')).toBeVisible();
    await expect(prompt.getByText('17')).toBeVisible();
    await prompt.getByRole('button', { name: 'Always approve add' }).click();
    await expect.poll(() => state.answers).toEqual([{ call_id: 'call-1', decision: 'always' }]);
    await expect(tools.getByText('Always approved tools (1)')).toBeVisible();

    // The second call waits again; deny it and the model answers without it.
    await expect(prompt.getByText('Call add on Calculator?')).toBeVisible();
    await prompt.getByRole('button', { name: 'Deny' }).click();
    await expect.poll(() => state.answers.at(-1)).toEqual({ call_id: 'call-2', decision: 'deny' });
    await expect(page.getByRole('region', { name: 'Answer with tools' }).getByText('you declined it')).toBeVisible();
    await expect(prompt).toBeHidden();

    // "Ask again" removes the standing rule.
    await tools.getByText('Always approved tools (1)').click();
    await expect(tools.getByText('add · Calculator')).toBeVisible();
    await tools.getByRole('button', { name: 'Ask again' }).click();
    await expect(tools.getByText(/Always approved tools/)).toHaveCount(0);
  });

  test('turning approvals off submits an automatic run', async ({ devPage: page }) => {
    const state = await stubToolRuns(page);
    state.pending = [];
    await openPage(page, 'chat', 'Playground');
    await page.getByRole('radio', { name: 'Tools' }).or(page.getByRole('button', { name: 'Tools', exact: true })).first().click();
    const tools = page.locator('.tools-chat');
    await tools.getByText('Technical details').click();
    await tools.getByLabel('Worker pool').selectOption({ label: 'CPU tools' });
    await tools.getByLabel('Generated-token quota').selectOption({ label: 'Tool tokens' });
    await tools.getByLabel(/^Calculator · add/).check();
    await tools.getByLabel('Ask me before each tool call').uncheck();
    await tools.getByRole('button', { name: 'Ask with tools' }).click();
    await expect.poll(() => state.submitted?.approval).toBe('auto');
    await expect(page.getByRole('region', { name: 'Answer with tools' }).getByText('17 plus 25 is 42.')).toBeVisible();
    await expect(page.getByRole('alert', { name: 'Tool call waiting for approval' })).toHaveCount(0);
  });
});
