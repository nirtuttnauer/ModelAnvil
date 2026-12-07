import { useEffect, useRef, useState, type FormEvent } from 'react';
import { apiPage, apiRequest, authHeaders, errorMessage, getActiveProjectId } from '../api/client';
import { statusLabel } from '../api/status';
import { Button, Checkbox, Disclosure, MultilineControl, Notice, Section, Select, StatusBadge, TextControl } from '../components/ui';
import { Feedback } from '../components/Feedback';
import { DataInspector } from '../components/DataInspector';
import { ChatResponseContent } from '../components/MarkdownResponse';
import { answerToolCall, describeCall, loadApprovalRules, removeApprovalRule, ruleLabel, type ApprovalDecision, type ApprovalRule, type AwaitingApproval } from '../api/tool-approvals';
import './tools-chat.css';

type Target = { id: string; name: string; kind: string; available: boolean; allowed_tools: string[]; endpoint?: string; reason?: string };
type Catalog = { models: { id: string; name: string }[]; installed_mcp_targets: Target[]; mcp_targets: string[]; code_execution: boolean; sandbox: { available: boolean; reason?: string }; plugin_tools?: { plugin: string; plugin_name: string; name: string; description: string }[] };
type Trace = { kind: string; id?: string; name?: string; content?: string; reason?: string; successful?: boolean; [key: string]: unknown };
type Run = { request_id: string; job_id: string; status: string; error?: string; answer?: string; desired_action?: string; attempt_count?: number; trace?: Trace[]; usage?: unknown; trace_artifact?: unknown; approval?: 'ask' | 'auto'; awaiting_approval?: AwaitingApproval | null; can_approve?: boolean };

export function ToolsChat({ token, refreshKey = 0 }: { token: string; refreshKey?: number }) {
  const [catalog, setCatalog] = useState<Catalog | null>(null), [model, setModel] = useState('');
  const [targets, setTargets] = useState<string[]>([]), [code, setCode] = useState(false), [pluginTools, setPluginTools] = useState<string[]>([]), [schemas, setSchemas] = useState<unknown>(null);
  const [pools, setPools] = useState<{ id: number; name: string }[]>([]), [pool, setPool] = useState('');
  const [policies, setPolicies] = useState<{ policy_id: string; name: string }[]>([]), [budget, setBudget] = useState('');
  const [prompt, setPrompt] = useState('Use add to calculate 17 plus 25, then explain the result.'), [maximum, setMaximum] = useState(128);
  const [runs, setRuns] = useState<Run[]>([]), [selected, setSelected] = useState(''), [run, setRun] = useState<Run | null>(null);
  const [busy, setBusy] = useState(false), [error, setError] = useState('');
  const [ask, setAsk] = useState(true), [rules, setRules] = useState<ApprovalRule[]>([]), [answering, setAnswering] = useState('');
  const pending = useRef(false);
  useEffect(() => {
    const c = new AbortController();
    void Promise.all([apiRequest<Catalog>('/api/v1/tools/', token, { signal: c.signal }),
      apiPage<{ id: number; name: string }>('/api/v1/worker-pools/', token, c.signal),
      apiPage<{ policy_id: string; name: string; unit: string; enabled: boolean; currency: string }>('/api/v1/budget-policies/', token, c.signal),
    ]).then(([value, workers, quotas]) => {
      if (c.signal.aborted) return;
      setCatalog(value); setModel(value.models[0]?.id || ''); setPools(workers.results);
      setPolicies(quotas.results.filter(p => p.enabled && p.unit === 'generated_tokens' && !p.currency));
      setTargets(current => current.filter(id => value.mcp_targets.includes(id))); setCode(current => current && value.code_execution);
      setPluginTools(current => value.code_execution ? current.filter(id => (value.plugin_tools ?? []).some(t => `${t.plugin}/${t.name}` === id)) : []);
    }).catch(e => { if (!c.signal.aborted) setError(errorMessage(e)); });
    loadApprovalRules(token, c.signal).then(value => { if (!c.signal.aborted) setRules(value); }).catch(() => undefined);
    return () => c.abort();
  }, [token, refreshKey]);
  useEffect(() => {
    const c = new AbortController(); let timer: ReturnType<typeof setTimeout>;
    async function poll() {
      try {
        const rows = await apiRequest<Run[]>('/api/v1/tools/jobs/', token, { signal: c.signal });
        const detail = selected ? await apiRequest<Run>(`/api/v1/tools/jobs/${selected}/`, token, { signal: c.signal }) : null;
        if (!c.signal.aborted) { setRuns(rows); setRun(detail); }
      } catch (e) { if (!c.signal.aborted) setError(errorMessage(e)); }
      if (!c.signal.aborted) timer = setTimeout(poll, 2000);
    }
    void poll(); return () => { c.abort(); clearTimeout(timer); };
  }, [token, selected, refreshKey]);
  async function submit(e: FormEvent) {
    e.preventDefault(); if (pending.current) return; pending.current = true; setBusy(true); setError('');
    try {
      const result = await apiRequest<Run>('/api/v1/tools/jobs/', token, { method: 'POST', body: JSON.stringify({ model, prompt, targets,
        code_execution: code, plugin_tools: pluginTools, approval: ask ? 'ask' : 'auto', max_tokens: maximum, pool: Number(pool), budget_policy: budget, idempotency_key: crypto.randomUUID() }) });
      setSelected(result.request_id); setRun(result);
    } catch (e) { setError(errorMessage(e)); } finally { pending.current = false; setBusy(false); }
  }
  async function inspect(id: string) {
    setBusy(true); setError('');
    try { setSchemas(await apiRequest('/api/v1/tools/discover/', token, { method: 'POST', body: JSON.stringify({ target: id }) })); }
    catch (e) { setError(errorMessage(e)); } finally { setBusy(false); }
  }
  async function download() {
    if (!run) return; setBusy(true); setError('');
    try {
      const headers = authHeaders(token), project = getActiveProjectId(); if (project) headers.set('X-Project-ID', project);
      const response = await fetch(`/api/v1/tools/jobs/${run.request_id}/trace/`, { headers, redirect: 'error' });
      if (!response.ok || !response.headers.get('Content-Type')?.startsWith('application/json')) throw new Error('The trace could not be verified. Reload this run.');
      const blob = await response.blob(); if (blob.size > 1024 * 1024) throw new Error('The trace exceeds its download bound.');
      const url = URL.createObjectURL(blob), anchor = document.createElement('a'); anchor.href = url; anchor.download = 'tool-trace.json'; anchor.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    } catch (e) { setError(errorMessage(e)); } finally { setBusy(false); }
  }
  async function answer(decision: ApprovalDecision) {
    const call = run?.awaiting_approval; if (!run || !call || answering) return;
    setAnswering(call.id); setError('');
    try {
      await answerToolCall(token, run.request_id, call.id, decision);
      setRun(current => current && current.request_id === run.request_id ? { ...current, awaiting_approval: null } : current);
      if (decision === 'always') setRules(await loadApprovalRules(token));
    } catch (e) { setError(errorMessage(e)); } finally { setAnswering(''); }
  }
  async function forget(rule: ApprovalRule) {
    setBusy(true); setError('');
    try { await removeApprovalRule(token, rule.id); setRules(current => current.filter(value => value.id !== rule.id)); }
    catch (e) { setError(errorMessage(e)); } finally { setBusy(false); }
  }
  const targetNames = Object.fromEntries((catalog?.installed_mcp_targets || []).map(t => [t.id, t.name]));
  const permitted = (target: Target) => !!catalog?.mcp_targets.includes(target.id);
  return <Section className="tools-chat" title="Tools" description="Let the local model call the tools you select, then continue from their actual results.">
    {error && <Notice role="alert" tone="error">{error}</Notice>}
    <p className="muted">Three model turns, two tool calls and 1,536 context tokens. MCP targets must be reviewed as read-only. Python runs offline in a disposable container with a read-only image, no host files, one CPU, 128 MiB memory and a five-second limit. Model text cannot grant permissions.</p>
    {!catalog && !error && <Feedback state="loading" title="Loading permitted tools…" />}
    {catalog && !catalog.models.length && <Notice tone="caution">No verified tool model is available. Provision the exact Qwen3 CPU profile, then refresh.</Notice>}
    <form onSubmit={submit} data-ui="form">
      <fieldset disabled={busy || !catalog?.models.length} className="tools-fields">
        <div data-ui="field-grid">
          <Select label="Tool model" required value={model} onChange={e => setModel(e.target.value)}><option value="">Select a model</option>{catalog?.models.map(m => <option key={m.id} value={m.id}>{m.name}</option>)}</Select>
          <Select label="Worker pool" required value={pool} onChange={e => setPool(e.target.value)}><option value="">Select a CPU tools pool</option>{pools.map(p => <option key={p.id} value={p.id}>{p.name}</option>)}</Select>
          <Select label="Generated-token quota" required value={budget} onChange={e => setBudget(e.target.value)}><option value="">Select a quota</option>{policies.map(p => <option key={p.policy_id} value={p.policy_id}>{p.name}</option>)}</Select>
          <TextControl label="Maximum tokens per turn" type="number" min={1} max={128} required value={maximum} onChange={e => setMaximum(Number(e.target.value))} />
        </div>
        <Section level={3} title="Allowed tools for this run" description={<>Project administrators enable targets in <a href="#overview">Privacy and data</a>. Remote MCP sends selected tool arguments to its installed endpoint; credentials stay on the API host. Offline mode blocks remote targets.</>}>
          <div className="tools-targets">
            {catalog?.installed_mcp_targets.map(t => <div key={t.id} className="tools-target">
              <Checkbox label={`${t.name} · ${t.allowed_tools.join(', ')}${permitted(t) ? '' : ' · permission required'}`} hint={t.endpoint || t.reason ? <>{t.endpoint}{t.endpoint && t.reason ? ' · ' : ''}{t.reason}</> : undefined}
                checked={targets.includes(t.id)} disabled={!t.available || !permitted(t)}
                onChange={e => setTargets(current => e.target.checked ? [...current, t.id] : current.filter(v => v !== t.id))} />
              <Button type="button" size="sm" disabled={busy || !permitted(t)} onClick={() => void inspect(t.id)}>Inspect {t.name} schemas</Button>
            </div>)}
            <Checkbox label={`Isolated Python${catalog?.code_execution ? '' : ' · permission required'}`} hint={catalog && !catalog.sandbox.available ? catalog.sandbox.reason : undefined}
              checked={code} disabled={!catalog?.code_execution || !catalog.sandbox.available} onChange={e => setCode(e.target.checked)} />
            {catalog?.plugin_tools?.map(t => { const id = `${t.plugin}/${t.name}`; return <Checkbox key={id}
              label={`${t.name} · ${t.plugin_name} plugin${catalog.code_execution ? '' : ' · permission required'}`} hint={t.description}
              checked={pluginTools.includes(id)} disabled={!catalog.code_execution || !catalog.sandbox.available}
              onChange={e => setPluginTools(current => e.target.checked ? [...current, id] : current.filter(v => v !== id))} />; })}
          </div>
        </Section>
        <Checkbox label="Ask me before each tool call" hint="You approve, always approve or deny every call before it runs. Unanswered requests are denied after 10 minutes. Tools you always approve skip the question."
          checked={ask} onChange={e => setAsk(e.target.checked)} />
        {!!rules.length && <Disclosure summary={`Always approved tools (${rules.length})`} variant="quiet">
          <ul className="tools-rules">{rules.map(rule => <li key={rule.id}><span>{ruleLabel(rule, targetNames)}</span><Button type="button" size="sm" disabled={busy} onClick={() => void forget(rule)}>Ask again</Button></li>)}</ul>
        </Disclosure>}
        <MultilineControl label="Prompt" required maxLength={2048} rows={3} value={prompt} onChange={e => setPrompt(e.target.value)}
          hint="Quota reserves nine turns across possible attempts. Actual generated tokens replace the estimate when verified. A lost tool result is never automatically executed again. Customer quality and other model profiles need separate qualification." />
        <div data-ui="actions"><Button variant="primary" disabled={busy || !model || !pool || !budget || (!targets.length && !code && !pluginTools.length)}>{busy ? 'Working…' : 'Run tool chat'}</Button></div>
      </fieldset>
    </form>
    {schemas != null && <Disclosure summary="Discovered MCP schemas" variant="quiet" open><DataInspector value={schemas} /></Disclosure>}
    <div data-ui="field-grid">
      <Select label="Recent tool runs" value={selected} onChange={e => setSelected(e.target.value)}><option value="">Select a run</option>{runs.map((r, index) => <option key={r.request_id} value={r.request_id}>Tool run {index + 1} · {statusLabel(r.status)}</option>)}</Select>
    </div>
    {run && <section aria-label="Tool run result" className="tools-result">
      <p role="status" data-ui="actions"><StatusBadge status={run.status} /><span className="muted">{run.attempt_count ?? 0} {run.attempt_count === 1 ? 'attempt' : 'attempts'}</span></p>
      {run.error && <Notice tone="error">{run.error}</Notice>}
      {run.awaiting_approval && <Notice tone="caution" role="alert" className="tools-approval" aria-label="Tool call waiting for approval">
        <strong>{describeCall(run.awaiting_approval, run.awaiting_approval.target ? targetNames[run.awaiting_approval.target] : undefined)}?</strong>
        <DataInspector value={run.awaiting_approval.arguments} />
        {run.can_approve ? <div data-ui="actions">
          <Button type="button" variant="primary" disabled={!!answering} onClick={() => void answer('approve')}>Approve</Button>
          <Button type="button" disabled={!!answering} onClick={() => void answer('always')}>Always approve {run.awaiting_approval.kind === 'python' ? 'Python' : run.awaiting_approval.name}</Button>
          <Button type="button" disabled={!!answering} onClick={() => void answer('deny')}>Deny</Button>
        </div> : <p className="muted">Waiting for the person who started this run to answer.</p>}
      </Notice>}
      {run.answer && <ChatResponseContent text={run.answer} />}
      <div data-ui="actions">
        <Button type="button" disabled={busy || !['queued', 'running', 'interrupted'].includes(run.status) || run.desired_action === 'cancel'} onClick={() => {
          setBusy(true); void apiRequest(`/api/v1/tools/jobs/${run.request_id}/cancel/`, token, { method: 'POST', body: '{}' }).catch(e => setError(errorMessage(e))).finally(() => setBusy(false));
        }}>Cancel tool run</Button>
        <Button type="button" disabled={busy || !run.trace_artifact} onClick={() => void download()}>Download execution trace</Button>
      </div>
      {!!run.trace?.length && <ol className="tools-events">{run.trace.map((event, i) => <li key={i}><strong>{event.kind.replaceAll('_', ' ')}{event.name ? ` · ${event.name}` : ''}</strong>{event.reason && <p>{event.reason}</p>}
        <Disclosure summary="Execution evidence" variant="quiet"><DataInspector value={event} /></Disclosure></li>)}</ol>}
      {run.usage != null && <Disclosure summary="Measured usage" variant="quiet" open><DataInspector value={run.usage} /></Disclosure>}
    </section>}
  </Section>;
}
