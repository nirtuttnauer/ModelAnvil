import { useEffect, useRef, useState, type FormEvent } from 'react';
import { apiPage, apiRequest, authHeaders, errorMessage, getActiveProjectId } from '../api/client';
import { statusLabel } from '../api/status';
import { Button, Checkbox, Disclosure, MultilineControl, Notice, Section, Select, StatusBadge, TextControl } from '../components/ui';
import { Feedback } from '../components/shared/Feedback';
import { DataInspector } from '../components/shared/DataInspector';
import { ChatResponseContent } from '../components/shared/MarkdownResponse';
import { answerToolCall, describeCall, loadApprovalRules, removeApprovalRule, ruleLabel, type ApprovalDecision, type ApprovalRule, type AwaitingApproval } from '../api/tool-approvals';
import { toolWords } from '../api/tool-words';
import './styles/tools-chat.css';
import { t, tp } from '../i18n';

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
      setCatalog(value); setModel(value.models[0]?.id || ''); setPools(workers.results); setPool(current => current || String(workers.results[0]?.id ?? ''));
      const usable = quotas.results.filter(p => p.enabled && p.unit === 'generated_tokens' && !p.currency);
      setPolicies(usable); setBudget(current => current || (usable[0]?.policy_id ?? ''));
      setTargets(current => current.filter(id => value.mcp_targets.includes(id))); setCode(current => current && value.code_execution);
      setPluginTools(current => value.code_execution ? current.filter(id => (value.plugin_tools ?? []).some(tg => `${tg.plugin}/${tg.name}` === id)) : []);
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
      if (!response.ok || !response.headers.get('Content-Type')?.startsWith('application/json')) throw new Error(t('tchat.traceUnverified'));
      const blob = await response.blob(); if (blob.size > 1024 * 1024) throw new Error(t('tchat.traceTooLarge'));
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
  const targetNames = Object.fromEntries((catalog?.installed_mcp_targets || []).map(tg => [tg.id, tg.name]));
  const permitted = (target: Target) => !!catalog?.mcp_targets.includes(target.id);
  return <Section className="tools-chat" title={t('tchat.title')} description={t('tchat.desc')}>
    {error && <Notice role="alert" tone="error">{error}</Notice>}
    <p className="muted">{t('tchat.limits')}</p>
    {!catalog && !error && <Feedback state="loading" title={t('tchat.loading')} />}
    {catalog && !catalog.models.length && <Notice tone="caution">{t('tchat.noModel')}</Notice>}
    <form onSubmit={submit} data-ui="form">
      <fieldset disabled={busy || !catalog?.models.length} className="tools-fields">
        <div data-ui="field-grid">
          <Select label={t('tchat.model')} required value={model} onChange={e => setModel(e.target.value)}><option value="">{t('tchat.selectModel')}</option>{catalog?.models.map(m => <option key={m.id} value={m.id}>{m.name}</option>)}</Select>
        </div>
        {catalog && (!pools.length || !policies.length) && <Notice tone="caution">{t('tchat.technicalMissing')}</Notice>}
        <Disclosure summary={t('models.technical')} variant="quiet"><div data-ui="field-grid">
          <Select label={t('tchat.pool')} required value={pool} onChange={e => setPool(e.target.value)}><option value="">{t('tchat.selectPool')}</option>{pools.map(p => <option key={p.id} value={p.id}>{p.name}</option>)}</Select>
          <Select label={t('tchat.quota')} required value={budget} onChange={e => setBudget(e.target.value)}><option value="">{t('tchat.selectQuota')}</option>{policies.map(p => <option key={p.policy_id} value={p.policy_id}>{p.name}</option>)}</Select>
          <TextControl label={t('tchat.maxTokens')} type="number" min={1} max={128} required value={maximum} onChange={e => setMaximum(Number(e.target.value))} />
        </div></Disclosure>
        <Section level={3} title={t('tchat.allowed')} description={<>{t('tchat.allowedBefore')}<a href="#overview">{t('tchat.privacyLink')}</a>{t('tchat.allowedAfter')}</>}>
          <div className="tools-targets">
            {catalog?.installed_mcp_targets.map(tg => <div key={tg.id} className="tools-target">
              <Checkbox label={`${toolWords(tg.name)} · ${tg.allowed_tools.join(', ')}${permitted(tg) ? '' : t('tchat.permissionRequired')}`} hint={tg.endpoint || tg.reason ? <>{tg.endpoint}{tg.endpoint && tg.reason ? ' · ' : ''}{toolWords(tg.reason)}</> : undefined}
                checked={targets.includes(tg.id)} disabled={!tg.available || !permitted(tg)}
                onChange={e => setTargets(current => e.target.checked ? [...current, tg.id] : current.filter(v => v !== tg.id))} />
              <Button type="button" size="sm" disabled={busy || !permitted(tg)} onClick={() => void inspect(tg.id)}>{t('tchat.inspect', { name: toolWords(tg.name) })}</Button>
            </div>)}
            <Checkbox label={`${t('tchat.python')}${catalog?.code_execution ? '' : t('tchat.permissionRequired')}`} hint={catalog && !catalog.sandbox.available ? toolWords(catalog.sandbox.reason) : undefined}
              checked={code} disabled={!catalog?.code_execution || !catalog.sandbox.available} onChange={e => setCode(e.target.checked)} />
            {catalog?.plugin_tools?.map(tg => { const id = `${tg.plugin}/${tg.name}`; return <Checkbox key={id}
              label={`${t('tchat.pluginTool', { name: tg.name, plugin: tg.plugin_name })}${catalog.code_execution ? '' : t('tchat.permissionRequired')}`} hint={<span dir="auto">{tg.description}</span>}
              checked={pluginTools.includes(id)} disabled={!catalog.code_execution || !catalog.sandbox.available}
              onChange={e => setPluginTools(current => e.target.checked ? [...current, id] : current.filter(v => v !== id))} />; })}
          </div>
        </Section>
        <Checkbox label={t('tchat.ask')} hint={t('tchat.askHint')}
          checked={ask} onChange={e => setAsk(e.target.checked)} />
        {!!rules.length && <Disclosure summary={t('tchat.alwaysApproved', { count: String(rules.length) })} variant="quiet">
          <ul className="tools-rules">{rules.map(rule => <li key={rule.id}><span>{ruleLabel(rule, targetNames)}</span><Button type="button" size="sm" disabled={busy} onClick={() => void forget(rule)}>{t('tchat.askAgain')}</Button></li>)}</ul>
        </Disclosure>}
        <MultilineControl label={t('tchat.prompt')} required maxLength={2048} rows={3} value={prompt} onChange={e => setPrompt(e.target.value)}
          hint={t('tchat.promptHint')} />
        <div data-ui="actions"><Button variant="primary" disabled={busy || !model || !pool || !budget || (!targets.length && !code && !pluginTools.length)}>{busy ? t('tchat.working') : t('tchat.run')}</Button></div>
      </fieldset>
    </form>
    {schemas != null && <Disclosure summary={t('tchat.schemas')} variant="quiet" open><DataInspector value={schemas} /></Disclosure>}
    <div data-ui="field-grid">
      <Select label={t('tchat.recent')} value={selected} onChange={e => setSelected(e.target.value)}><option value="">{t('tchat.selectRun')}</option>{runs.map((r, index) => <option key={r.request_id} value={r.request_id}>{t('tchat.runOption', { n: String(index + 1), status: statusLabel(r.status) })}</option>)}</Select>
    </div>
    {run && <section aria-label={t('tchat.result')} className="tools-result">
      <p role="status" data-ui="actions"><StatusBadge status={run.status} /><span className="muted">{tp('tchat.attempts', run.attempt_count ?? 0, { count: String(run.attempt_count ?? 0) })}</span></p>
      {run.error && <Notice tone="error">{run.error}</Notice>}
      {run.awaiting_approval && <Notice tone="caution" role="alert" className="tools-approval" aria-label={t('tchat.waiting')}>
        <strong>{describeCall(run.awaiting_approval, run.awaiting_approval.target ? targetNames[run.awaiting_approval.target] : undefined)}?</strong>
        <DataInspector value={run.awaiting_approval.arguments} />
        {run.can_approve ? <div data-ui="actions">
          <Button type="button" variant="primary" disabled={!!answering} onClick={() => void answer('approve')}>{t('tchat.approve')}</Button>
          <Button type="button" disabled={!!answering} onClick={() => void answer('always')}>{t('tchat.always', { name: run.awaiting_approval.kind === 'python' ? 'Python' : run.awaiting_approval.name })}</Button>
          <Button type="button" disabled={!!answering} onClick={() => void answer('deny')}>{t('tchat.deny')}</Button>
        </div> : <p className="muted">{t('tchat.waitingOwner')}</p>}
      </Notice>}
      {run.answer && <ChatResponseContent text={run.answer} />}
      <div data-ui="actions">
        <Button type="button" disabled={busy || !['queued', 'running', 'interrupted'].includes(run.status) || run.desired_action === 'cancel'} onClick={() => {
          setBusy(true); void apiRequest(`/api/v1/tools/jobs/${run.request_id}/cancel/`, token, { method: 'POST', body: '{}' }).catch(e => setError(errorMessage(e))).finally(() => setBusy(false));
        }}>{t('tchat.cancel')}</Button>
        <Button type="button" disabled={busy || !run.trace_artifact} onClick={() => void download()}>{t('tchat.download')}</Button>
      </div>
      {!!run.trace?.length && <ol className="tools-events">{run.trace.map((event, i) => <li key={i}><strong>{event.kind.replaceAll('_', ' ')}{event.name ? ` · ${event.name}` : ''}</strong>{event.reason && <p dir="auto">{event.reason}</p>}
        <Disclosure summary={t('tchat.evidence')} variant="quiet"><DataInspector value={event} /></Disclosure></li>)}</ol>}
      {run.usage != null && <Disclosure summary={t('tchat.usage')} variant="quiet" open><DataInspector value={run.usage} /></Disclosure>}
    </section>}
  </Section>;
}
