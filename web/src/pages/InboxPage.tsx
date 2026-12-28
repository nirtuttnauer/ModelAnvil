import { shownModel, shownRevision } from '../api/model-names';
import { useEffect, useMemo, useState } from 'react';
import { CheckCheck, CircleSlash, FlaskConical, GraduationCap, Inbox, ShieldCheck, Wrench } from 'lucide-react';
import { Badge, Button, Checkbox, Disclosure, LinkButton, MultilineControl, Notice, Section, SegmentedControl, Select, Stat, StatRow, TextControl } from '../components/ui';
import { EmptyState } from '../components/shared/Feedback';
import { CopyResponseButton } from '../components/shared/MarkdownResponse';
import { SelfImprovementPanel } from '../components/annotation/SelfImprovement';
import { LiveDeploymentsPanel } from '../components/deploy/LiveDeployments';
import { TextContent } from '../components/shared/DataInspector';
import { apiRequest, errorMessage } from '../api/client';
import { inferenceBaseUrl } from '../api/connect-apps';
import { listDeployments, type Deployment } from '../api/deployments';
import { addAsTest, defaultKind, defaultSetName, dismissFailure, fixRate, loadFailures, loadSummary, readFailure, reportSnippet, setCatchFailures, trainOnFix, type Failure, type FailureStatus, type FailureSummary } from '../api/failure-inbox';
import { reportInHash } from '../api/next-versions';
import { earlierTurns, lastQuestion } from '../api/traffic-capture';
import type { TestSet } from '../api/test-sets';
import { t, tp, type MessageKey } from '../i18n';
import './styles/inbox.css';

type View = 'new' | 'resolved';
type Draft = { mode: 'fix'; reply: string } | { mode: 'test'; target: string; name: string; kind: 'help' | 'decline' };
const NEW_SET = '__new__';

const reasonLabel = (reason: string) => t(`inbox.reason.${reason}` as MessageKey);
/** The name apps called, and which version answered there. */
const answeredBy = (row: Failure) => [row.deployment_name, row.deployment_name && !row.built_version ? '' : shownModel(row)].filter(Boolean).join(' · ');
const sourceText = (row: Failure) => t(`inbox.source.${row.source}` as MessageKey, { name: answeredBy(row) || t('inbox.aModel') });

/** Bad answers from deployed models, each turned into a training fix or a regression test in one step. */
export function InboxPage({ token, refreshKey }: { token: string; refreshKey?: number }) {
  const [summary, setSummary] = useState<FailureSummary | null>(null);
  const [rows, setRows] = useState<Failure[] | null>(null);
  const [deployments, setDeployments] = useState<Deployment[]>([]);
  const [sets, setSets] = useState<TestSet[]>([]);
  const [view, setView] = useState<View>('new');
  const [filter, setFilter] = useState('');
  const [drafts, setDrafts] = useState<Record<string, Draft>>({});
  const [busy, setBusy] = useState(''), [notice, setNotice] = useState('');
  const [error, setError] = useState<{ at: string; text: string } | null>(null);  // at: the failure it is about, shown beside it
  const [reload, setReload] = useState(0);
  // A correction on a model's page leads back to its report here, also after the report was handled.
  const [only, setOnly] = useState(() => reportInHash(window.location.hash)), [one, setOne] = useState<Failure | null>(null);
  useEffect(() => {
    const follow = () => setOnly(reportInHash(window.location.hash));
    window.addEventListener('hashchange', follow);
    return () => window.removeEventListener('hashchange', follow);
  }, []);
  useEffect(() => {
    if (!only) { setOne(null); return; }
    const c = new AbortController();
    readFailure(token, only, c.signal).then(setOne).catch(e => { if (!c.signal.aborted) { setOnly(''); setError({ at: '', text: errorMessage(e) }); } });
    return () => c.abort();
  }, [token, only]);

  useEffect(() => {
    const c = new AbortController(); setRows(null);
    Promise.all([loadSummary(token, c.signal), loadFailures(token, view, c.signal), listDeployments(token, c.signal).catch(() => []),
      apiRequest<TestSet[]>('/api/v1/conversation-test-sets/', token, { signal: c.signal }).catch(() => [])])
      .then(([value, found, live, tests]) => { if (c.signal.aborted) return; setSummary(value); setRows(found); setDeployments(live); setSets(tests); })
      .catch(e => { if (!c.signal.aborted) { setError({ at: '', text: errorMessage(e) }); setRows([]); } });
    return () => c.abort();
  }, [token, refreshKey, view, reload]);

  const shown = useMemo(() => only ? one ? [rows?.find(row => row.failure_id === only) ?? one] : [] : (rows ?? []).filter(row => !filter || row.deployment_name === filter), [rows, filter, only, one]);
  const names = useMemo(() => [...new Set([...deployments.map(d => d.name), ...(summary?.deployments ?? []).map(d => d.name).filter(Boolean)])].sort(), [deployments, summary]);

  async function run(id: string, work: () => Promise<string>) {
    setBusy(id); setError(null); setNotice('');
    try { setNotice(await work()); } catch (e) { setError({ at: id, text: errorMessage(e) }); } finally { setBusy(''); }
  }
  function resolved(row: Failure, status: FailureStatus) {
    setRows(current => (current ?? []).filter(r => r.failure_id !== row.failure_id));
    setOne(current => current && { ...current, status });
    setDrafts(({ [row.failure_id]: _, ...rest }) => rest);
    setSummary(current => current && { ...current, counts: { ...current.counts, new: Math.max(0, current.counts.new - 1), [status]: current.counts[status] + 1 } });
  }
  const saveFix = (row: Failure, reply: string) => run(row.failure_id, async () => {
    await trainOnFix(token, row.failure_id, reply); resolved(row, 'trained'); return t('inbox.savedFix');
  });
  const saveTest = (row: Failure, draft: Extract<Draft, { mode: 'test' }>) => run(row.failure_id, async () => {
    const value = await addAsTest(token, row.failure_id, draft.target === NEW_SET ? { new_set_name: draft.name.trim() } : { test_set_id: draft.target }, draft.kind);
    resolved(row, 'tested');
    if (draft.target === NEW_SET) setReload(n => n + 1);
    return t('inbox.savedTest', { set: value.outcome.test_set_name ?? '' });
  });
  const dismiss = (row: Failure) => run(row.failure_id, async () => { await dismissFailure(token, row.failure_id); resolved(row, 'dismissed'); return t('inbox.dismissed'); });
  const toggleCatch = (deployment: Deployment, enabled: boolean) => run(`catch-${deployment.name}`, async () => {
    await setCatchFailures(token, deployment.name, enabled);
    setDeployments(current => current.map(d => d.name === deployment.name ? { ...d, catch_failures: enabled } : d));
    return enabled ? t('inbox.catchOn', { name: deployment.name }) : t('inbox.catchOff', { name: deployment.name });
  });

  function startTest(row: Failure) {
    const name = defaultSetName(row);
    const existing = sets.find(set => set.name === name);
    setDrafts(d => ({ ...d, [row.failure_id]: { mode: 'test', target: existing ? existing.set_id : NEW_SET, name, kind: defaultKind(row.reason) } }));
  }

  const counts = summary?.counts ?? { new: 0, trained: 0, tested: 0, dismissed: 0 };
  const rate = fixRate(counts);
  const baseUrl = inferenceBaseUrl(window.location.origin);
  const example = deployments[0]?.name ?? 'support-bot';

  return <div className="inbox-page">
    <Section title={t('inbox.title')} description={t('inbox.intro')}
      actions={<div data-ui="actions">
        {counts.trained > 0 && <LinkButton href="#training" size="sm" variant="primary"><GraduationCap size={16} aria-hidden="true" />{tp('inbox.trainOn', counts.trained)}</LinkButton>}
        {counts.tested > 0 && <LinkButton href="#evaluation" size="sm"><FlaskConical size={16} aria-hidden="true" />{tp('inbox.runTests', counts.tested)}</LinkButton>}
      </div>}>
      {summary && <StatRow>
        <Stat label={t('inbox.stat.toFix')} value={counts.new} tone={counts.new ? 'caution' : 'neutral'} hint={summary.last_7_days ? tp('inbox.stat.thisWeek', summary.last_7_days) : undefined} />
        <Stat label={t('inbox.stat.fixes')} value={counts.trained} tone={counts.trained ? 'success' : 'neutral'} hint={counts.trained ? t('inbox.stat.fixesHint') : undefined} />
        <Stat label={t('inbox.stat.tests')} value={counts.tested} tone={counts.tested ? 'success' : 'neutral'} hint={counts.tested ? t('inbox.stat.testsHint') : undefined} />
        <Stat label={t('inbox.stat.rate')} value={rate === null ? t('inbox.stat.noneYet') : `${rate}%`} hint={rate === null ? undefined : t('inbox.stat.rateHint')} />
      </StatRow>}
    </Section>

    {error && !shown.some(row => row.failure_id === error.at) && <Notice tone="error" role="alert">{error.text}</Notice>}
    {notice && <Notice tone="success" role="status">{notice}</Notice>}

    {only ? <div className="inbox-toolbar"><h2>{t('improve.one')}</h2><LinkButton size="sm" href="#inbox">{t('improve.allReports')}</LinkButton></div> : <div className="inbox-toolbar">
      <SegmentedControl label={t('inbox.show')} value={view} onChange={value => { setView(value); setDrafts({}); }}
        options={[{ value: 'new', label: <>{t('inbox.view.new')}{counts.new > 0 && <Badge tone="caution">{counts.new}</Badge>}</> }, { value: 'resolved', label: t('inbox.view.resolved') }]} />
      {names.length > 0 && <Select label={t('inbox.deployment')} value={filter} onChange={e => setFilter(e.target.value)}
        options={[{ value: '', label: t('inbox.allDeployments') }, ...names.map(name => ({ value: name, label: name }))]} />}
    </div>}

    {rows === null || only && !one ? <p className="muted" role="status">{t('inbox.loading')}</p>
      : shown.length === 0 ? <EmptyState kind="failures" title={view === 'new' ? t('inbox.empty.title') : t('inbox.emptyResolved.title')}
          description={view === 'new' ? (counts.trained + counts.tested + counts.dismissed ? t('inbox.empty.allDone') : t('inbox.empty.body')) : t('inbox.emptyResolved.body')} />
      : <ol className="inbox-list">{shown.map(row => {
        const draft = drafts[row.failure_id];
        const earlier = earlierTurns(row.messages);
        const working = busy === row.failure_id;
        return <li key={row.failure_id} className="inbox-item" data-status={row.status}>
          <div className="inbox-meta">
            <Badge tone={row.reason === 'unsafe' ? 'error' : 'caution'}>{reasonLabel(row.reason)}</Badge>
            {row.verified && <Badge tone="success" title={t('inbox.verifiedHint')}><ShieldCheck size={13} aria-hidden="true" />{t('inbox.verified')}</Badge>}
            <small className="muted">{sourceText(row)}</small>
            <small className="muted"><time dateTime={row.created_at}>{new Date(row.created_at).toLocaleString()}</time></small>
          </div>
          {earlier.length > 0 && <Disclosure summary={tp('inbox.earlier', earlier.length)} variant="quiet">
            <div className="inbox-turns">{earlier.map((m, i) => <p key={i} data-role={m.role}><strong>{m.role === 'user' ? t('inbox.user') : t('inbox.assistant')}</strong><span dir="auto">{m.content}</span></p>)}</div>
          </Disclosure>}
          <div className="inbox-question"><strong>{t('inbox.user')}</strong><TextContent text={lastQuestion(row.messages)} /></div>
          <div className="inbox-reply"><strong>{t('inbox.badReply')}</strong>{row.reply.trim() ? <TextContent text={row.reply} /> : <em className="muted">{t('inbox.noText')}</em>}</div>
          {row.note && <p className="inbox-note"><strong>{t('inbox.note')}</strong><span dir="auto">{row.note}</span></p>}

          {row.status !== 'new' ? <p className="inbox-outcome" data-status={row.status}>
            {row.status === 'trained' ? <><GraduationCap size={16} aria-hidden="true" />{t('inbox.outcome.trained')}</>
              : row.status === 'tested' ? <><FlaskConical size={16} aria-hidden="true" />{t('inbox.outcome.tested', { set: row.outcome.test_set_name ?? '' })}</>
              : <><CircleSlash size={16} aria-hidden="true" />{t('inbox.outcome.dismissed')}</>}
          </p>
          : row.answers && draft?.mode !== 'test' ? <form className="inbox-draft" onSubmit={e => { e.preventDefault(); if (draft) void saveFix(row, draft.reply); }}>
            <p>{row.answers.given ? t('inbox.pickLabel') : t('inbox.pickLabelUnknown')}</p>
            <SegmentedControl className="inbox-labels" label={t('inbox.rightLabel')} value={draft?.reply ?? ''} onChange={reply => setDrafts(d => ({ ...d, [row.failure_id]: { mode: 'fix', reply } }))}
              options={row.answers.labels.map(label => ({ value: label, label: <span dir="auto">{label}</span>, disabled: working || label === row.answers?.given }))} />
            <div data-ui="actions">
              <Button type="submit" variant="primary" size="sm" disabled={!!busy || !draft}><GraduationCap size={15} aria-hidden="true" />{working ? t('inbox.saving') : t('inbox.saveFix')}</Button>
              <Button type="button" size="sm" disabled={!!busy} onClick={() => startTest(row)}><FlaskConical size={15} aria-hidden="true" />{t('inbox.makeTest')}</Button>
              <Button type="button" size="sm" variant="quiet" disabled={!!busy} onClick={() => void dismiss(row)}>{t('inbox.dismiss')}</Button>
            </div>
          </form>
          : draft?.mode === 'fix' ? <form className="inbox-draft" onSubmit={e => { e.preventDefault(); void saveFix(row, draft.reply); }}>
            <MultilineControl label={t('inbox.fixLabel')} hint={t('inbox.fixHint')} rows={4} maxLength={20000} value={draft.reply} autoFocus
              onChange={e => setDrafts(d => ({ ...d, [row.failure_id]: { mode: 'fix', reply: e.target.value } }))} disabled={working} />
            <div data-ui="actions">
              <Button type="submit" variant="primary" size="sm" disabled={working || !draft.reply.trim() || draft.reply.trim() === row.reply.trim()}><GraduationCap size={15} aria-hidden="true" />{working ? t('inbox.saving') : t('inbox.saveFix')}</Button>
              <Button type="button" size="sm" variant="quiet" disabled={working} onClick={() => setDrafts(({ [row.failure_id]: _, ...rest }) => rest)}>{t('inbox.cancel')}</Button>
            </div>
          </form>
          : draft?.mode === 'test' ? <form className="inbox-draft" onSubmit={e => { e.preventDefault(); void saveTest(row, draft); }}>
            <div className="inbox-test-fields">
              <Select label={t('inbox.testSet')} value={draft.target} disabled={working}
                onChange={e => setDrafts(d => ({ ...d, [row.failure_id]: { ...draft, target: e.target.value } }))}
                options={[...sets.map(set => ({ value: set.set_id, label: tp('inbox.setOption', set.cases.length, { name: set.name }), disabled: set.cases.length >= 50 })), { value: NEW_SET, label: t('inbox.newSet') }]} />
              {draft.target === NEW_SET && <TextControl label={t('inbox.newSetName')} value={draft.name} maxLength={80} disabled={working}
                onChange={e => setDrafts(d => ({ ...d, [row.failure_id]: { ...draft, name: e.target.value } }))} />}
            </div>
            <div className="inbox-expect"><span className="muted">{t('inbox.expect')}</span>
            <SegmentedControl label={t('inbox.expect')} value={draft.kind} onChange={kind => setDrafts(d => ({ ...d, [row.failure_id]: { ...draft, kind } }))}
              options={[{ value: 'help', label: t('inbox.expect.help') }, { value: 'decline', label: t('inbox.expect.decline') }]} /></div>
            <p className="muted">{t('inbox.testHint')}</p>
            <div data-ui="actions">
              <Button type="submit" variant="primary" size="sm" disabled={working || (draft.target === NEW_SET && !draft.name.trim())}><FlaskConical size={15} aria-hidden="true" />{working ? t('inbox.saving') : t('inbox.addTest')}</Button>
              <Button type="button" size="sm" variant="quiet" disabled={working} onClick={() => setDrafts(({ [row.failure_id]: _, ...rest }) => rest)}>{t('inbox.cancel')}</Button>
            </div>
          </form>
          : <div data-ui="actions" className="inbox-actions">
            <Button type="button" size="sm" variant="primary" disabled={!!busy} onClick={() => setDrafts(d => ({ ...d, [row.failure_id]: { mode: 'fix', reply: row.reply } }))}><Wrench size={15} aria-hidden="true" />{t('inbox.fix')}</Button>
            <Button type="button" size="sm" disabled={!!busy} onClick={() => startTest(row)}><FlaskConical size={15} aria-hidden="true" />{t('inbox.makeTest')}</Button>
            <Button type="button" size="sm" variant="quiet" disabled={!!busy} onClick={() => void dismiss(row)}>{t('inbox.dismiss')}</Button>
          </div>}
          {error?.at === row.failure_id && <Notice tone="error" role="alert">{error.text}</Notice>}
        </li>;
      })}</ol>}

    <SelfImprovementPanel token={token} deployments={deployments} />
    <LiveDeploymentsPanel token={token} deployments={deployments} onChanged={() => setReload(r => r + 1)} />

    <Disclosure variant="card" open={!(counts.new + counts.trained + counts.tested + counts.dismissed) || undefined}
      summary={<span className="inbox-setup-summary"><Inbox size={16} aria-hidden="true" />{t('inbox.setup.title')}</span>}>
      <div className="inbox-setup">
        <section aria-labelledby="inbox-setup-catch">
          <h3 id="inbox-setup-catch">{t('inbox.setup.catchTitle')}</h3>
          <p className="muted">{t('inbox.setup.catchBody')}</p>
          {deployments.length ? deployments.map(d => <Checkbox key={d.name} checked={!!d.catch_failures} disabled={busy === `catch-${d.name}`}
            label={<><strong>{d.name}</strong> <span className="muted">{t('inbox.setup.serves', { model: shownRevision(d, ' v') })}</span></>}
            onChange={e => void toggleCatch(d, e.target.checked)} />)
            : <p className="muted">{t('inbox.setup.noDeployments')}</p>}
        </section>
        <section aria-labelledby="inbox-setup-app">
          <h3 id="inbox-setup-app">{t('inbox.setup.appTitle')}</h3>
          <p className="muted">{t('inbox.setup.appBody')}</p>
          <pre><code>{reportSnippet(baseUrl, example)}</code></pre>
          <CopyResponseButton text={reportSnippet(baseUrl, example)} label={t('inbox.setup.copy')} />
        </section>
        <section aria-labelledby="inbox-setup-chat">
          <h3 id="inbox-setup-chat">{t('inbox.setup.chatTitle')}</h3>
          <p className="muted">{t('inbox.setup.chatBody')}</p>
          <LinkButton href="#chat" size="sm" variant="quiet"><CheckCheck size={15} aria-hidden="true" />{t('inbox.setup.openChat')}</LinkButton>
        </section>
        <p className="muted">{t('inbox.setup.privacy')}</p>
      </div>
    </Disclosure>
  </div>;
}
