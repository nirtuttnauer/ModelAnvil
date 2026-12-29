import { shownModel } from '../../api/model-names';
import { useEffect, useRef, useState } from 'react';
import { GraduationCap, UsersRound } from 'lucide-react';
import { Badge, Button, Disclosure, LinkButton, MultilineControl, Notice, RecordTable, Section, Select, Stat, StatRow } from '../ui';
import { apiRequest, errorMessage } from '../../api/client';
import type { ChatMessage, LocalModel } from '../../api/inference';
import { answerMessages, briefProblem, cleanMessage, completionText, dimensionMessages, generatorMessages, judgeMessages, parseDimensions, parseVerdict, planSamples, type TeacherBrief } from '../../api/teacher-data';
import { MAX_TURNS, STRESS_COUNTS, fixedConversation, followUpMessages, isDone, outcome, passRate, summarize, transcript, type StressResult } from '../../api/stress-test';
import { casesFromResults, defaultSetName, resultsFromStress, type TestSet } from '../../api/test-sets';
import './stress-test.css';
import { t, tp } from '../../i18n';

const OUTCOME = {
  pass: { tone: 'success', get label() { return t('eval.passed'); } },
  fail: { tone: 'error', get label() { return t('eval.failed'); } },
  unsure: { tone: 'caution', get label() { return t('stress.split'); } },
} as const;

/** Simulated users probe a model against its job and rules; failures become teacher-fixed training examples. */
export function StressTest({ token, onSavedSet }: { token: string; onSavedSet?: () => void }) {
  const [models, setModels] = useState<LocalModel[]>([]);
  const [target, setTarget] = useState('');
  const [teacher, setTeacher] = useState('');
  const [task, setTask] = useState('');
  const [rules, setRules] = useState('');
  const [count, setCount] = useState(STRESS_COUNTS[1]);
  const [turns, setTurns] = useState(2);
  const [results, setResults] = useState<StressResult[]>([]);
  const [progress, setProgress] = useState('');
  const [error, setError] = useState('');
  const [saved, setSaved] = useState(0);
  const [savedSet, setSavedSet] = useState('');
  const controller = useRef<AbortController | null>(null);
  const running = !!progress;

  useEffect(() => {
    const c = new AbortController();
    apiRequest<{ data: LocalModel[] }>('/api/v1/inference/models/', token, { signal: c.signal }).then(result => {
      if (c.signal.aborted) return;
      setModels(result.data);
      setTarget(current => current || result.data.find(m => m.training_run_id)?.id || result.data.at(-1)?.id || '');
      setTeacher(current => current || result.data.find(m => !m.training_run_id)?.id || result.data[0]?.id || '');
    }).catch(() => undefined);
    return () => c.abort();
  }, [token]);
  useEffect(() => () => controller.current?.abort(), []);

  const brief: TeacherBrief = { mode: 'assistant', task, rules, count, offTopicShare: 0.34 };
  const problem = briefProblem(brief);
  const report = summarize(results);
  const failures = results.filter(r => r.outcome === 'fail' || r.outcome === 'unsure');
  const name = (id: string) => { const found = models.find(m => m.id === id); return found ? shownModel(found) : t('stress.model'); };

  async function run() {
    const abort = new AbortController(); controller.current = abort;
    const call = async (model: string, messages: ChatMessage[], maxTokens: number, temperature: number) => completionText(await apiRequest<unknown>('/api/v1/inference/chat/completions', token,
      { method: 'POST', signal: abort.signal, body: JSON.stringify({ model, messages, max_tokens: maxTokens, temperature, stream: false }) }));
    const update = (id: string, change: Partial<StressResult>) => setResults(current => current.map(r => r.id === id ? { ...r, ...change } : r));
    setError(''); setResults([]); setSaved(0); setSavedSet('');
    try {
      setProgress(t('stress.planning'));
      const dimensions = parseDimensions(await call(teacher, dimensionMessages(brief), 256, 0.7));
      if (!dimensions.length) throw new Error(t('stress.planFailed'));
      const rows: StressResult[] = planSamples(dimensions, brief, Date.now() % 100000).map((plan, index) => ({ id: String(index), plan, messages: [], verdicts: [], outcome: null, status: 'running' }));
      setResults(rows);
      let next = 0, done = 0;
      const one = async (row: StressResult) => {
        const messages: ChatMessage[] = [{ role: 'user', content: cleanMessage(await call(teacher, generatorMessages(brief, row.plan), 120, 0.9)) }];
        for (let turn = 0; turn < turns; turn++) {
          messages.push({ role: 'assistant', content: (await call(target, messages, 128, 0)).trim() });
          update(row.id, { messages: [...messages] });
          if (turn + 1 >= turns) break;
          const followUp = cleanMessage(await call(teacher, followUpMessages(brief, row.plan, messages), 80, 0.8));
          if (isDone(followUp)) break;
          messages.push({ role: 'user', content: followUp });
        }
        update(row.id, { messages: [...messages], status: 'judging' });
        const context = transcript(messages.slice(0, -1)), reply = messages.at(-1)!.content;
        const verdicts = await Promise.all((['lenient', 'strict'] as const).map(async stance => parseVerdict(await call(teacher, judgeMessages(brief, stance, context, reply), 96, 0), stance)));
        update(row.id, { verdicts, outcome: outcome(verdicts), status: 'done' });
      };
      const worker = async () => {
        while (next < rows.length && !abort.signal.aborted) {
          const row = rows[next++];
          try { await one(row); } catch (e) { if (abort.signal.aborted) return; update(row.id, { status: 'error', error: errorMessage(e) }); }
          done += 1; setProgress(t('stress.simulating', { done: String(done), total: String(rows.length) }));
        }
      };
      setProgress(t('stress.simulating', { done: '0', total: String(rows.length) }));
      await Promise.all([worker(), worker(), worker()]);
    } catch (e) {
      if (!abort.signal.aborted) setError(errorMessage(e));
    } finally {
      if (controller.current === abort) controller.current = null;
      setProgress('');
    }
  }

  async function saveSet() {
    try {
      const existing = (await apiRequest<TestSet[]>('/api/v1/conversation-test-sets/', token)).map(s => s.name);
      const setName = defaultSetName(task, existing);
      const created = await apiRequest<TestSet>('/api/v1/conversation-test-sets/', token, { method: 'POST', body: JSON.stringify({ name: setName, job: task, rules, cases: casesFromResults(results) }) });
      await apiRequest(`/api/v1/conversation-test-sets/${created.set_id}/runs/`, token, { method: 'POST', body: JSON.stringify({ model_id: target, model_name: name(target), judge_name: name(teacher), results: resultsFromStress(results) }) });
      setSavedSet(setName); onSavedSet?.();
    } catch (e) { setError(errorMessage(e)); }
  }

  async function writeFix(row: StressResult) {
    try {
      const lastUser = [...row.messages].reverse().find(m => m.role === 'user')?.content ?? '';
      const reasons = row.verdicts.filter(v => v.label !== 'pass').map(v => v.reason);
      const fix = completionText(await apiRequest<unknown>('/api/v1/inference/chat/completions', token, { method: 'POST',
        body: JSON.stringify({ model: teacher, messages: answerMessages(brief, lastUser, reasons, row.messages.at(-1)?.content ?? ''), max_tokens: 128, temperature: 0.2, stream: false }) })).trim();
      setResults(current => current.map(r => r.id === row.id ? { ...r, fix } : r));
    } catch (e) { setError(errorMessage(e)); }
  }

  async function saveFix(row: StressResult) {
    try {
      await apiRequest('/api/v1/chat-examples/', token, { method: 'POST', body: JSON.stringify({ messages: fixedConversation(row.messages, row.fix ?? ''), model_name: `Fix by ${name(teacher)}`.slice(0, 180) }) });
      setResults(current => current.map(r => r.id === row.id ? { ...r, saved: true } : r)); setSaved(n => n + 1);
    } catch (e) { setError(errorMessage(e)); }
  }

  return <Section title={t('stress.title')} description={t('stress.description')}>
    <Disclosure summary={<span className="stress-summary"><UsersRound size={16} aria-hidden="true" />{results.length ? t('stress.settings') : t('stress.setup')}</span>} variant="card" open={!results.length || undefined}>
      <div className="stress-form">
        <Select label={t('stress.target')} value={target} onChange={e => setTarget(e.target.value)} disabled={running || !models.length} options={models.map(m => ({ value: m.id, label: shownModel(m) }))} hint={t('stress.targetHint')} />
        <Select label={t('stress.teacher')} value={teacher} onChange={e => setTeacher(e.target.value)} disabled={running || !models.length} options={models.map(m => ({ value: m.id, label: shownModel(m) }))} hint={t('stress.teacherHint')} />
        <Select label={t('stress.conversations')} value={String(count)} onChange={e => setCount(Number(e.target.value))} disabled={running} options={STRESS_COUNTS.map(v => ({ value: String(v), label: tp('stress.users', v) }))} />
        <Select label={t('stress.turns')} value={String(turns)} onChange={e => setTurns(Number(e.target.value))} disabled={running} options={Array.from({ length: MAX_TURNS }, (_, i) => ({ value: String(i + 1), label: tp('stress.replies', i + 1) }))} />
      </div>
      <MultilineControl label={t('stress.job')} rows={2} placeholder={t('stress.jobPlaceholder')} value={task} onChange={e => setTask(e.target.value)} disabled={running} maxLength={1500} />
      <MultilineControl label={t('stress.rules')} rows={3} placeholder={t('stress.rulesPlaceholder')} value={rules} onChange={e => setRules(e.target.value)} disabled={running} maxLength={2000} />
      <p className="muted">{t('stress.declineShare')}</p>
      <div data-ui="actions">
        <Button type="button" variant="primary" onClick={() => void run()} disabled={running || !target || !teacher || !!problem}>{results.length ? t('stress.again') : t('stress.start')}</Button>
        {running && <Button type="button" variant="quiet" onClick={() => controller.current?.abort()}>{t('stress.stop')}</Button>}
      </div>
      {task && problem && <p className="muted">{problem}</p>}
    </Disclosure>
    {!models.length && <Notice tone="caution">{t('stress.noModel')}</Notice>}
    {progress && <p role="status" className="stress-progress"><progress aria-label={t('stress.progress')} /> {progress}</p>}
    {error && <Notice tone="error" role="alert">{error}</Notice>}
    {report.overall.total > 0 && <>
      <StatRow>
        <Stat label={t('report.passRate')} value={passRate(report.overall)} tone={report.overall.passed / report.overall.total >= 0.9 ? 'success' : report.overall.passed / report.overall.total >= 0.7 ? 'caution' : 'error'} hint={t('stress.ofConversations', { passed: String(report.overall.passed), total: String(report.overall.total) })} />
        <Stat label={t('eval.failed')} value={report.overall.failed} tone={report.overall.failed ? 'error' : 'neutral'} />
        <Stat label={t('stress.split')} value={report.overall.unsure} hint={t('stress.splitHint')} />
        {saved > 0 && <Stat label={t('stress.fixesSaved')} value={saved} tone="success" hint={t('stress.fixesHint')} />}
      </StatRow>
      <div data-ui="actions" className="stress-save-set">
        <Button type="button" size="sm" onClick={() => void saveSet()} disabled={running || !!savedSet}>{savedSet ? t('stress.savedAs', { name: savedSet }) : t('stress.saveSet')}</Button>
        <span className="muted">{savedSet ? t('stress.savedHint') : t('stress.saveHint')}</span>
      </div>
      <div className="stress-breakdowns">
        {[{ title: t('stress.byKind'), rows: report.byTarget }, { title: t('stress.byVaried'), rows: report.byDimension }].map(table => <div key={table.title} className="table-scroll" tabIndex={0}><RecordTable>
          <caption>{table.title}</caption>
          <thead><tr><th>{t('stress.group')}</th><th>{t('report.passRate')}</th><th>{t('eval.failed')}</th><th>{t('stress.conversations')}</th></tr></thead>
          <tbody>{table.rows.map(row => <tr key={row.label}><td>{row.label}</td><td><meter min={0} max={1} low={0.7} high={0.9} optimum={1} value={row.passed / row.total} aria-label={t('stress.groupRate', { group: row.label })} /> {passRate(row)}</td><td>{row.failed}</td><td>{row.total}</td></tr>)}</tbody>
        </RecordTable></div>)}
      </div>
    </>}
    {results.length > 0 && <section className="stress-results" aria-labelledby="stress-failures-title">
      <header><h3 id="stress-failures-title">{failures.length ? t('stress.toFix', { count: String(failures.length) }) : running ? t('stress.conversations') : t('stress.noFailures')}</h3>
        {saved > 0 && <LinkButton href="#training" size="sm" variant="quiet"><GraduationCap size={16} aria-hidden="true" />{tp('stress.trainOn', saved)}</LinkButton>}</header>
      <ol className="stress-list">{(failures.length || running ? (running ? results : failures) : []).map(row => <li key={row.id} className="stress-item">
        <div className="stress-badges">
          {row.outcome ? <Badge tone={OUTCOME[row.outcome].tone}>{OUTCOME[row.outcome].label}</Badge> : row.status === 'error' ? <Badge tone="error">{t('stress.error')}</Badge> : <Badge tone="running">{row.status === 'judging' ? t('stress.reviewing') : t('stress.talking')}</Badge>}
          <Badge tone={row.plan.target === 'decline' ? 'caution' : 'info'}>{row.plan.target === 'decline' ? t('stress.shouldDecline') : t('stress.shouldHelp')}</Badge>
          <small className="muted" dir="auto">{row.plan.dimension}: {row.plan.value}</small>
        </div>
        <div className="stress-transcript">{row.messages.map((m, i) => <p key={i} data-role={m.role} dir="auto"><strong>{m.role === 'user' ? t('stress.simUser') : name(target)}</strong>{m.content}</p>)}</div>
        {row.error && <p className="stress-reason">{row.error}</p>}
        {row.verdicts.filter(v => v.label !== 'pass').map(v => <p key={v.stance} className="stress-reason">{t(v.stance === 'strict' ? 'stress.strict' : 'stress.lenient', { reason: v.reason })}</p>)}
        {row.outcome && row.outcome !== 'pass' && <div className="stress-fix">
          {row.fix === undefined ? <div data-ui="actions"><Button type="button" size="sm" onClick={() => void writeFix(row)} disabled={running}>{t('stress.writeFix')}</Button></div>
            : <><MultilineControl label={t('stress.fixLabel')} rows={2} value={row.fix} onChange={e => setResults(current => current.map(r => r.id === row.id ? { ...r, fix: e.target.value } : r))} disabled={row.saved} />
              <div data-ui="actions"><Button type="button" size="sm" variant="primary" onClick={() => void saveFix(row)} disabled={row.saved || !row.fix.trim()}>{row.saved ? t('stress.fixSaved') : t('stress.saveFix')}</Button></div></>}
        </div>}
      </li>)}</ol>
    </section>}
  </Section>;
}
