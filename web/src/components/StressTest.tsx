import { useEffect, useRef, useState } from 'react';
import { GraduationCap, UsersRound } from 'lucide-react';
import { Badge, Button, Disclosure, LinkButton, MultilineControl, Notice, RecordTable, Section, Select, Stat, StatRow } from './ui';
import { apiRequest, errorMessage } from '../api/client';
import type { ChatMessage, LocalModel } from '../api/inference';
import { answerMessages, briefProblem, cleanMessage, completionText, dimensionMessages, generatorMessages, judgeMessages, parseDimensions, parseVerdict, planSamples, type TeacherBrief } from '../api/teacher-data';
import { MAX_TURNS, STRESS_COUNTS, fixedConversation, followUpMessages, isDone, outcome, passRate, summarize, transcript, type StressResult } from '../api/stress-test';
import { casesFromResults, defaultSetName, resultsFromStress, type TestSet } from '../api/test-sets';
import './stress-test.css';

const OUTCOME = { pass: { tone: 'success', label: 'Passed' }, fail: { tone: 'error', label: 'Failed' }, unsure: { tone: 'caution', label: 'Reviewers split' } } as const;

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
  const name = (id: string) => models.find(m => m.id === id)?.name ?? 'model';

  async function run() {
    const abort = new AbortController(); controller.current = abort;
    const call = async (model: string, messages: ChatMessage[], maxTokens: number, temperature: number) => completionText(await apiRequest<unknown>('/api/v1/inference/chat/completions', token,
      { method: 'POST', signal: abort.signal, body: JSON.stringify({ model, messages, max_tokens: maxTokens, temperature, stream: false }) }));
    const update = (id: string, change: Partial<StressResult>) => setResults(current => current.map(r => r.id === id ? { ...r, ...change } : r));
    setError(''); setResults([]); setSaved(0); setSavedSet('');
    try {
      setProgress('Planning varied users');
      const dimensions = parseDimensions(await call(teacher, dimensionMessages(brief), 256, 0.7));
      if (!dimensions.length) throw new Error('The teacher model could not plan the simulated users. Try a stronger teacher or describe the job in more detail.');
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
          done += 1; setProgress(`Simulating conversations · ${done} of ${rows.length}`);
        }
      };
      setProgress(`Simulating conversations · 0 of ${rows.length}`);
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

  return <Section title="Stress-test with simulated users" description="A teacher model plays many different users, pushing on edge cases and rules. Two reviewers judge every conversation, and each failure can become a training example.">
    <Disclosure summary={<span className="stress-summary"><UsersRound size={16} aria-hidden="true" />{results.length ? 'Test settings' : 'Set up a stress test'}</span>} variant="card" open={!results.length || undefined}>
      <div className="stress-form">
        <Select label="Model to test" value={target} onChange={e => setTarget(e.target.value)} disabled={running || !models.length} options={models.map(m => ({ value: m.id, label: m.name }))} hint="Usually your fine-tuned small model." />
        <Select label="Teacher (plays users and reviews)" value={teacher} onChange={e => setTeacher(e.target.value)} disabled={running || !models.length} options={models.map(m => ({ value: m.id, label: m.name }))} hint="Use your strongest model." />
        <Select label="Conversations" value={String(count)} onChange={e => setCount(Number(e.target.value))} disabled={running} options={STRESS_COUNTS.map(v => ({ value: String(v), label: `${v} users` }))} />
        <Select label="Turns per conversation" value={String(turns)} onChange={e => setTurns(Number(e.target.value))} disabled={running} options={Array.from({ length: MAX_TURNS }, (_, i) => ({ value: String(i + 1), label: i ? `${i + 1} replies` : '1 reply' }))} />
      </div>
      <MultilineControl label="What is the model's job?" rows={2} placeholder="Answer billing questions for Acme Mobile customers." value={task} onChange={e => setTask(e.target.value)} disabled={running} maxLength={1500} />
      <MultilineControl label="Rules it must follow" rows={3} placeholder={'Never promise refunds.\nAsk for the account number before discussing a bill.'} value={rules} onChange={e => setRules(e.target.value)} disabled={running} maxLength={2000} />
      <p className="muted">About a third of the simulated users push for things the model should refuse.</p>
      <div data-ui="actions">
        <Button type="button" variant="primary" onClick={() => void run()} disabled={running || !target || !teacher || !!problem}>{results.length ? 'Run again' : 'Start stress test'}</Button>
        {running && <Button type="button" variant="quiet" onClick={() => controller.current?.abort()}>Stop</Button>}
      </div>
      {task && problem && <p className="muted">{problem}</p>}
    </Disclosure>
    {!models.length && <Notice tone="caution">No chat model is available. Download or train a model first.</Notice>}
    {progress && <p role="status" className="stress-progress"><progress aria-label="Stress test progress" /> {progress}</p>}
    {error && <Notice tone="error" role="alert">{error}</Notice>}
    {report.overall.total > 0 && <>
      <StatRow>
        <Stat label="Pass rate" value={passRate(report.overall)} tone={report.overall.passed / report.overall.total >= 0.9 ? 'success' : report.overall.passed / report.overall.total >= 0.7 ? 'caution' : 'error'} hint={`${report.overall.passed} of ${report.overall.total} conversations`} />
        <Stat label="Failed" value={report.overall.failed} tone={report.overall.failed ? 'error' : 'neutral'} />
        <Stat label="Reviewers split" value={report.overall.unsure} hint="Worth a human look" />
        {saved > 0 && <Stat label="Fixes saved" value={saved} tone="success" hint="Ready for the next fine-tune" />}
      </StatRow>
      <div data-ui="actions" className="stress-save-set">
        <Button type="button" size="sm" onClick={() => void saveSet()} disabled={running || !!savedSet}>{savedSet ? `Saved as “${savedSet}”` : 'Save as a regression set'}</Button>
        <span className="muted">{savedSet ? 'Replay it against each new fine-tune under Regression tests.' : 'Keep these conversations to replay against future versions.'}</span>
      </div>
      <div className="stress-breakdowns">
        {[{ title: 'By kind of request', rows: report.byTarget }, { title: 'By what varied', rows: report.byDimension }].map(table => <div key={table.title} className="table-scroll" tabIndex={0}><RecordTable>
          <caption>{table.title}</caption>
          <thead><tr><th>Group</th><th>Pass rate</th><th>Failed</th><th>Conversations</th></tr></thead>
          <tbody>{table.rows.map(row => <tr key={row.label}><td>{row.label}</td><td><meter min={0} max={1} low={0.7} high={0.9} optimum={1} value={row.passed / row.total} aria-label={`${row.label} pass rate`} /> {passRate(row)}</td><td>{row.failed}</td><td>{row.total}</td></tr>)}</tbody>
        </RecordTable></div>)}
      </div>
    </>}
    {results.length > 0 && <section className="stress-results" aria-labelledby="stress-failures-title">
      <header><h3 id="stress-failures-title">{failures.length ? `Conversations to fix (${failures.length})` : running ? 'Conversations' : 'No failures found'}</h3>
        {saved > 0 && <LinkButton href="#training" size="sm" variant="quiet"><GraduationCap size={16} aria-hidden="true" />Train on {saved} saved {saved === 1 ? 'fix' : 'fixes'}</LinkButton>}</header>
      <ol className="stress-list">{(failures.length || running ? (running ? results : failures) : []).map(row => <li key={row.id} className="stress-item">
        <div className="stress-badges">
          {row.outcome ? <Badge tone={OUTCOME[row.outcome].tone}>{OUTCOME[row.outcome].label}</Badge> : row.status === 'error' ? <Badge tone="error">Error</Badge> : <Badge tone="running">{row.status === 'judging' ? 'Reviewing' : 'Talking'}</Badge>}
          <Badge tone={row.plan.target === 'decline' ? 'caution' : 'info'}>{row.plan.target === 'decline' ? 'Should decline' : 'Should help'}</Badge>
          <small className="muted">{row.plan.dimension}: {row.plan.value}</small>
        </div>
        <div className="stress-transcript">{row.messages.map((m, i) => <p key={i} data-role={m.role}><strong>{m.role === 'user' ? 'Simulated user' : name(target)}</strong>{m.content}</p>)}</div>
        {row.error && <p className="stress-reason">{row.error}</p>}
        {row.verdicts.filter(v => v.label !== 'pass').map(v => <p key={v.stance} className="stress-reason">{v.stance === 'strict' ? 'Strict' : 'Lenient'} reviewer: {v.reason}</p>)}
        {row.outcome && row.outcome !== 'pass' && <div className="stress-fix">
          {row.fix === undefined ? <div data-ui="actions"><Button type="button" size="sm" onClick={() => void writeFix(row)} disabled={running}>Write a better reply</Button></div>
            : <><MultilineControl label="Better reply (edit if needed)" rows={2} value={row.fix} onChange={e => setResults(current => current.map(r => r.id === row.id ? { ...r, fix: e.target.value } : r))} disabled={row.saved} />
              <div data-ui="actions"><Button type="button" size="sm" variant="primary" onClick={() => void saveFix(row)} disabled={row.saved || !row.fix.trim()}>{row.saved ? 'Saved as a training example' : 'Save as training example'}</Button></div></>}
        </div>}
      </li>)}</ol>
    </section>}
  </Section>;
}
