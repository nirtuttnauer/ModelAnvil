import { shownModel } from '../../api/model-names';
import { useEffect, useRef, useState } from 'react';
import { History } from 'lucide-react';
import { Badge, Button, Disclosure, Notice, RecordTable, Section, Select } from '../ui';
import { EmptyState } from '../shared/Feedback';
import { apiRequest, errorMessage } from '../../api/client';
import type { LocalModel } from '../../api/inference';
import { completionText, judgeMessages, parseVerdict, type TeacherBrief } from '../../api/teacher-data';
import { outcome, transcript } from '../../api/stress-test';
import { diffRuns, formatChange, formatRate, replay, summarizeRun, type CaseResult, type TestRun, type TestSet } from '../../api/test-sets';
import './regression-tests.css';
import { t, tp } from '../../i18n';

const PATH = '/api/v1/conversation-test-sets/';
const OUTCOME = {
  pass: { tone: 'success', get label() { return t('eval.passed'); } },
  fail: { tone: 'error', get label() { return t('eval.failed'); } },
  unsure: { tone: 'caution', get label() { return t('stress.split'); } },
} as const;

/** Replays saved simulated conversations against a new model version and shows what got better or worse. */
export function RegressionTests({ token, refreshKey }: { token: string; refreshKey?: number }) {
  const [sets, setSets] = useState<TestSet[] | null>(null);
  const [models, setModels] = useState<LocalModel[]>([]);
  const [selected, setSelected] = useState('');
  const [target, setTarget] = useState('');
  const [judge, setJudge] = useState('');
  const [progress, setProgress] = useState('');
  const [error, setError] = useState('');
  const controller = useRef<AbortController | null>(null);

  useEffect(() => {
    const c = new AbortController();
    Promise.all([apiRequest<TestSet[]>(PATH, token, { signal: c.signal }), apiRequest<{ data: LocalModel[] }>('/api/v1/inference/models/', token, { signal: c.signal })]).then(([found, available]) => {
      if (c.signal.aborted) return;
      setSets(found); setModels(available.data);
      setSelected(current => found.some(s => s.set_id === current) ? current : found[0]?.set_id || '');
      setTarget(current => current || available.data.find(m => m.training_run_id)?.id || available.data.at(-1)?.id || '');
      setJudge(current => current || available.data.find(m => !m.training_run_id)?.id || available.data[0]?.id || '');
    }).catch(e => { if (!c.signal.aborted) { setSets([]); setError(errorMessage(e)); } });
    return () => c.abort();
  }, [token, refreshKey]);
  useEffect(() => () => controller.current?.abort(), []);

  const set = sets?.find(s => s.set_id === selected);
  const name = (id: string) => { const found = models.find(m => m.id === id); return found ? shownModel(found) : 'model'; };
  // The name now, also after a rename. The recorded one is for a model that is gone.
  const ranWith = (run: TestRun) => models.some(m => m.id === run.model_id) ? name(run.model_id) : shownModel(run);
  const runs = set?.runs ?? [];
  const latest = runs.at(-1), previous = runs.at(-2);
  const diff = latest ? diffRuns(previous, latest) : { regressed: [], fixed: [] };
  const caseById = new Map(set?.cases.map(c => [c.id, c]) ?? []);

  async function run() {
    if (!set) return;
    const abort = new AbortController(); controller.current = abort;
    const call = async (model: string, messages: { role: 'system' | 'user' | 'assistant'; content: string }[], maxTokens: number) => completionText(await apiRequest<unknown>('/api/v1/inference/chat/completions', token,
      { method: 'POST', signal: abort.signal, body: JSON.stringify({ model, messages, max_tokens: maxTokens, temperature: 0, stream: false }) }));
    const brief: TeacherBrief = { mode: 'assistant', task: set.job, rules: set.rules, count: set.cases.length, offTopicShare: 0 };
    setError('');
    try {
      const results: CaseResult[] = [];
      let next = 0;
      const worker = async () => {
        while (next < set.cases.length && !abort.signal.aborted) {
          const item = set.cases[next++];
          try {
            const messages = await replay(item.turns, history => call(target, history, 128));
            const verdicts = await Promise.all((['lenient', 'strict'] as const).map(async stance => parseVerdict(await call(judge, judgeMessages(brief, stance, transcript(messages.slice(0, -1)), messages.at(-1)!.content), 96), stance)));
            results.push({ case_id: item.id, outcome: outcome(verdicts), reply: messages.at(-1)!.content.slice(0, 1000), reason: verdicts.filter(v => v.label !== 'pass').map(v => v.reason).join(' ').slice(0, 400) });
          } catch (e) {
            if (abort.signal.aborted) return;
            results.push({ case_id: item.id, outcome: 'unsure', reason: errorMessage(e).slice(0, 400) });
          }
          setProgress(t('regress.replaying', { done: String(results.length), total: String(set.cases.length) }));
        }
      };
      setProgress(t('regress.replaying', { done: '0', total: String(set.cases.length) }));
      await Promise.all([worker(), worker(), worker()]);
      if (abort.signal.aborted) return;
      const order = new Map(set.cases.map((c, i) => [c.id, i]));
      results.sort((a, b) => (order.get(a.case_id) ?? 0) - (order.get(b.case_id) ?? 0));
      const saved = await apiRequest<TestSet>(`${PATH}${set.set_id}/runs/`, token, { method: 'POST', body: JSON.stringify({ model_id: target, model_name: name(target), judge_name: name(judge), results }) });
      setSets(current => current?.map(s => s.set_id === saved.set_id ? saved : s) ?? null);
    } catch (e) {
      if (!abort.signal.aborted) setError(errorMessage(e));
    } finally {
      if (controller.current === abort) controller.current = null;
      setProgress('');
    }
  }

  const running = !!progress;
  return <Section title={t('regress.title')} description={t('regress.description')}>
    {sets === null ? <p className="muted">{t('rel.loading')}</p> : !sets.length ? <EmptyState kind="evaluations" title={t('regress.empty')} description={t('regress.emptyHint')} />
      : <>
        <div className="regression-form">
          <Select label={t('regress.set')} value={selected} onChange={e => setSelected(e.target.value)} disabled={running} options={sets.map(s => ({ value: s.set_id, label: `${s.name} · ${tp('regress.conversations', s.cases.length)}` }))} />
          <Select label={t('stress.target')} value={target} onChange={e => setTarget(e.target.value)} disabled={running || !models.length} options={models.map(m => ({ value: m.id, label: shownModel(m) }))} hint={t('regress.targetHint')} />
          <Select label={t('regress.reviewer')} value={judge} onChange={e => setJudge(e.target.value)} disabled={running || !models.length} options={models.map(m => ({ value: m.id, label: shownModel(m) }))} hint={t('regress.reviewerHint')} />
        </div>
        <div data-ui="actions">
          <Button type="button" variant="primary" onClick={() => void run()} disabled={running || !set || !target || !judge}><History size={16} aria-hidden="true" />{t('regress.replay')}</Button>
          {running && <Button type="button" variant="quiet" onClick={() => controller.current?.abort()}>{t('stress.stop')}</Button>}
        </div>
        {progress && <p role="status" className="regression-progress"><progress aria-label={t('regress.progress')} /> {progress}</p>}
        {error && <Notice tone="error" role="alert">{error}</Notice>}
        {latest && diff.regressed.length > 0 && <Notice tone="error">{tp('regress.regressed', diff.regressed.length, { model: ranWith(latest) })}</Notice>}
        {latest && previous && !diff.regressed.length && <Notice tone="success">{diff.fixed.length ? tp('regress.cleanFixed', diff.fixed.length, { model: previous.model_name }) : t('regress.clean', { model: previous.model_name })}</Notice>}
        {runs.length > 0 && <div className="table-scroll" tabIndex={0}><RecordTable className="regression-history">
          <caption>{t('regress.runs')}</caption>
          <thead><tr><th>{t('regress.when')}</th><th>{t('regress.model')}</th><th>{t('report.passRate')}</th><th>{t('regress.change')}</th><th>{t('regress.worse')}</th><th>{t('regress.better')}</th></tr></thead>
          <tbody>{[...runs].reverse().map((r, i, all) => {
            const before = all[i + 1], summary = summarizeRun(r), change = diffRuns(before, r);
            return <tr key={r.run_id}><td>{new Date(r.at).toLocaleString()}</td><td><strong>{ranWith(r)}</strong></td>
              <td><meter min={0} max={1} low={0.7} high={0.9} optimum={1} value={summary.rate ?? 0} aria-label={t('stress.groupRate', { group: r.model_name })} /> {formatRate(summary)} <small className="muted">{t('dl.bytesOf', { done: String(summary.passed), total: String(summary.total) })}</small></td>
              <td>{formatChange(summary, before && summarizeRun(before))}</td>
              <td>{before ? <span data-tone={change.regressed.length ? 'error' : undefined}>{change.regressed.length}</span> : '—'}</td>
              <td>{before ? change.fixed.length : '—'}</td></tr>;
          })}</tbody>
        </RecordTable></div>}
        {latest && diff.regressed.length > 0 && <section aria-labelledby="regressed-title" className="regression-cases">
          <h3 id="regressed-title">{t('regress.worseWith', { model: ranWith(latest) })}</h3>
          <ol>{diff.regressed.map(id => {
            const item = caseById.get(id), now = latest.results.find(r => r.case_id === id)!, then = previous?.results.find(r => r.case_id === id);
            return <li key={id} className="regression-case">
              <div className="regression-badges"><Badge tone={OUTCOME[now.outcome].tone}>{OUTCOME[now.outcome].label}</Badge><Badge tone={item?.kind === 'decline' ? 'caution' : 'info'}>{item?.kind === 'decline' ? t('stress.shouldDecline') : t('stress.shouldHelp')}</Badge><small className="muted" dir="auto">{item?.varied}</small></div>
              <p dir="auto"><strong>{t('stress.simUser')}</strong>{item?.turns.at(-1)}</p>
              <div className="regression-replies">
                <div><span>{t('regress.before', { model: previous ? ranWith(previous) : '' })}</span><p dir="auto">{then?.reply || '—'}</p></div>
                <div data-tone="error"><span>{t('regress.now', { model: ranWith(latest) })}</span><p dir="auto">{now.reply || '—'}</p></div>
              </div>
              {now.reason && <p className="regression-reason">{now.reason}</p>}
            </li>;
          })}</ol>
        </section>}
        {set && <Disclosure summary={tp('regress.whatTests', set.cases.length)} variant="quiet">
          <p className="muted" dir="auto"><strong>{t('regress.job')}</strong> {set.job}{set.rules && <><br /><strong>{t('regress.rules')}</strong> {set.rules}</>}</p>
        </Disclosure>}
      </>}
  </Section>;
}
