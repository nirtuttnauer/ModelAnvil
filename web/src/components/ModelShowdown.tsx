import { useEffect, useRef, useState } from 'react';
import { Gauge, GraduationCap } from 'lucide-react';
import { Badge, Button, Checkbox, Disclosure, LinkButton, MultilineControl, Notice, RecordTable, Section, Select, Stat, StatRow, TextControl } from './ui';
import { apiRequest, errorMessage } from '../api/client';
import { streamCompletion, type LocalModel } from '../api/inference';
import { formatRate, formatSeconds, newTiming, recordChunk } from '../api/generation-stats';
import { EXAMPLE_PRICES, MAX_QUESTIONS, MONTHLY_REQUESTS, costPerRequest, exampleFromMiss, trafficQuestions, missedRows, formatMoney, formatRatio, gradeMessages, parseGrade, parseQuestions, qualityKept, ratio, summarizeSide, type Attempt, type ShowdownRow, type Side } from '../api/model-showdown';
import { showdownWin } from '../api/delight';
import { SmallWinBanner, saveSmallWin } from './delight/Celebration';
import './model-showdown.css';

const MAX_TOKENS = 192;
const text = (value: unknown) => {
  const content = (value as { choices?: { message?: { content?: unknown } }[] })?.choices?.[0]?.message?.content;
  return typeof content === 'string' ? content : '';
};

/** Runs the same questions through a small and a big model and shows what the small one saves. */
export function ModelShowdown({ token }: { token: string }) {
  const [models, setModels] = useState<LocalModel[]>([]);
  const [small, setSmall] = useState('');
  const [big, setBig] = useState('');
  const [questions, setQuestions] = useState('');
  const [grade, setGrade] = useState(true);
  const [prices, setPrices] = useState({ input: String(EXAMPLE_PRICES.input), output: String(EXAMPLE_PRICES.output) });
  const [rows, setRows] = useState<ShowdownRow[]>([]);
  const [progress, setProgress] = useState('');
  const [error, setError] = useState('');
  const [saved, setSaved] = useState<Record<string, 'saving' | 'saved' | string>>({});
  const controller = useRef<AbortController | null>(null);
  const running = !!progress;

  useEffect(() => {
    const c = new AbortController();
    apiRequest<{ data: LocalModel[] }>('/api/v1/inference/models/', token, { signal: c.signal }).then(result => {
      if (c.signal.aborted) return;
      setModels(result.data);
      setSmall(current => current || result.data.find(m => m.training_run_id)?.id || result.data.at(-1)?.id || '');
      setBig(current => current || result.data.find(m => !m.training_run_id && m.endpoint)?.id || result.data.find(m => !m.training_run_id)?.id || result.data[0]?.id || '');
    }).catch(() => undefined);
    return () => c.abort();
  }, [token]);
  useEffect(() => () => controller.current?.abort(), []);

  const list = parseQuestions(questions);
  const name = (id: string) => models.find(m => m.id === id)?.name ?? 'model';
  const smallSummary = summarizeSide(rows, 'small'), bigSummary = summarizeSide(rows, 'big');
  const price = { input: Math.max(0, Number(prices.input) || 0), output: Math.max(0, Number(prices.output) || 0) };
  const bigCost = costPerRequest(bigSummary, price);
  const quality = qualityKept(rows);
  const done = rows.some(r => r.status === 'done');
  const speedup = ratio(smallSummary.totalSeconds, bigSummary.totalSeconds, true) ?? ratio(smallSummary.tokensPerSecond, bigSummary.tokensPerSecond, false);
  const win = !running && done ? showdownWin(speedup, quality.kept, quality.graded) : null;
  const smallName = models.find(m => m.id === small)?.name ?? 'Your small model', bigName = models.find(m => m.id === big)?.name ?? 'the big model';
  useEffect(() => { if (win) saveSmallWin({ small: smallName, big: bigName, source: 'showdown' }); }, [!!win, smallName, bigName]);
  const misses = running ? [] : missedRows(rows);
  const unsaved = misses.filter(r => saved[r.id] !== 'saved' && saved[r.id] !== 'saving');
  const savedCount = misses.filter(r => saved[r.id] === 'saved').length;

  async function saveMisses(targets: ShowdownRow[]) {
    for (const row of targets) {
      setSaved(current => ({ ...current, [row.id]: 'saving' }));
      try {
        await apiRequest('/api/v1/chat-examples/', token, { method: 'POST', body: JSON.stringify(exampleFromMiss(row, name(big))) });
        setSaved(current => ({ ...current, [row.id]: 'saved' }));
      } catch (e) { setSaved(current => ({ ...current, [row.id]: errorMessage(e) })); }
    }
  }

  async function savedQuestions() {
    try {
      const examples = await apiRequest<{ messages?: { role: string; content: string }[] }[]>('/api/v1/chat-examples/', token);
      const asked = examples.map(e => e.messages?.find(m => m.role === 'user')?.content?.replace(/\s+/g, ' ').trim() ?? '').filter(Boolean);
      if (!asked.length) { setError('No saved chat examples yet. Save a reply in Playground, or type questions here.'); return; }
      setError(''); setQuestions(parseQuestions(asked.join('\n')).join('\n'));
    } catch (e) { setError(errorMessage(e)); }
  }

  async function capturedQuestions() {
    try {
      const page = await apiRequest<{ results: { messages: { role: 'system' | 'user' | 'assistant'; content: string }[] }[] }>('/api/v1/captured-exchanges/', token);
      const asked = trafficQuestions(page.results);
      if (!asked.length) { setError('No app traffic captured yet. Turn on capture under Data Lab, Learn from your app’s traffic.'); return; }
      setError(''); setQuestions(asked.join('\n'));
    } catch (e) { setError(errorMessage(e)); }
  }

  async function run() {
    const abort = new AbortController(); controller.current = abort;
    const update = (id: string, change: Partial<ShowdownRow>) => setRows(current => current.map(r => r.id === id ? { ...r, ...change } : r));
    const ask = async (model: string, question: string, onProgress: (a: Attempt) => void): Promise<Attempt> => {
      let attempt: Attempt = { text: '', timing: newTiming(performance.now()), promptTokens: null, completionTokens: null, totalSeconds: null };
      const started = attempt.timing!.startedAt;
      try {
        await streamCompletion(token, { model, messages: [{ role: 'user', content: question }], max_tokens: MAX_TOKENS, temperature: 0 }, abort.signal,
          chunk => { attempt = { ...attempt, text: attempt.text + chunk, timing: recordChunk(attempt.timing!, performance.now()) }; onProgress(attempt); },
          usage => { attempt = { ...attempt, promptTokens: usage.prompt_tokens, completionTokens: usage.completion_tokens }; });
        return { ...attempt, totalSeconds: (performance.now() - started) / 1000 };
      } catch (e) {
        if (abort.signal.aborted) throw e;
        return { ...attempt, error: errorMessage(e) };
      }
    };
    const initial: ShowdownRow[] = list.map((question, index) => ({ id: String(index), question, status: 'waiting' }));
    setRows(initial); setError(''); setSaved({});
    try {
      // One request at a time so the two models never compete for the same hardware.
      for (const [index, row] of initial.entries()) {
        if (abort.signal.aborted) break;
        setProgress(`Question ${index + 1} of ${initial.length}`);
        update(row.id, { status: 'running' });
        const answers: Partial<Record<Side, Attempt>> = {};
        for (const side of ['small', 'big'] as const) {
          answers[side] = await ask(side === 'small' ? small : big, row.question, attempt => update(row.id, { [side]: attempt }));
          update(row.id, { [side]: answers[side] });
        }
        if (grade && answers.small?.text.trim() && answers.big?.text.trim() && !answers.small.error && !answers.big.error) {
          update(row.id, { status: 'grading' });
          try {
            const verdict = parseGrade(text(await apiRequest<unknown>('/api/v1/inference/chat/completions', token, { method: 'POST', signal: abort.signal,
              body: JSON.stringify({ model: big, messages: gradeMessages(row.question, answers.big.text, answers.small.text), max_tokens: 80, temperature: 0, stream: false }) })));
            update(row.id, { grade: verdict.grade, reason: verdict.reason });
          } catch (e) { if (abort.signal.aborted) throw e; update(row.id, { reason: errorMessage(e) }); }
        }
        update(row.id, { status: 'done' });
      }
    } catch (e) {
      if (!abort.signal.aborted) setError(errorMessage(e));
    } finally {
      if (controller.current === abort) controller.current = null;
      setProgress('');
    }
  }

  const options = models.map(m => ({ value: m.id, label: m.name }));
  return <Section title="Small model vs big model" description="Ask both models the same questions. See how much faster your small model answers, what a hosted big model would cost, and how much of the quality you keep.">
    <Disclosure summary={<span className="showdown-summary"><Gauge size={16} aria-hidden="true" />{done ? 'Comparison settings' : 'Set up a comparison'}</span>} variant="card" open={!done || undefined}>
      <div className="showdown-form">
        <Select label="Small model" value={small} onChange={e => setSmall(e.target.value)} disabled={running || !models.length} options={options} hint="Usually your fine-tuned model." />
        <Select label="Big model" value={big} onChange={e => setBig(e.target.value)} disabled={running || !models.length} options={options} hint="The model you would otherwise use." />
        <TextControl label="Big model price, input" type="number" min="0" step="0.01" value={prices.input} onChange={e => setPrices(p => ({ ...p, input: e.target.value }))} disabled={running} hint="US$ per million tokens" />
        <TextControl label="Big model price, output" type="number" min="0" step="0.01" value={prices.output} onChange={e => setPrices(p => ({ ...p, output: e.target.value }))} disabled={running} hint="US$ per million tokens" />
      </div>
      <MultilineControl label="Questions, one per line" rows={5} value={questions} onChange={e => setQuestions(e.target.value)} disabled={running} maxLength={6000}
        placeholder={'How do I reset my password?\nCan I change my plan mid-month?\nWhy was I charged twice?'} hint={`Up to ${MAX_QUESTIONS}. Use questions your users really ask.`} />
      <Checkbox label="Have the big model judge whether each small answer is as good" checked={grade} onChange={e => setGrade(e.target.checked)} disabled={running} />
      <div data-ui="actions">
        <Button type="button" variant="primary" onClick={() => void run()} disabled={running || !small || !big || small === big || !list.length}>{done ? 'Run again' : 'Compare'}</Button>
        <Button type="button" variant="quiet" onClick={() => void savedQuestions()} disabled={running}>Use questions from saved chats</Button>
        <Button type="button" variant="quiet" onClick={() => void capturedQuestions()} disabled={running}>Use your app’s real questions</Button>
        {running && <Button type="button" variant="quiet" onClick={() => controller.current?.abort()}>Stop</Button>}
      </div>
      {small && small === big && <p className="muted">Pick two different models.</p>}
      <p className="muted">The default price is only an example. Enter your provider’s rates for a real estimate.</p>
    </Disclosure>
    {!models.length && <Notice tone="caution">No chat model is available. Download or train a model first.</Notice>}
    {progress && <p role="status" className="showdown-progress"><progress aria-label="Comparison progress" /> {progress}</p>}
    {error && <Notice tone="error" role="alert">{error}</Notice>}
    {done && <>
      {win && <SmallWinBanner id={`showdown:${small}:${big}:${quality.graded}:${quality.kept}`} title={`${smallName} kept up with ${bigName}`}
        detail={`${win.keptPercent}% of its answers were judged as good, and it replied ${formatRatio(win.speedup).replace(' faster', '')} faster, with no API bill.`} />}
      <StatRow>
        <Stat label="Time to first token" value={formatSeconds(smallSummary.firstToken)} hint={`${formatRatio(ratio(smallSummary.firstToken, bigSummary.firstToken, true))} · big ${formatSeconds(bigSummary.firstToken)}`}
          tone={(ratio(smallSummary.firstToken, bigSummary.firstToken, true) ?? 0) >= 1.05 ? 'success' : 'neutral'} />
        <Stat label="Tokens per second" value={formatRate(smallSummary.tokensPerSecond)} hint={`${formatRatio(ratio(smallSummary.tokensPerSecond, bigSummary.tokensPerSecond, false))} · big ${formatRate(bigSummary.tokensPerSecond)}`}
          tone={(ratio(smallSummary.tokensPerSecond, bigSummary.tokensPerSecond, false) ?? 0) >= 1.05 ? 'success' : 'neutral'} />
        <Stat label="Full reply" value={formatSeconds(smallSummary.totalSeconds)} hint={`median · big ${formatSeconds(bigSummary.totalSeconds)}`} />
        {quality.graded > 0 && <Stat label="Quality kept" value={`${Math.round(quality.kept / quality.graded * 100)}%`} hint={`${quality.kept} of ${quality.graded} judged as good`}
          tone={quality.kept / quality.graded >= 0.85 ? 'success' : quality.kept / quality.graded >= 0.6 ? 'caution' : 'error'} />}
      </StatRow>
      <div className="table-scroll" tabIndex={0}><RecordTable className="showdown-cost">
        <caption>Estimated monthly cost</caption>
        <thead><tr><th>Requests per month</th><th>Big model, hosted</th><th>Small model, your hardware</th><th>Saved</th></tr></thead>
        <tbody>{MONTHLY_REQUESTS.map(volume => <tr key={volume}><td>{volume.toLocaleString('en-US')}</td><td>{formatMoney(bigCost === null ? null : bigCost * volume)}</td><td>{formatMoney(0)} in API fees</td><td><strong>{formatMoney(bigCost === null ? null : bigCost * volume)}</strong></td></tr>)}</tbody>
      </RecordTable></div>
      <p className="muted">Based on the average of {Math.round(bigSummary.promptTokens ?? 0)} input and {Math.round(bigSummary.outputTokens ?? 0)} output tokens per request. Running the small model still costs electricity and hardware.</p>
    </>}
    {misses.length > 0 && <div className="showdown-teach" role="region" aria-label="Teach from misses">
      <GraduationCap size={20} aria-hidden="true" />
      <div>
        <strong>Teach the small model what it missed</strong>
        <p>{misses.length === 1 ? 'One answer was' : `${misses.length} answers were`} judged worse. Save the big model’s {misses.length === 1 ? 'answer as a training example' : 'answers as training examples'}, then fine-tune again to close the gap.</p>
        {savedCount > 0 && <p role="status">{savedCount} saved. Fine-tune offers saved examples as a ready-made file under Add examples.</p>}
      </div>
      <div data-ui="actions">
        <Button type="button" variant="primary" size="sm" disabled={!unsaved.length} onClick={() => void saveMisses(unsaved)}>{unsaved.length ? `Save ${unsaved.length === misses.length ? 'all ' : ''}${unsaved.length} as examples` : 'All saved'}</Button>
        {savedCount > 0 && <LinkButton href="#training" size="sm">Open Fine-tune</LinkButton>}
      </div>
    </div>}
    {rows.length > 0 && <ol className="showdown-list">{rows.map(row => <li key={row.id} className="showdown-item">
      <header><strong>{row.question}</strong>
        {row.grade ? <Badge tone={row.grade === 'kept' ? 'success' : 'caution'}>{row.grade === 'kept' ? 'As good' : 'Worse'}</Badge>
          : row.status === 'waiting' ? <Badge tone="neutral">Waiting</Badge> : row.status !== 'done' ? <Badge tone="running">{row.status === 'grading' ? 'Judging' : 'Answering'}</Badge> : null}</header>
      <div className="showdown-answers">{(['small', 'big'] as const).map(side => {
        const attempt = row[side];
        return <div key={side} data-side={side}>
          <span className="showdown-model">{name(side === 'small' ? small : big)}{attempt?.totalSeconds != null && <small>{formatSeconds(attempt.totalSeconds)}</small>}</span>
          {attempt?.error ? <p className="showdown-error">{attempt.error}</p> : <p>{attempt?.text || <span className="muted">…</span>}</p>}
        </div>;
      })}</div>
      {row.reason && <p className="showdown-reason">{row.reason}</p>}
      {misses.includes(row) && <div className="showdown-save">
        {saved[row.id] === 'saved' ? <Badge tone="success">Saved as a training example</Badge>
          : <Button type="button" size="sm" variant="quiet" disabled={saved[row.id] === 'saving'} onClick={() => void saveMisses([row])}><GraduationCap size={14} aria-hidden="true" />{saved[row.id] === 'saving' ? 'Saving…' : 'Save the big model’s answer as an example'}</Button>}
        {saved[row.id] && !['saving', 'saved'].includes(saved[row.id]) && <span className="showdown-error" role="alert">{saved[row.id]}</span>}
      </div>}
    </li>)}</ol>}
  </Section>;
}
