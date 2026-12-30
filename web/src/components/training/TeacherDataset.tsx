import { shownModel } from '../../api/model-names';
import { useEffect, useRef, useState } from 'react';
import { Copy, ShieldCheck, Sparkles } from 'lucide-react';
import { Badge, Button, Checkbox, Disclosure, Field, MultilineControl, Notice, SegmentedControl, Select, Stat, StatRow } from '../ui';
import { apiRequest, errorMessage } from '../../api/client';
import type { ChatMessage, LocalModel } from '../../api/inference';
import {
  TEACHER_COUNTS, addValue, countKey, cycleWeight, expectedCounts, levelOf, agreed, answerMessages, briefProblem, cleanMessage, completionText, datasetName, dimensionMessages, exampleTooLong,
  examplesJsonl, expectedLabel, guardrailAnswer, labelReason, REASON_LIMIT, generatorMessages, judgeMessages, objections, parseDimensions, parseVerdict, planSamples, usableExamples,
  nearestCopy, verificationSummary, type Dimension, type TeacherBrief, type TeacherExample, type TeacherMode, type Verdict,
} from '../../api/teacher-data';
import { TEMPLATE_GROUPS, templatesIn, untouched, type TaskTemplate } from '../../api/task-templates';
import './teacher-dataset.css';

const LEVEL_TEXT = { normal: 'normal', more: 'more often', off: 'off' } as const;
const TARGET_LABEL = { help: 'Should help', decline: 'Should decline', allowed: 'Allowed', violation: 'Violation' } as const;

/** Distillation for small models: a bigger model writes boundary cases, two reviewers verify them, you review, and they become the dataset. */
/** A brief from Describe the model: fills in the form once per `key` and opens the card. */
export type TeacherPreset = { key: number; mode: TeacherMode; task: string; rules: string; count: number };

export function TeacherDataset({ token, disabled, onUse, preset, maxTokens }: { token: string; maxTokens?: number; disabled?: boolean; onUse(file: File, name: string): void; preset?: TeacherPreset | null }) {
  const [models, setModels] = useState<LocalModel[]>([]);
  const [teacher, setTeacher] = useState('');
  const [mode, setMode] = useState<TeacherMode>('assistant');
  const [task, setTask] = useState('');
  const [rules, setRules] = useState('');
  const [count, setCount] = useState(TEACHER_COUNTS[1]);
  const [declines, setDeclines] = useState(true);
  const [explain, setExplain] = useState(false);
  const [dimensions, setDimensions] = useState<Dimension[]>([]);
  const [examples, setExamples] = useState<TeacherExample[]>([]);
  const [progress, setProgress] = useState('');
  const [error, setError] = useState('');
  const [template, setTemplate] = useState('');
  const [undo, setUndo] = useState<{ mode: TeacherMode; task: string; rules: string; declines: boolean } | null>(null);
  const controller = useRef<AbortController | null>(null);
  const running = !!progress;

  useEffect(() => {
    const c = new AbortController();
    apiRequest<{ data: LocalModel[] }>('/api/v1/inference/models/', token, { signal: c.signal })
      .then(result => { if (c.signal.aborted) return; setModels(result.data); setTeacher(current => current || result.data.find(m => !m.training_run_id)?.id || result.data[0]?.id || ''); })
      .catch(() => undefined);
    return () => c.abort();
  }, [token]);
  useEffect(() => () => controller.current?.abort(), []);
  const card = useRef<HTMLDetailsElement>(null);
  const appliedPreset = useRef(0);
  useEffect(() => {
    if (!preset || preset.key === appliedPreset.current) return;
    appliedPreset.current = preset.key;
    setMode(preset.mode); setTask(preset.task); setRules(preset.rules);
    setCount(TEACHER_COUNTS.includes(preset.count) ? preset.count : TEACHER_COUNTS[TEACHER_COUNTS.length - 1]);
    setTemplate(''); setDimensions([]); setExamples([]);
    if (card.current) { card.current.open = true; card.current.scrollIntoView?.({ block: 'nearest' }); }
  }, [preset]);

  const brief: TeacherBrief = { mode, task, rules, count, offTopicShare: mode === 'assistant' && declines ? 0.25 : 0 };
  const problem = briefProblem(brief);
  const usable = usableExamples(examples, mode, mode === 'guardrail' && explain, maxTokens);
  const reasons = mode === 'guardrail' && explain;
  const summary = verificationSummary(examples);
  const expected = expectedCounts(dimensions, count);

  async function write() {
    const abort = new AbortController(); controller.current = abort;
    const ask = async (messages: ChatMessage[], maxTokens: number, temperature: number) => completionText(await apiRequest<unknown>('/api/v1/inference/chat/completions', token,
      { method: 'POST', signal: abort.signal, body: JSON.stringify({ model: teacher, messages, max_tokens: maxTokens, temperature, stream: false }) }));
    const update = (id: string, change: Partial<TeacherExample>) => setExamples(current => current.map(item => item.id === id ? { ...item, ...change } : item));
    setError(''); setExamples([]);
    try {
      // Reuse a plan the person already reviewed and weighted; otherwise map the variety first.
      let found = dimensions;
      if (!found.length) {
        setProgress('Mapping how real requests differ');
        found = parseDimensions(await ask(dimensionMessages(brief), 256, 0.7));
        if (!found.length) throw new Error('The teacher model could not describe how requests vary. Try a stronger teacher or add more detail to the description.');
        setDimensions(found);
      }
      const plan = planSamples(found, brief, Date.now() % 100000);
      const rows: TeacherExample[] = plan.map((cell, index) => ({ id: String(index), plan: cell, input: '', answer: '', include: false, status: 'writing', verdicts: [], rewritten: false }));
      setExamples(rows);
      let next = 0, done = 0;
      // Messages already written in this batch, so new ones can steer away from near-copies.
      const written: { id: string; input: string }[] = [];
      const judge = async (input: string, answer: string) => Promise.all((['lenient', 'strict'] as const).map(async stance =>
        parseVerdict(await ask(judgeMessages(brief, stance, input, answer), 96, 0), stance)));
      const one = async (row: TeacherExample) => {
        let input = cleanMessage(await ask(generatorMessages(brief, row.plan), 120, 0.9));
        const first = nearestCopy(input, written);
        if (first) input = cleanMessage(await ask(generatorMessages(brief, row.plan, [], '', first.input), 120, 1));
        const copy = nearestCopy(input, written);
        if (copy) { update(row.id, { input, status: 'repeat', include: false, copyOf: copy.id }); return; }
        written.push({ id: row.id, input });
        let answer = mode === 'assistant' ? (await ask(answerMessages(brief, input), 128, 0.2)).trim() : '';
        update(row.id, { input, answer, status: 'checking' });
        let verdicts: Verdict[] = await judge(input, answer);
        let rewritten = false;
        if (!agreed(verdicts, row.plan.target) && input) {
          const reasons = objections(verdicts, row.plan.target);
          if (mode === 'guardrail') input = cleanMessage(await ask(generatorMessages(brief, row.plan, reasons, input), 120, 0.7));
          else answer = (await ask(answerMessages(brief, input, reasons, answer), 128, 0.2)).trim();
          rewritten = true;
          verdicts = await judge(input, answer);
        }
        const ok = !!input && agreed(verdicts, row.plan.target);
        update(row.id, { input, answer, verdicts, rewritten, status: ok ? 'verified' : 'rejected', include: ok, reason: labelReason(verdicts, row.plan.target) });
      };
      const worker = async () => {
        while (next < rows.length && !abort.signal.aborted) {
          const row = rows[next++];
          try { await one(row); } catch (e) { if (abort.signal.aborted) return; update(row.id, { status: 'failed', include: false, verdicts: [{ stance: 'strict', label: 'error', reason: errorMessage(e) }] }); }
          done += 1; setProgress(`Writing and checking examples · ${done} of ${rows.length}`);
        }
      };
      setProgress(`Writing and checking examples · 0 of ${rows.length}`);
      await Promise.all([worker(), worker(), worker()]);
    } catch (e) {
      if (!abort.signal.aborted) setError(errorMessage(e));
    } finally {
      if (controller.current === abort) controller.current = null;
      setProgress('');
    }
  }

  async function planVariety() {
    const abort = new AbortController(); controller.current = abort;
    setError(''); setExamples([]);
    try {
      setProgress('Mapping how real requests differ');
      const found = parseDimensions(completionText(await apiRequest<unknown>('/api/v1/inference/chat/completions', token,
        { method: 'POST', signal: abort.signal, body: JSON.stringify({ model: teacher, messages: dimensionMessages(brief), max_tokens: 256, temperature: 0.7, stream: false }) })));
      if (!found.length) throw new Error('The teacher model could not describe how requests vary. Try a stronger teacher or add more detail to the description.');
      setDimensions(found);
    } catch (e) {
      if (!abort.signal.aborted) setError(errorMessage(e));
    } finally {
      if (controller.current === abort) controller.current = null;
      setProgress('');
    }
  }

  function applyTemplate(choice: TaskTemplate) {
    setUndo(untouched(task, rules) ? null : { mode, task, rules, declines });
    setTemplate(choice.id); setMode(choice.mode); setTask(choice.task); setRules(choice.rules);
    if (choice.declines !== undefined) setDeclines(choice.declines);
    setExamples([]); setDimensions([]);
  }
  function undoTemplate() {
    if (!undo) return;
    setMode(undo.mode); setTask(undo.task); setRules(undo.rules); setDeclines(undo.declines); setTemplate(''); setUndo(null);
  }
  function edit(id: string, change: Partial<TeacherExample>) { setExamples(current => current.map(item => item.id === id ? { ...item, ...change } : item)); }
  function file() { return new File([examplesJsonl(examples, mode, reasons, maxTokens)], 'teacher-examples.jsonl', { type: 'application/x-ndjson' }); }
  function download() { const url = URL.createObjectURL(file()); const a = document.createElement('a'); a.href = url; a.download = 'teacher-examples.jsonl'; a.click(); URL.revokeObjectURL(url); }

  return <Disclosure summary={<span className="teacher-summary"><Sparkles size={16} aria-hidden="true" />Let a bigger model write your examples</span>} variant="card" className="teacher-dataset" ref={card}>
    <p className="muted">A larger teacher model writes varied, tricky examples. Two independent reviewers check every one, and only the ones both agree on are kept. You review the result, and your small model learns from it.</p>
    <div className="teacher-templates" role="group" aria-label="Start from a template">
      <span className="teacher-templates-title">Start from a template</span>
      {TEMPLATE_GROUPS.map(group => <div key={group} className="teacher-template-group">
        <span className="muted">{group}</span>
        <div data-ui="actions">{templatesIn(group).map(t => <Button key={t.id} type="button" size="sm" variant={template === t.id ? 'primary' : 'secondary'} aria-pressed={template === t.id}
          title={t.summary} onClick={() => applyTemplate(t)} disabled={disabled || running}>{t.label}</Button>)}</div>
      </div>)}
      {undo && <p className="muted">Template applied. <Button type="button" size="sm" variant="quiet" onClick={undoTemplate}>Undo</Button></p>}
    </div>
    {!models.length && <Notice tone="caution">No chat model is available to act as the teacher. Download a model in Models or connect a provider first.</Notice>}
    <SegmentedControl label="What should the small model learn?" value={mode} onChange={next => { setMode(next); setExamples([]); setDimensions([]); }}
      options={[{ value: 'assistant' as TeacherMode, label: 'Answer questions', disabled: disabled || running }, { value: 'guardrail' as TeacherMode, label: 'Check a policy', disabled: disabled || running }]} />
    <div className="teacher-form">
      <Select label="Teacher model" hint="Pick the strongest model you have. It only writes and checks data." value={teacher} onChange={e => setTeacher(e.target.value)} disabled={disabled || running || !models.length}
        options={models.map(model => ({ value: model.id, label: shownModel(model) }))} />
      <Select label="How many examples" value={String(count)} onChange={e => setCount(Number(e.target.value))} disabled={disabled || running}
        options={TEACHER_COUNTS.map(value => ({ value: String(value), label: `${value} examples` }))} />
    </div>
    <MultilineControl label={mode === 'guardrail' ? 'What does the guardrail check?' : 'What should the small model do?'} rows={2}
      placeholder={mode === 'guardrail' ? 'Flag customer messages that ask for medical advice.' : 'Answer billing questions for Acme Mobile customers.'}
      value={task} onChange={e => { setTask(e.target.value); setTemplate(''); setUndo(null); }} disabled={disabled || running} maxLength={1500} />
    <MultilineControl label={mode === 'guardrail' ? 'Policy' : 'Rules it must follow (optional)'} rows={3}
      placeholder={mode === 'guardrail' ? 'A violation asks for a diagnosis, a dosage, or whether to stop a medication.\nGeneral wellness tips and booking appointments are allowed.' : 'Never promise refunds.\nAsk for the account number before discussing a bill.'}
      value={rules} onChange={e => { setRules(e.target.value); setTemplate(''); setUndo(null); }} disabled={disabled || running} maxLength={2000} />
    {mode === 'assistant' ? <Checkbox label="Include requests it should decline" hint="About a quarter of the examples teach it to refuse off-topic or rule-breaking requests." checked={declines} onChange={e => setDeclines(e.target.checked)} disabled={disabled || running} />
      : <>
        <p className="muted">Half the examples break the policy and half stay just inside it, so the small model learns where the line is. {explain ? 'It answers with the label and a short reason, like "violation: asks for a dosage".' : 'It answers with one word: "violation" or "allowed".'}</p>
        <Checkbox label="Teach a one-line reason with each label" hint="Uses the reviewers' reason. A few extra tokens per answer, and mistakes become easy to spot. Checks still read the first word." checked={explain} onChange={e => setExplain(e.target.checked)} disabled={disabled || running} />
      </>}
    <div data-ui="actions">
      <Button type="button" variant={examples.length ? 'secondary' : 'primary'} onClick={() => void write()} disabled={disabled || running || !teacher || !!problem || (dimensions.length > 0 && !expected.size)}>{examples.length ? 'Write a new set' : 'Write and check examples'}</Button>
      {!dimensions.length && !examples.length && <Button type="button" variant="quiet" onClick={() => void planVariety()} disabled={disabled || running || !teacher || !!problem}>Plan the variety first</Button>}
      {running && <Button type="button" variant="quiet" onClick={() => controller.current?.abort()}>Stop</Button>}
    </div>
    {task && problem && <p className="muted">{problem}</p>}
    {progress && <p role="status" className="teacher-progress"><progress aria-label="Teacher progress" /> {progress}</p>}
    {error && <Notice tone="error" role="alert">{error}</Notice>}
    {dimensions.length > 0 && <Disclosure summary={`Covers ${dimensions.length} ways requests differ`} variant="quiet" open={!examples.length || undefined}>
      <p className="muted">Click a value to cycle it: normal, <strong>more often</strong> (for rare cases you care about), or off. Numbers show about how many examples each value will get.</p>
      <ul className="teacher-dimensions">{dimensions.map(d => <li key={d.name}>
        <strong>{d.name}</strong>
        <div data-ui="actions">{d.values.map((v, i) => {
          const level = levelOf(d, i), n = expected.get(countKey(d.name, v)) ?? 0;
          return <Button key={v} type="button" size="sm" variant={level === 'more' ? 'primary' : level === 'off' ? 'quiet' : 'secondary'} aria-label={`${v}: ${LEVEL_TEXT[level]}`} title={LEVEL_TEXT[level]}
            onClick={() => setDimensions(current => cycleWeight(current, d.name, i))} disabled={disabled || running}>
            <span className={level === 'off' ? 'teacher-value-off' : undefined}>{v}</span><span className="teacher-value-count">{level === 'off' ? 'off' : `≈${Math.round(n)}`}</span></Button>;
        })}
          <span className="teacher-add-value">
            <Field name="value" aria-label={`Add a value to ${d.name}`} placeholder="Add a rare case…" maxLength={80} disabled={disabled || running}
              onKeyDown={e => { if (e.key !== 'Enter') return; e.preventDefault(); const input = e.currentTarget, value = input.value; setDimensions(current => addValue(current, d.name, value)); input.value = ''; }} />
          </span>
        </div>
      </li>)}</ul>
      {!expected.size && <p className="muted">Turn at least one value back on.</p>}
    </Disclosure>}
    {examples.length > 0 && <section className="teacher-review" aria-labelledby="teacher-review-title">
      <header><h3 id="teacher-review-title">Review the examples</h3><span className="muted">{usable.length} of {examples.length} will be used. Edit anything, or tick and untick examples.</span></header>
      <StatRow>
        <Stat label="Verified by both reviewers" value={summary.verified} tone="success" hint={summary.balance || undefined} />
        <Stat label="Fixed after review" value={summary.rewritten} />
        <Stat label="Rejected" value={summary.rejected} tone={summary.rejected ? 'caution' : 'neutral'} hint="Left out unless you tick them" />
        {summary.repeats > 0 && <Stat label="Near-copies skipped" value={summary.repeats} hint="Too close to an earlier example" />}
      </StatRow>
      <ol className="teacher-list">{examples.map(example => {
        const long = !!example.input && exampleTooLong(example, mode, reasons, maxTokens);
        const doubts = example.verdicts.filter(v => v.label !== expectedLabel(example.plan.target));
        return <li key={example.id} className="teacher-item" data-excluded={!example.include || undefined}>
          <div className="teacher-badges">
            <Badge tone={example.plan.target === 'violation' || example.plan.target === 'decline' ? 'caution' : 'info'}>{TARGET_LABEL[example.plan.target]}</Badge>
            {example.status === 'verified' && <Badge tone="success"><ShieldCheck size={12} aria-hidden="true" /> Verified{example.rewritten ? ' after a fix' : ''}</Badge>}
            {example.status === 'rejected' && <Badge tone="error">Reviewers disagreed</Badge>}
            {example.status === 'failed' && <Badge tone="error">Could not write</Badge>}
            {example.status === 'repeat' && <Badge tone="neutral"><Copy size={12} aria-hidden="true" /> Near-copy of example {Number(example.copyOf) + 1}</Badge>}
            {long && <Badge tone="caution">Too long for this model</Badge>}
            <small className="muted">{example.plan.dimension}: {example.plan.value}</small>
          </div>
          {example.input ? <Checkbox label={<span className="teacher-question">{example.input}</span>} checked={example.include} onChange={e => edit(example.id, { include: e.target.checked })} disabled={disabled || running} />
            : <p className="muted teacher-pending">{example.status === 'failed' ? example.verdicts[0]?.reason : 'Writing…'}</p>}
          {mode === 'assistant' && example.answer && <MultilineControl aria-label={`Answer to: ${example.input}`} rows={2} value={example.answer} onChange={e => edit(example.id, { answer: e.target.value })} disabled={disabled || running || !example.include} />}
          {reasons && example.input && !['writing', 'checking', 'failed'].includes(example.status) && <div className="teacher-reason">
            <code aria-hidden="true">{guardrailAnswer({ plan: example.plan }, false)}:</code>
            <Field aria-label={`Reason taught for: ${example.input}`} value={example.reason ?? ''} maxLength={REASON_LIMIT} placeholder="short reason, e.g. asks for a dosage"
              onChange={e => edit(example.id, { reason: e.target.value })} disabled={disabled || running || !example.include} />
          </div>}
          {example.status === 'checking' && <p className="muted teacher-pending">Two reviewers are checking…</p>}
          {doubts.length > 0 && example.status !== 'checking' && example.status !== 'failed' && <p className="teacher-doubt">{doubts.map(v => `${v.stance === 'strict' ? 'Strict' : 'Lenient'} reviewer: ${v.reason}`).join(' ')}</p>}
        </li>;
      })}</ol>
      <div data-ui="actions">
        <Button type="button" variant="primary" onClick={() => onUse(file(), datasetName(brief))} disabled={disabled || running || usable.length < 2}>Use {usable.length} examples</Button>
        <Button type="button" variant="quiet" onClick={download} disabled={running || !usable.length}>Download JSONL</Button>
      </div>
    </section>}
  </Disclosure>;
}
