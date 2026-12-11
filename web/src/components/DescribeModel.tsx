import { useEffect, useRef, useState } from 'react';
import { ArrowRight, Check, LoaderCircle, PenLine, Sparkles, UserRound, Wand2 } from 'lucide-react';
import { Badge, Button, Card, MultilineControl, Notice, SegmentedControl, Select, TextControl } from './ui';
import { errorMessage } from '../api/client';
import {
  SPEC_DEVICES, SPEC_EXAMPLES, SPEC_TASKS, draftSpec, formatSize, guessedFields, minutesRange, parseLabels, sizeChoices,
  type ModelSpec, type SpecDevice, type SpecDraft, type SpecField, type SpecPlan, type SpecTask,
} from '../api/model-spec';
import { t, type MessageKey } from '../i18n';
import './describe-model.css';

const EXAMPLES = ['triage', 'extract', 'guard'] as const;

/** Describe it, get a model: a paragraph becomes an editable spec and the plan that builds it. Changes nothing until applied. */
export function DescribeModel({ token, disabled, onApply }: {
  token: string; disabled?: boolean; onApply(brief: SpecPlan['teacher_brief'], spec: ModelSpec): void;
}) {
  const [text, setText] = useState('');
  const [draft, setDraft] = useState<SpecDraft | null>(null);
  const [spec, setSpec] = useState<ModelSpec | null>(null);
  const [labels, setLabels] = useState('');
  const [busy, setBusy] = useState<'' | 'drafting' | 'replanning'>('');
  const [error, setError] = useState('');
  const [applied, setApplied] = useState(false);
  const generation = useRef(0);
  const edited = useRef(false);

  async function read(description: string) {
    const id = ++generation.current;
    setBusy('drafting'); setError(''); setApplied(false);
    try {
      const result = await draftSpec(token, { description });
      if (id !== generation.current) return;
      edited.current = false;
      setDraft(result); setSpec(result.spec); setLabels(result.spec.labels.join(', '));
    } catch (e) { if (id === generation.current) setError(errorMessage(e)); }
    finally { if (id === generation.current) setBusy(''); }
  }

  // Edits re-plan after a short pause, so the steps, base model and time always match the form.
  useEffect(() => {
    if (!spec || !edited.current) return;
    const id = ++generation.current;
    const timer = setTimeout(async () => {
      setBusy('replanning'); setError('');
      try {
        const result = await draftSpec(token, { spec });
        if (id === generation.current) setDraft(current => current ? { ...result, assumptions: current.assumptions } : result);
      } catch (e) { if (id === generation.current) setError(errorMessage(e)); }
      finally { if (id === generation.current) setBusy(''); }
    }, 350);
    return () => clearTimeout(timer);
  }, [spec, token]);

  function change(next: Partial<ModelSpec>) {
    edited.current = true; setApplied(false);
    setSpec(current => current ? { ...current, ...next } : current);
    setDraft(current => current ? { ...current, assumptions: current.assumptions.filter(item => !(item.field in next)) } : current);
  }

  const guessed = guessedFields(draft?.assumptions || []);
  const plan = draft?.plan;
  const mark = (field: SpecField) => guessed.has(field) ? <Badge tone="caution" className="describe-guessed">{t('describe.guessed')}</Badge> : null;
  const label = (key: MessageKey, field: SpecField) => <span className="describe-label">{t(key)}{mark(field)}</span>;
  const listField = spec?.task === 'extraction' ? 'describe.fields' : 'describe.labels';

  return <Card tone="accent" padded className="describe-model" aria-labelledby="describe-model-title" aria-busy={!!busy}>
    <header className="describe-head">
      <span className="describe-icon" aria-hidden="true"><Wand2 size={18} /></span>
      <div>
        <h2 id="describe-model-title">{t('describe.title')}</h2>
        <p className="muted">{t('describe.intro')}</p>
      </div>
    </header>
    {!spec && <form className="describe-form" onSubmit={event => { event.preventDefault(); void read(text); }}>
      <MultilineControl label={t('describe.label')} hint={t('describe.hint')} value={text} rows={3} maxLength={2000} dir="auto"
        onChange={event => setText(event.target.value)} disabled={disabled || !!busy} />
      <div className="describe-examples" role="group" aria-label={t('describe.try')}>
        <span className="muted">{t('describe.try')}</span>
        {EXAMPLES.map(key => <button key={key} type="button" className="describe-chip" disabled={disabled || !!busy}
          onClick={() => { const value = t(`describe.example.${key}` as MessageKey); setText(value); void read(value); }}>{t(`describe.exampleName.${key}` as MessageKey)}</button>)}
      </div>
      <div data-ui="actions"><Button type="submit" variant="primary" disabled={disabled || !!busy || text.trim().length < 12}>
        {busy === 'drafting' ? <LoaderCircle size={16} aria-hidden="true" className="describe-spin" /> : <Sparkles size={16} aria-hidden="true" />}{busy === 'drafting' ? t('describe.drafting') : t('describe.draft')}</Button></div>
    </form>}
    {error && <Notice tone="error" role="alert">{error}</Notice>}
    {spec && <>
      <blockquote className="describe-quote" dir="auto">{spec.description}
        <Button type="button" size="sm" variant="quiet" onClick={() => { setText(spec.description); setSpec(null); setDraft(null); setApplied(false); }} disabled={disabled}><PenLine size={14} aria-hidden="true" />{t('describe.edit')}</Button>
      </blockquote>
      <div className="describe-columns">
        <section className="describe-spec" aria-labelledby="describe-spec-title">
          <h3 id="describe-spec-title">{t('describe.spec')}</h3>
          {guessed.size > 0 && <p className="describe-note">{t('describe.guessedNote')}</p>}
          <div className="describe-fields">
            <TextControl label={t('describe.name')} value={spec.name} maxLength={48} className="mono"
              onChange={event => change({ name: event.target.value.toLowerCase().replace(/[^a-z0-9-]/g, '-') })} disabled={disabled} />
            <Select label={label('describe.task', 'task')} value={spec.task} disabled={disabled}
              onChange={event => change({ task: event.target.value as SpecTask, metric: ({ classification: 'label', guardrail: 'label', extraction: 'json_match', chat: 'token_f1' } as const)[event.target.value as SpecTask] })}
              options={SPEC_TASKS.map(value => ({ value, label: t(`describe.task.${value}` as MessageKey) }))} />
            {spec.task !== 'chat' && <TextControl label={label(listField, 'labels')} hint={t('describe.labelsHint')} value={labels} dir="auto" disabled={disabled}
              onChange={event => { setLabels(event.target.value); change({ labels: parseLabels(event.target.value) }); }} />}
            <TextControl label={label('describe.language', 'language')} value={spec.language} maxLength={40} disabled={disabled} onChange={event => change({ language: event.target.value })} />
            <Select label={label('describe.size', 'parameters')} value={String(spec.parameters)} disabled={disabled} onChange={event => change({ parameters: Number(event.target.value) })}
              options={sizeChoices(spec.parameters).map(value => ({ value: String(value), label: t('describe.sizeOption', { size: formatSize(value) }) }))} />
            <Select label={t('describe.exampleCount')} value={String(spec.examples)} disabled={disabled} onChange={event => change({ examples: Number(event.target.value) as ModelSpec['examples'] })}
              options={SPEC_EXAMPLES.map(value => ({ value: String(value), label: String(value) }))} />
            <TextControl label={t('describe.latency')} hint={t('describe.latencyHint')} inputMode="numeric" value={spec.latency_ms ?? ''} disabled={disabled}
              onChange={event => { const value = Number(event.target.value.replace(/\D/g, '')); change({ latency_ms: value > 0 ? value : null }); }} />
          </div>
          <div className="describe-device">
            <span className="describe-label">{t('describe.device')}{mark('device')}</span>
            <SegmentedControl<SpecDevice> label={t('describe.device')} value={spec.device} onChange={device => change({ device })}
              options={SPEC_DEVICES.map(value => ({ value, label: t(`describe.device.${value}` as MessageKey), disabled }))} />
          </div>
          <p className="describe-metric"><span className="muted">{t('describe.metric')}</span> {t(`describe.metric.${spec.metric}` as MessageKey)}</p>
        </section>
        {plan && <section className="describe-plan" aria-labelledby="describe-plan-title" aria-live="polite">
          <header>
            <h3 id="describe-plan-title">{t('describe.plan')}</h3>
            {busy === 'replanning' && <span className="muted describe-status" role="status"><LoaderCircle size={14} aria-hidden="true" className="describe-spin" />{t('describe.replanning')}</span>}
          </header>
          <p className="describe-base"><strong>{t('describe.base', { model: plan.base_model.name })}</strong>
            {plan.advice && <span className="muted">{(() => { const range = minutesRange(plan.advice.minutes); return t(range.unit === 'hours' ? 'describe.timeHours' : 'describe.timeMinutes', { low: range.low, high: range.high }); })()}</span>}</p>
          {plan.warnings.map(warning => <Notice tone="caution" as="p" key={warning}>{warning}</Notice>)}
          <ol className="describe-steps">
            {plan.steps.map((step, index) => <li key={step.id} data-human={!step.automatic || undefined}>
              <span className="describe-step-number" aria-hidden="true">{step.automatic ? index + 1 : <UserRound size={14} />}</span>
              <div><span className="describe-step-title">{step.title}</span>{!step.automatic && <Badge tone="info">{t('describe.needsYou')}</Badge>}<p>{step.detail}</p></div>
            </li>)}
          </ol>
          <p className="muted describe-today">{t('describe.today')}</p>
        </section>}
      </div>
      {applied ? <Notice tone="success" role="status" className="describe-applied"><Check size={16} aria-hidden="true" />{t('describe.applied')}</Notice>
        : <div data-ui="actions"><Button type="button" variant="primary" size="lg" disabled={disabled || !plan || !!busy}
          onClick={() => { if (plan) { onApply(plan.teacher_brief, spec); setApplied(true); } }}>{t('describe.start')} <ArrowRight size={16} aria-hidden="true" /></Button></div>}
    </>}
  </Card>;
}
