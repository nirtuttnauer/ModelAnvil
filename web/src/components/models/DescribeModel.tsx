import { shownBuild } from '../../api/model-names';
import { useEffect, useRef, useState } from 'react';
import { ArrowRight, Check, LoaderCircle, Moon, PenLine, Sparkles, UserRound, Wand2 } from 'lucide-react';
import { Badge, Button, Card, Checkbox, MultilineControl, Notice, Radio, Select, StatusBadge, TextControl } from '../ui';
import { TeacherChoice } from './TeacherChoice';
import { buildHash, outcomeKey, fittingTests, listTestVersions, listBuilds, listTeachers, startBuild, type BuildDetail, type BuildSummary, type TeacherChoice as LocalModel, type TestVersion } from '../../api/model-builds';
import { listBuiltModels, modelHash, type BuiltModel } from '../../api/built-models';
import { buildWords, languageName } from '../../api/build-words';
import { errorMessage } from '../../api/client';
import {
  DESCRIPTION_EXAMPLES, acceptedDifferences, SPEC_EXAMPLES, SPEC_TASKS, SPEC_TEST_CASES, TASK_METRIC, THIS_COMPUTER, differences, differencesKey, draftSpec, formatSize, guessedFields,
  minutesRange, stayTime, parseLabels, type ModelSpec, type SpecDraft, type SpecField, type SpecPlan, type SpecRequest, type SpecTask,
} from '../../api/model-spec';
import { blockingCheck, editExamples, mergedLabels, saveExamples, type ExamplesChange } from '../../api/build-examples';
import { useTrainingFile } from '../training/TrainingFileStep';
import { ChooseExamples, ExamplesPanel } from './OwnExamples';
import { t, type MessageKey } from '../../i18n';
import './describe-model.css';

/** Languages with a recorded build, each with its own describe.evidenceNote text. */
const RECORDED_LANGUAGES = new Set(['English', 'Spanish', 'German', 'Hebrew']);
/** The three ways into a build. All lead to the same plan and the same start button. */
const START_WAYS = ['example', 'file', 'describe'] as const;
type StartWay = typeof START_WAYS[number];

/** "You asked for a phone" beside "Runs on this computer". */
function requestWords(item: Exclude<SpecRequest, { code: 'labels' }>, model: string): { asked: string; real: string } {
  if (item.code === 'model_size') return { asked: t('describe.sizeOption', { size: formatSize(item.requested) }), real: t('describe.realSize', { model, size: formatSize(item.actual) }) };
  if (item.code === 'device') return { asked: t('describe.askedDevice', { device: t(`describe.device.${item.requested}` as MessageKey) }), real: t('describe.realDevice') };
  return { asked: t('describe.askedSpeed', { ms: item.requested }), real: t('describe.realSpeed') };
}

/** Describe it, get a model: a paragraph becomes an editable spec and the plan that builds it. Changes nothing until applied. */
export function DescribeModel({ token, disabled, onApply, onStarted, initialText }: {
  token: string; disabled?: boolean;
  /** Hand the plan to the step-by-step training beside this form. Without it, that way is not offered. */
  onApply?(brief: SpecPlan['teacher_brief'], spec: ModelSpec): void;
  /** Used by the first-run guide: asks how to start, and hands over the build instead of opening the page of its model. */
  onStarted?(build: BuildDetail): void;
  /** A description written elsewhere (the Overview hero): fills the box and drafts it once. */
  initialText?: string;
}) {
  const [text, setText] = useState('');
  const [draft, setDraft] = useState<SpecDraft | null>(null);
  const [spec, setSpec] = useState<ModelSpec | null>(null);
  const [labels, setLabels] = useState('');
  const [busy, setBusy] = useState<'' | 'drafting' | 'replanning'>('');
  // A start that failed says so beside its button; the top of this long page may be out of sight.
  const [{ error, starting }, setProblem] = useState({ error: '', starting: false });
  const setError = (error: string, starting = false) => setProblem({ error, starting });
  const [applied, setApplied] = useState(false);
  const generation = useRef(0);
  const edited = useRef(false);
  const [review, setReview] = useState(true);
  const [tests, setTests] = useState<TestVersion[]>([]);
  const [testVersion, setTestVersion] = useState('');
  const [deploy, setDeploy] = useState(true);
  const [accepted, setAccepted] = useState('');
  const [local, setLocal] = useState<LocalModel[] | null>(null);
  const [teacher, setTeacher] = useState('');
  // The person's own examples: the dataset version in use, and the versions before each change so it can be undone.
  const [own, setOwn] = useState<{ id: string | number; before: { id: string | number; labels: string[] }[] } | null>(null);
  const [saved, setSaved] = useState('');
  const [mappingJson, setMappingJson] = useState('');
  const [labelsKept, setLabelsKept] = useState('');
  const source = useTrainingFile({ token, mappingJson, setMappingJson, setError });
  const [way, setWay] = useState<StartWay>('example');
  // Models already built here, so a person can say that this is the next version of one.
  const [built, setBuilt] = useState<BuiltModel[]>([]);
  const [nextOf, setNextOf] = useState('');
  const [recent, setRecent] = useState<BuildSummary[]>([]);

  useEffect(() => {
    const controller = new AbortController();
    listBuilds(token, controller.signal).then(rows => { if (!controller.signal.aborted) setRecent(rows.slice(0, 3)); }).catch(() => undefined);
    return () => controller.abort();
  }, [token]);

  const hasSpec = !!spec;
  // The server refuses a name without a letter or digit, so say it beside the field and hold the plan and the start.
  const named = !spec || /[\p{L}\p{N}]/u.test(spec.name);
  useEffect(() => {
    if (!hasSpec) return;
    const controller = new AbortController();
    listTeachers(token, controller.signal).then(rows => { if (!controller.signal.aborted) setLocal(rows.filter(row => row.owned_by !== 'external-provider')); }).catch(() => undefined);
    listBuiltModels(token, controller.signal).then(page => { if (!controller.signal.aborted) setBuilt(page.results); }).catch(() => undefined);
    listTestVersions(token, controller.signal).then(rows => { if (!controller.signal.aborted) setTests(rows); }).catch(() => undefined);
    return () => controller.abort();
  }, [token, hasSpec]);

  async function build() {
    if (!spec || !ready) return;
    setBusy('drafting'); setError('');
    try { const started = await startBuild(token, spec, { review: review ? 'me' : 'skip', deploy: deploy && !preview ? 'if_better' : 'never', ...(unmet.length ? { accept_differences: acceptedDifferences(plan) } : {}), ...(needsTeacher ? { teacher_model: writer } : {}), ...(own ? { dataset_revision: own.id } : {}), ...(usedTest ? { test_version: usedTest.id } : {}), ...(parent ? { model: parent.model_id } : {}) });
      if (onStarted) onStarted(started); else window.location.hash = modelHash(started.model.id, started.model.version); }
    catch (e) { setError(errorMessage(e) || t('build.startFailed'), true); }
    finally { setBusy(''); }
  }

  // Draft a description handed over from Overview once per text, so a re-render does not draft it again.
  const handedOver = useRef('');
  useEffect(() => {
    const description = initialText?.trim();
    if (!description || description === handedOver.current) return;
    handedOver.current = description;
    setSpec(null); setDraft(null); setText(description);
    setOwn(null);
    void read(description, null);
  }, [initialText]);

  const outside = (draft?.teachers || []).filter(item => item.where === 'outside');
  // With nobody outside to ask, this computer is the only answer. Otherwise the person has to pick.
  // A pick that is no longer offered counts as no pick, so the form never shows one teacher and sends another.
  const chosen = teacher === THIS_COMPUTER || outside.some(item => item.id === teacher) || local?.some(model => model.id === teacher) ? teacher : '';
  const writer = chosen || (draft && !outside.length ? THIS_COMPUTER : '');
  // The person's own rows can be enough. Then nobody writes anything, so there is nothing to ask.
  const needsTeacher = !(own && draft?.examples && !draft.examples.split.teacher);
  const ready = !needsTeacher || !!writer;
  // The plan names the teacher and says whether the build deploys, so it follows both choices.
  const usedTest = spec ? fittingTests(tests, spec).find(test => test.id === testVersion) : undefined;
  // A shared name never joins two models by itself. The person says whether this is the next version.
  const namesakes = spec ? built.filter(item => item.task === spec.task && [item.name, item.app_name].some(name => name.trim().toLowerCase() === spec.name.trim().toLowerCase())) : [];
  const parent = namesakes.find(item => item.model_id === nextOf);
  const choices = { deploy: deploy ? 'if_better' as const : 'never' as const, ...(chosen ? { teacher_model: chosen } : {}), ...(usedTest ? { test_version: usedTest.id } : {}) };

  async function read(description: string, examples: string | number | null) {
    const id = ++generation.current;
    setBusy('drafting'); setError(''); setApplied(false);
    // Every new description asks again who writes its examples.
    setTeacher('');
    try {
      const result = await draftSpec(token, { description, deploy: choices.deploy, ...(examples ? { dataset_revision: examples } : {}) });
      if (id !== generation.current) return;
      edited.current = false;
      setDraft(result); setSpec(result.spec); setLabels(result.spec.labels.join(', '));
    } catch (e) { if (id === generation.current) setError(errorMessage(e)); }
    finally { if (id === generation.current) setBusy(''); }
  }

  /** Save the chosen file as a dataset when there is one, then read the description together with it. */
  async function start(description: string) {
    let examples = own?.id ?? null;
    if (!own && source.file) {
      setBusy('drafting'); setError('');
      try { examples = await saveExamples(token, source.file, source.mapping); }
      catch (e) { setError(errorMessage(e)); setBusy(''); return; }
    } else if (!own && saved) examples = Number(saved);
    setOwn(own ?? (examples ? { id: examples, before: [] } : null)); setLabelsKept('');
    await read(description, examples);
  }

  /** Build from another version of the examples (or none), with the labels that go with it. */
  function useVersion(next: typeof own, labels?: string[]) {
    setOwn(next); setLabelsKept('');
    if (labels) { setLabels(labels.join(', ')); change({ labels }); } else change({});
  }
  async function changeExamples(update: ExamplesChange) {
    if (!own || !spec) return;
    setBusy('replanning'); setError('');
    try {
      const made = await editExamples(token, String(draft?.examples?.source.revision_id ?? own.id), update);
      useVersion({ id: made.source.revision_id, before: [...own.before, { id: own.id, labels: spec.labels }] }, 'merge' in update ? mergedLabels(spec.labels, update.merge) : undefined);
    } catch (e) { setError(errorMessage(e)); } finally { setBusy(''); }
  }
  function undoExamples() {
    const last = own?.before.at(-1);
    if (own && last) useVersion({ id: last.id, before: own.before.slice(0, -1) }, last.labels);
  }
  function chooseAgain() { source.change(null); setSaved(''); setOwn(null); if (spec) setText(spec.description); setSpec(null); setDraft(null); setApplied(false); }

  function startWith(next: StartWay) {
    setWay(next); setError('');
    if (next !== 'file') { source.change(null); setSaved(''); setOwn(null); }
  }

  // Edits re-plan after a short pause, so the steps, base model and time always match the form.
  useEffect(() => {
    if (!spec || !edited.current || !named) return;
    const id = ++generation.current;
    const timer = setTimeout(async () => {
      setBusy('replanning'); setError('');
      try {
        const result = await draftSpec(token, { spec, ...choices, ...(own ? { dataset_revision: own.id } : {}) });
        if (id === generation.current) setDraft(current => current ? { ...result, assumptions: current.assumptions } : result);
      } catch (e) { if (id === generation.current) setError(errorMessage(e)); }
      finally { if (id === generation.current) setBusy(''); }
    }, 350);
    return () => clearTimeout(timer);
  }, [spec, token, chosen, deploy, own, usedTest?.id]);

  function change(next: Partial<ModelSpec>) {
    edited.current = true; setApplied(false);
    setSpec(current => current ? { ...current, ...next } : current);
    setDraft(current => current ? { ...current, assumptions: current.assumptions.filter(item => !(item.field in next)) } : current);
  }

  const guessed = guessedFields(draft?.assumptions || []);
  const plan = draft?.plan;
  const preview = plan?.support.level === 'preview';
  const unmet = differences(plan);
  const asked = (plan?.comparison || []).filter(item => item.status !== 'met').filter(item => item.code !== 'labels');
  const examples = own ? draft?.examples ?? null : null;
  const sorting = spec?.task === 'classification' || spec?.task === 'guardrail';
  // Labels are settled in the examples panel; the checkbox covers the other differences.
  const settled = !examples?.difference || labelsKept === examples.difference.actual;
  const others = unmet.filter(item => item.code !== 'labels');
  const confirmed = !others.length || accepted === differencesKey(plan);
  const blocked = blockingCheck(examples);
  const fileLabels = examples?.labels.map(item => item.label) ?? [];
  const pickTask = (task: SpecTask) => {
    const found = own && !spec?.labels.length && (task === 'classification' || task === 'guardrail') && fileLabels.length <= 12 ? fileLabels : null;
    if (found) setLabels(found.join(', '));
    change({ task, metric: TASK_METRIC[task], ...(found ? { labels: found } : {}) });
  };
  const previewJob = (task: SpecTask) => !!draft?.preview_jobs?.includes(task);
  const taskLabel = (task: SpecTask) => previewJob(task) ? t('describe.taskPreview', { task: t(`describe.task.${task}` as MessageKey) }) : t(`describe.task.${task}` as MessageKey);
  const mark = (field: SpecField) => guessed.has(field) ? <Badge tone="caution" className="describe-guessed">{t('describe.guessed')}</Badge> : null;
  const label = (key: MessageKey, field: SpecField) => <span className="describe-label">{t(key)}{mark(field)}</span>;
  const listField = spec?.task === 'extraction' ? 'describe.fields' : 'describe.labels';

  const chooseExamples = own ? <Notice tone="info" className="own-changed"><span>{t('own.report')}</span><Button type="button" size="sm" variant="quiet" onClick={chooseAgain}>{t('own.choose')}</Button></Notice>
    : <ChooseExamples token={token} source={source} saved={saved} onSaved={setSaved} disabled={disabled || !!busy || source.inspecting} />;
  const content = <>
    {!onStarted && !spec && recent.length > 0 && <section className="describe-recent" aria-labelledby="describe-recent-title">
      <h3 id="describe-recent-title">{t('build.recent')}</h3>
      <ul>{recent.map(item => <li key={item.build_id}><a className="describe-recent-item" href={buildHash(item.build_id)}>
        <span>{shownBuild(item, recent)}</span><StatusBadge status={item.status} tone={item.status === 'waiting' ? 'caution' : undefined} label={t(`build.status.${item.status}` as MessageKey)} />
        {item.verdict && <span className="muted">{t(item.evaluation ? outcomeKey(item.evaluation) : `build.verdict.${item.verdict}` as MessageKey)}</span>}</a></li>)}</ul>
    </section>}
    {!spec && <form className="describe-form" onSubmit={event => { event.preventDefault(); void start(text); }}>
      {onStarted && <fieldset className="describe-ways" disabled={disabled || !!busy}>
        <legend>{t('start.ways')}</legend>
        {START_WAYS.map(value => <Radio key={value} name="start-way" checked={way === value} onChange={() => startWith(value)} label={t(`start.way.${value}`)} hint={t(`start.way.${value}.hint`)} />)}
      </fieldset>}
      {onStarted && way === 'example' && <div className="describe-ask-choices" role="group" aria-label={t('start.way.example')}>
        {DESCRIPTION_EXAMPLES.map(key => <button key={key} type="button" className="describe-ask-choice" disabled={disabled || !!busy}
          onClick={() => { const value = t(`describe.example.${key}` as MessageKey); setText(value); void start(value); }}>
          <span className="describe-step-title">{t(`describe.exampleName.${key}` as MessageKey)}</span><span className="muted">{t(`describe.example.${key}` as MessageKey)}</span></button>)}
      </div>}
      {onStarted && way === 'file' && chooseExamples}
      {(!onStarted || way !== 'example') && <><MultilineControl label={t('describe.label')} hint={t('describe.hint')} value={text} rows={3} maxLength={2000} dir="auto"
        onChange={event => setText(event.target.value)} disabled={disabled || !!busy} />
      {!onStarted && <div className="describe-examples" role="group" aria-label={t('describe.try')}>
        <span className="muted">{t('describe.try')}</span>
        {DESCRIPTION_EXAMPLES.map(key => <button key={key} type="button" className="describe-chip" disabled={disabled || !!busy}
          onClick={() => { const value = t(`describe.example.${key}` as MessageKey); setText(value); if (own || source.file || saved) return; void start(value); }}>{t(`describe.exampleName.${key}` as MessageKey)}</button>)}
      </div>}
      {!onStarted && chooseExamples}
      <div data-ui="actions"><Button type="submit" variant="primary" disabled={disabled || !!busy || text.trim().length < 12 || (!!onStarted && way === 'file' && !own && !source.file && !saved) || (!own && !!source.file && !source.ready)}>
        {busy === 'drafting' ? <LoaderCircle size={16} aria-hidden="true" className="describe-spin" /> : <Sparkles size={16} aria-hidden="true" />}{busy === 'drafting' ? t(source.file && !own ? 'own.saving' : 'describe.drafting') : t('describe.draft')}</Button></div></>}
      {onStarted && way === 'example' && busy === 'drafting' && <p className="muted describe-status" role="status"><LoaderCircle size={14} aria-hidden="true" className="describe-spin" />{t('describe.drafting')}</p>}
    </form>}
    {error && !(starting && spec) && <Notice tone="error" role="alert">{error}</Notice>}
    {spec && <>
      <blockquote className="describe-quote" dir="auto">{spec.description}
        <Button type="button" size="sm" variant="quiet" onClick={() => { setText(spec.description); setSpec(null); setDraft(null); setApplied(false); }} disabled={disabled}><PenLine size={14} aria-hidden="true" />{t('describe.edit')}</Button>
      </blockquote>
      {examples && <ExamplesPanel report={examples} sorting={sorting} disabled={disabled || !!busy} canUndo={!!own?.before.length} labelsKept={settled}
        onChange={update => void changeExamples(update)} onUndo={undoExamples} onRemove={() => { source.change(null); setSaved(''); useVersion(null); }} onReplace={chooseAgain}
        onUseFile={fileLabels.length <= 12 ? () => { setLabels(fileLabels.join(', ')); change({ labels: fileLabels }); } : undefined}
        onUseText={() => setLabelsKept(examples.difference?.actual ?? '')} />}
      {!spec.task ? <section className="describe-ask" aria-labelledby="describe-ask-title">
        <h3 id="describe-ask-title">{t('describe.askTask')}</h3>
        <p className="muted">{t('describe.askTaskHint')}</p>
        <div className="describe-ask-choices">
          {SPEC_TASKS.map(task => <button key={task} type="button" className="describe-ask-choice" disabled={disabled} onClick={() => pickTask(task)}>
            <span className="describe-step-title">{t(`describe.task.${task}` as MessageKey)}</span>{previewJob(task) && <Badge tone="caution">{t('describe.preview')}</Badge>}
            <span className="muted">{t(`describe.askTask.${task}` as MessageKey)}</span></button>)}
        </div>
      </section> : <>
      <div className="describe-columns">
        <section className="describe-spec" aria-labelledby="describe-spec-title">
          <h3 id="describe-spec-title">{t('describe.spec')}</h3>
          {guessed.size > 0 && <p className="describe-note">{t('describe.guessedNote')}</p>}
          <div className="describe-fields">
            <TextControl label={t('describe.name')} value={spec.name} maxLength={48} dir="auto" error={named ? undefined : t('describe.nameProblem')}
              onChange={event => change({ name: event.target.value })} disabled={disabled} />
            <Select label={label('describe.task', 'task')} value={spec.task} disabled={disabled}
              onChange={event => pickTask(event.target.value as SpecTask)}
              options={SPEC_TASKS.map(value => ({ value, label: taskLabel(value) }))} />
            {spec.task !== 'chat' && <TextControl label={label(listField, 'labels')} hint={t('describe.labelsHint')} value={labels} dir="auto" disabled={disabled}
              onChange={event => { setLabels(event.target.value); change({ labels: parseLabels(event.target.value) }); }} />}
            <TextControl label={label('describe.language', 'language')} value={spec.language} maxLength={40} disabled={disabled} onChange={event => change({ language: event.target.value })} />
            {!own && <Select label={t('describe.exampleCount')} value={String(spec.examples)} disabled={disabled} onChange={event => change({ examples: Number(event.target.value) as ModelSpec['examples'] })}
              options={SPEC_EXAMPLES.map(value => ({ value: String(value), label: String(value) }))} />}
            <Select label={t('describe.testCount')} hint={t(own && !usedTest ? 'own.testHint' : 'describe.testCountHint')} value={String(spec.test_cases)} disabled={disabled || !!usedTest} onChange={event => change({ test_cases: Number(event.target.value) as ModelSpec['test_cases'] })}
              options={SPEC_TEST_CASES.map(value => ({ value: String(value), label: String(value) }))} />
            <TextControl label={t('describe.latency')} hint={t('describe.latencyHint')} inputMode="numeric" value={spec.latency_ms ?? ''} disabled={disabled}
              onChange={event => { const value = Number(event.target.value.replace(/\D/g, '')); change({ latency_ms: value > 0 ? value : null }); }} />
          </div>
          {plan && <dl className="describe-facts">
            <div><dt>{t('describe.factModel')}</dt><dd>{t('describe.realSize', { model: plan.base_model.name, size: formatSize(plan.base_model.parameters) })}</dd></div>
            <div><dt>{t('describe.factPlace')}</dt><dd>{t('describe.factPlaceValue')}</dd></div>
            <div><dt>{t('describe.metric')}</dt><dd>{preview ? t('describe.metric.none') : t(`describe.metric.${spec.metric}` as MessageKey)}</dd></div>
          </dl>}
          {plan && <Notice tone={plan.language.level === 'not_tested' ? 'caution' : 'info'} as="p" className="describe-language">
            <strong>{t(`describe.evidence.${plan.language.level}` as MessageKey, { language: languageName(plan.language.language, true) })}</strong>{' '}
            {t(`describe.evidenceNote.${RECORDED_LANGUAGES.has(plan.language.language) ? plan.language.language : 'not_tested'}` as MessageKey)}
            {plan.language.message_characters ? ` ${t(own ? 'own.messageRoom' : 'describe.messageRoom', { count: plan.language.message_characters })}` : ''}</Notice>}
        </section>
        {plan && <section className="describe-plan" aria-labelledby="describe-plan-title" aria-live="polite">
          <header>
            <h3 id="describe-plan-title">{t('describe.plan')}</h3>
            {busy === 'replanning' && <span className="muted describe-status" role="status"><LoaderCircle size={14} aria-hidden="true" className="describe-spin" />{t('describe.replanning')}</span>}
          </header>
          <p className="describe-base"><strong>{t('describe.base', { model: plan.base_model.name })}</strong>
            {examples && <span>{t(examples.split.fixed_test ? 'own.planRowsFixed' : 'own.planRows', { used: examples.split.train + examples.split.test, total: examples.split.file_rows, train: examples.split.train, test: examples.split.test })}</span>}
            {examples && examples.split.teacher > 0 && <span>{t('own.planTeacher', { count: examples.split.teacher })}</span>}
            {plan.writing && !own && <span>{(() => { const range = minutesRange(plan.writing.minutes);
              return t(`describe.writing${plan.writing.test ? '' : 'Only'}${range.unit === 'hours' ? 'Hours' : 'Minutes'}` as MessageKey, { training: plan.writing.training, test: plan.writing.test, low: range.low, high: range.high }); })()}</span>}
            {plan.advice && <span className="muted">{(() => { const range = minutesRange(plan.advice.minutes); return t(range.unit === 'hours' ? 'describe.timeHours' : 'describe.timeMinutes', { low: range.low, high: range.high }); })()}</span>}</p>
          {preview && <Notice tone="caution" as="p"><strong>{t('describe.previewTitle')}</strong>{' '}{t(`describe.previewReason.${spec.task}` as MessageKey)}</Notice>}
          {plan.warnings.map(warning => <Notice tone="caution" as="p" key={warning}>{buildWords(warning)}</Notice>)}
          <ol className="describe-steps">
            {plan.steps.map((step, index) => <li key={step.id} data-human={!step.automatic || undefined}>
              <span className="describe-step-number" aria-hidden="true">{step.automatic ? index + 1 : <UserRound size={14} />}</span>
              <div><span className="describe-step-title">{buildWords(step.title)}</span>{!step.automatic && <Badge tone="info">{t('describe.needsYou')}</Badge>}<p>{buildWords(step.detail)}</p></div>
            </li>)}
          </ol>
          {!own && onApply && <p className="muted describe-today">{t('describe.today')}</p>}
        </section>}
      </div>
      {applied ? <Notice tone="success" role="status" className="describe-applied"><Check size={16} aria-hidden="true" />{t('describe.applied')}</Notice>
        : <div className="describe-launch">
          <p className="muted">{t(preview ? 'build.startHintPreview' : own ? usedTest ? 'own.startHintFixed' : 'own.startHint' : 'build.startHint')}</p>
          {plan && asked.length > 0 && <section className="describe-differences" aria-labelledby="describe-differences-title">
            <h3 id="describe-differences-title">{t(others.length ? 'describe.differencesTitle' : 'describe.notPromisedTitle')}</h3>
            <ul>{asked.map(item => { const words = requestWords(item, plan.base_model.name); return <li key={item.code} data-status={item.status}>
              <span className="muted">{t('describe.youAsked', { asked: words.asked })}</span><strong>{words.real}</strong></li>; })}</ul>
            {others.length > 0 && <Checkbox label={t('describe.acceptDifferences')} checked={confirmed} disabled={disabled || !!busy}
              onChange={event => setAccepted(event.target.checked ? differencesKey(plan) : '')} />}
          </section>}
          {namesakes.length > 0 && <Select label={t('built.sameNameChoice')} hint={t('built.sameNameHint', { name: spec.name })} value={parent?.model_id ?? ''} disabled={disabled || !!busy} onChange={event => setNextOf(event.target.value)}
            options={[{ value: '', label: t('built.separate') }, ...namesakes.map(item => ({ value: item.model_id, label: t('built.nextOf', { name: item.name, version: (item.latest?.version ?? 0) + 1 }) }))]} />}
          {needsTeacher && <TeacherChoice value={writer} local={local} localTerms={draft?.teachers?.find(item => item.where === 'this_computer')?.model_terms} outside={outside} disabled={disabled} onChange={value => { edited.current = true; setTeacher(value); }} />}
          {spec && fittingTests(tests, spec).length > 0 && <Select label={t('build.test')} hint={t(own ? 'own.testChoiceHint' : 'build.testHint')} value={usedTest?.id ?? ''} disabled={disabled || !!busy} onChange={event => { edited.current = true; setTestVersion(event.target.value); }}
            options={[{ value: '', label: t(own ? 'own.testFromRows' : 'build.testNew') }, ...fittingTests(tests, spec).map(test => ({ value: test.id, label: t('build.testOption', { name: test.model, version: test.version, cases: test.cases, count: test.used }) }))]} />}
          <div className="describe-options">
            <Checkbox label={t('build.reviewFirst')} checked={review} onChange={event => setReview(event.target.checked)} disabled={disabled || !!busy} />
            {!preview && <Checkbox label={t('build.deployIfBetter')} checked={deploy} onChange={event => { edited.current = true; setDeploy(event.target.checked); }} disabled={disabled || !!busy} />}
          </div>
          {review && !usedTest && !own && plan?.writing?.test_minutes && <p className="describe-stay"><strong>{(() => { const stay = stayTime(plan.writing.test_minutes); return t(stay.unit === 'hours' ? 'build.stayHours' : 'build.stayMinutes', { count: stay.count }); })()}</strong>{' '}{t('build.stayWhy')}</p>}
          {error && starting && <Notice tone="error" role="alert">{error}</Notice>}
          <div data-ui="actions">
            <Button type="button" variant="primary" size="lg" aria-describedby={ready ? undefined : 'describe-needs-teacher'} disabled={disabled || !plan || !!busy || !confirmed || !!blocked || !settled || !ready || !named} onClick={() => void build()}><Moon size={16} aria-hidden="true" />{blocked ? t('own.fixFirst', { problem: t(`own.check.${blocked.code}` as MessageKey) }) : !named ? t('describe.nameFirst') : settled ? t('build.start') : t('own.settleFirst')}</Button>
            {!own && onApply && <Button type="button" disabled={disabled || !plan || !!busy || !named} onClick={() => { if (plan) { onApply(plan.teacher_brief, spec); setApplied(true); } }}>{t('build.guided')} <ArrowRight size={16} aria-hidden="true" /></Button>}
          </div>
          {plan && !ready && <p id="describe-needs-teacher" className="muted">{t('build.choice.needed')}</p>}
        </div>}
      </>}
    </>}
  </>;
  // The guide gives this form its own heading and frame.
  if (onStarted) return <div className="describe-model describe-guide" aria-busy={!!busy}>{content}</div>;
  return <Card tone="accent" padded className="describe-model" aria-labelledby="describe-model-title" aria-busy={!!busy}>
    <header className="describe-head">
      <span className="describe-icon" aria-hidden="true"><Wand2 size={18} /></span>
      <div>
        <h2 id="describe-model-title">{t('describe.title')}</h2>
        <p className="muted">{t('describe.intro')}</p>
      </div>
    </header>
    {content}
  </Card>;
}
