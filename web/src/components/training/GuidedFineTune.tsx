import { Badge, Button, CommandLine, Disclosure, FileInput, KeyValueList, Notice, StatusBadge, TextControl } from '../ui';
import { useEffect, useRef, useState } from 'react';
import { ArrowRight, Cpu, FileSpreadsheet, GraduationCap, LoaderCircle } from 'lucide-react';
import { chatExamplesFile } from '../../api/chat-examples';
import { TeacherDataset, type TeacherPreset } from './TeacherDataset';
import { apiRequest, errorMessage } from '../../api/client';
import { prepareUploadedDataset, type PrepareUploadedDatasetOptions } from '../../api/datasets';
import { readGuidedValue, type GuidedInputs, type GuidedOptions, type GuidedPreview, type GuidedRevision } from '../../api/guided-training';
import { useDraft } from '../shared/Draft';
import type { TrainingConfiguration } from '../../api/training-workspace';
import { ModelHardwareFit } from '../models/ModelHardwareFit';
import { DesktopRuntimeSetup } from './DesktopRuntimeSetup';
import { DatasetValidationWarnings, PreparedDatasetPreview, TrainingSourcePreview, TrainingSampleRows } from './TrainingDatasetPreview';
import { columnMappingError, fixedMessage, type FixCode, type TrainingColumnMapping, type TrainingDatasetValidation, type TrainingSourceInspection } from '../../api/training-dataset';
import { memoryBytes, type HardwareTarget } from '../../api/model-hardware';
import { STARTER_DATASETS, type StarterDataset } from '../../api/starter-datasets';
import { t, tp } from '../../i18n';
import './guided-training.css';

const titles = () => [t('guided.title.model'), t('guided.title.examples'), t('guided.title.selected')];

/** The three Prepare steps: model, examples, review. Edits the same draft as the advanced form. */
export function GuidedFineTune({ token, draft, modelLabel, datasetLabel, datasetRevisionId, onModelPrepared, onDatasetPrepared, onBusyChange, teacherPreset }: {
  token: string; draft: ReturnType<typeof useDraft<TrainingConfiguration>>; modelLabel: string; datasetLabel: string;
  datasetRevisionId?: string;
  onModelPrepared: (inputs: GuidedInputs, name: string) => void;
  onDatasetPrepared: (revision: GuidedRevision) => void;
  onBusyChange: (busy: boolean) => void;
  teacherPreset?: TeacherPreset | null;
}) {
  const [stage, setStage] = draft.field('guidedStage');
  const [name, setName] = draft.field('name');
  const [resumeJson, setResumeJson] = draft.field('resumeJson');
  const [selectedDataset] = draft.field('selectedDataset');
  const [mappingJson, setMappingJson] = draft.field('columnMappingJson');
  const mapping = readGuidedValue<TrainingColumnMapping>(mappingJson) || { mode: 'auto' as const };
  const [inspection, setInspection] = useState<TrainingSourceInspection | null>(null);
  const [validation, setValidation] = useState<TrainingDatasetValidation | null>(null);
  const [checkingValidation, setCheckingValidation] = useState(false);
  const [inspectionRetry, setInspectionRetry] = useState(0);
  const [fixing, setFixing] = useState(false);
  const [fixed, setFixed] = useState<{ previous: File; message: string; code: FixCode } | null>(null);
  const keepMapping = useRef('');
  const mappingProblem = inspection ? columnMappingError(mapping, inspection.columns) : null;
  const [options, setOptions] = useState<GuidedOptions | null>(null); const [retry, setRetry] = useState(0);
  const [file, setFile] = useState<File | null>(null); const [preview, setPreview] = useState<GuidedPreview | null>(null);
  const [busy, setBusy] = useState(false); const [progress, setProgress] = useState(''); const [starterId, setStarterId] = useState('');
  const [error, setError] = useState(''); const heading = useRef<HTMLHeadingElement>(null);
  const [chatExamples, setChatExamples] = useState(0);
  useEffect(() => { const c = new AbortController();
    apiRequest<unknown[]>('/api/v1/chat-examples/', token, { signal: c.signal }).then(rows => { if (!c.signal.aborted) setChatExamples(rows.length); }).catch(() => undefined);
    return () => c.abort(); }, [token]);
  async function downloadChatExamples() {
    try { const value = await chatExamplesFile(token); const url = URL.createObjectURL(value); const anchor = document.createElement('a'); anchor.href = url; anchor.download = value.name; anchor.click(); URL.revokeObjectURL(url); }
    catch (e) { setError(errorMessage(e)); }
  }
  async function useChatExamples() {
    setError('');
    try { const value = await chatExamplesFile(token); if (!name.trim()) setName(t('guided.chatDatasetName')); changeFile(value); }
    catch (e) { setError(errorMessage(e)); }
  }
  useEffect(() => { onBusyChange(busy || checkingValidation); }, [busy, checkingValidation, onBusyChange]);
  useEffect(() => { heading.current?.focus(); }, [stage]);
  useEffect(() => { setPreview(null); setResumeJson(''); }, [mappingJson]);
  useEffect(() => {
    const controller = new AbortController(); setInspection(null); setPreview(null);
    if (!file) return () => controller.abort();
    setBusy(true); setError(''); setProgress(t('guided.inspecting'));
    const body = new FormData(); body.append('file', file);
    void apiRequest<TrainingSourceInspection>('/api/v1/fine-tuning/inspect-source/', token, { method: 'POST', body, signal: controller.signal })
      .then(value => { if (!controller.signal.aborted) { setInspection(value); setMappingJson(keepMapping.current || JSON.stringify(value.recommended_mapping)); keepMapping.current = ''; } })
      .catch(e => { if (!controller.signal.aborted) setError(errorMessage(e)); })
      .finally(() => { if (!controller.signal.aborted) { setBusy(false); setProgress(''); } });
    return () => controller.abort();
  }, [file, token, inspectionRetry]);
  useEffect(() => {
    const controller = new AbortController();
    setValidation(null); setCheckingValidation(false);
    if (!file || !inspection || mappingProblem) return () => controller.abort();
    if (JSON.stringify(inspection.validation?.mapping) === mappingJson) {
      setValidation(inspection.validation ?? null); return () => controller.abort();
    }
    setCheckingValidation(true);
    const timer = setTimeout(() => {
      const body = new FormData(); body.append('file', file); body.append('source_mapping', mappingJson);
      void apiRequest<TrainingSourceInspection>('/api/v1/fine-tuning/inspect-source/', token, { method: 'POST', body, signal: controller.signal })
        .then(value => { if (!controller.signal.aborted) { setValidation(value.validation ?? null); setError(''); } })
        .catch(e => { if (!controller.signal.aborted) setError(errorMessage(e)); })
        .finally(() => { if (!controller.signal.aborted) setCheckingValidation(false); });
    }, 200);
    return () => { clearTimeout(timer); controller.abort(); };
  }, [file, inspection, mappingJson, token, retry]);
  useEffect(() => {
    const controller = new AbortController();
    async function load() {
      try { const value = await apiRequest<GuidedOptions>('/api/v1/fine-tuning/options/', token, { signal: controller.signal }); if (!controller.signal.aborted) setOptions(value); }
      catch (e) { if (!controller.signal.aborted) setError(errorMessage(e)); }
    }
    void load(); const timer = setInterval(() => { if (document.visibilityState === 'visible') void load(); }, 5000);
    return () => { controller.abort(); clearInterval(timer); };
  }, [token, retry]);
  async function prepareModel() {
    setBusy(true); setError(''); setProgress(t('guided.preparing'));
    try { const result = await apiRequest<{ inputs: GuidedInputs }>('/api/v1/fine-tuning/setup/', token,
      { method: 'POST', body: JSON.stringify({ model: options?.model.id }) }); onModelPrepared(result.inputs, options?.model.name || 'SmolLM2 Instruct'); setStage(selectedDataset ? 2 : 1); }
    catch (e) { setError(errorMessage(e)); }
    finally { setBusy(false); setProgress(''); }
  }
  async function inspectFile() {
    if (!file || !inspection || mappingProblem || checkingValidation || !validation?.can_prepare) return; setBusy(true); setError(''); setPreview(null);
    try { const body = new FormData(); body.append('file', file); body.append('source_mapping', JSON.stringify(mapping)); setPreview(await apiRequest<GuidedPreview>('/api/v1/fine-tuning/preview/', token, { method: 'POST', body })); }
    catch (e) { setError(errorMessage(e)); }
    finally { setBusy(false); }
  }
  async function publish() {
    if (!file || !preview) return; setBusy(true); setError('');
    try { const result = await prepareUploadedDataset({ file, name: name.trim(), token, sourceFormat: 'training', sourceMapping: mapping,
      dedup: { exact: true, near: false }, resume: readGuidedValue<PrepareUploadedDatasetOptions['resume']>(resumeJson) ?? undefined,
      onProgress: (value, message) => { setResumeJson(JSON.stringify(value)); setProgress(message); } });
      if (result.revision.recipe_digest !== preview.recipe_digest) throw new Error(t('guided.recipeMismatch'));
      const value = await apiRequest<GuidedRevision>(`/api/v1/dataset-revisions/${result.revision.revision_id}/`, token);
      onDatasetPrepared(value); setStage(2);
    } catch (e) { setError(errorMessage(e)); }
    finally { setBusy(false); setProgress(''); }
  }
  function loadStarter(starter: StarterDataset) { changeFile(new File([starter.csv()], starter.filename, { type: 'text/csv' })); setName(starter.name); setStarterId(starter.id); }
  // Get started can hand over a sample choice; load it once the examples step opens.
  useEffect(() => {
    if (stage !== 1 || file) return;
    let pending: string | null = null;
    try { pending = sessionStorage.getItem('modelanvil_starter_dataset'); sessionStorage.removeItem('modelanvil_starter_dataset'); } catch { /* storage blocked */ }
    const starter = STARTER_DATASETS.find(item => item.id === pending);
    if (starter) loadStarter(starter);
  }, [stage]);
  async function fixRows(code: FixCode, rows: number[]) {
    if (!file) return;
    setFixing(true); setError('');
    try {
      const body = new FormData(); body.append('file', file); body.append('rows', JSON.stringify(rows));
      const result = await apiRequest<{ content: string; media_type: string; removed: number }>('/api/v1/fine-tuning/drop-rows/', token, { method: 'POST', body });
      const previous = file;
      keepMapping.current = mappingJson;
      changeFile(new File([result.content], file.name, { type: result.media_type }));
      setFixed({ previous, message: fixedMessage(result.removed), code });
    } catch (e) { setError(errorMessage(e)); } finally { setFixing(false); }
  }
  function undoFix() {
    if (!fixed) return;
    keepMapping.current = mappingJson;
    changeFile(fixed.previous);
  }
  function changeFile(value: File | null) { setFixed(null); setFile(value); setPreview(null); setError(''); setResumeJson(''); if (value && !name.trim()) setName(value.name.replace(/\.[^.]+$/, '')); }
  const target: HardwareTarget | null = options ? { id: 'managed-local', name: t('guided.thisComputer'),
    hostBytes: memoryBytes(options.compute.memory_bytes), acceleratorBytes: null,
    backend: options.compute.device?.split(':')[0] || '', runtimeContract: options.model.memory_requirements?.training?.runtime_contract || '',
    connected: options.compute.available, busy: options.compute.busy,
    observedAt: Date.parse(options.compute.memory_observed_at || ''), maxAgeSeconds: 15 } : null;
  return <section className="guided-training" aria-label={t('guided.label')} aria-busy={busy}>
    <h2 ref={heading} tabIndex={-1}>{titles()[stage]}</h2>
    {chatExamples > 0 && stage !== 1 && <Notice tone="info" className="guided-chat-examples"><GraduationCap size={16} aria-hidden="true" /><span>{tp('guided.savedReplies', chatExamples)}</span>
      <Button type="button" size="sm" variant="quiet" onClick={() => void downloadChatExamples()}>{t('guided.downloadJsonl')}</Button></Notice>}
    {error && <Notice tone="error" role="alert">{error}<Button type="button" disabled={busy} onClick={() => { setError(''); if (stage === 1 && file && !inspection) setInspectionRetry(value => value + 1); else setRetry(v => v + 1); }}>{t('common.tryAgain')}</Button></Notice>}
    {busy && <p role="status" className="guided-progress"><LoaderCircle size={16} aria-hidden="true" /> {progress || t('guided.working')}</p>}
    {stage === 0 && (options ? <>
      <div className="guided-model">
        <span className="guided-model-glyph" aria-hidden="true"><Cpu size={20} /></span>
        <div className="guided-model-body">
          <div><strong>{options.model.name}</strong> <Badge tone="info">{t('guided.recommended')}</Badge></div>
          <p dir="auto">{options.model.description}</p>
          <p className="muted">{t(options.model.parameters >= 1000000000 ? 'guided.params1700m' : 'guided.params135m')} · {options.model.license} · {t('guided.maxTokens', { count: options.model.max_tokens })} · <a href="https://www.apache.org/licenses/LICENSE-2.0" target="_blank" rel="noreferrer">{t('guided.license')}</a></p>
        </div>
      </div>
      <p role="status" className="guided-compute"><StatusBadge status={options.compute.available ? 'ready' : 'blocked'} label={options.compute.available ? t('guided.ready') : t('guided.notAvailable')} /><span>{splitCommand(options.compute.message).text}{options.compute.available ? ` ${t('guided.setUpForYou')}` : ''}</span></p>
      {splitCommand(options.compute.message).command && <CommandLine className="guided-command" command={splitCommand(options.compute.message).command!} />}
      {options.compute.desktop_runtime && <DesktopRuntimeSetup token={token} runtime={options.compute.desktop_runtime} onChange={() => setRetry(v => v + 1)} />}
      <div data-ui="actions"><Button type="button" variant="primary" size="lg" onClick={() => void prepareModel()} disabled={busy || !options.compute.available}>{t('guided.useModel')} <ArrowRight size={16} aria-hidden="true" /></Button></div>
      <Disclosure summary={t('guided.requirements')}><ModelHardwareFit memory={options.model.memory_requirements} targets={target ? [target] : []} headingLevel={3} /></Disclosure>
    </> : <p role="status" className="muted">{t('guided.checkingComputer')}</p>)}
    {stage === 1 && <>
      <p className="muted">{t('guided.formats')} <code>messages</code>, <code>prompt</code>/<code>response</code>, <code>text</code>.</p>
      <div className="guided-form">
        <TextControl label={t('guided.datasetName')} value={name} onChange={e => { setName(e.target.value); setResumeJson(''); setError(''); }} maxLength={200} required disabled={busy} />
        <FileInput label={t('guided.file')} selectedName={file?.name ?? null} accept=".jsonl,.json,.csv" aria-describedby={inspection ? 'training-dataset-validation' : undefined} aria-invalid={validation && !validation.can_prepare ? true : undefined} onChange={e => { setStarterId(''); changeFile(e.target.files?.[0] ?? null); }} disabled={busy} hint={t('guided.fileHint')} />
      </div>
      <section className="guided-starters" aria-labelledby="guided-starters-title">
        <h3 id="guided-starters-title">{t('guided.starters')}</h3>
        <div className="guided-starter-list">{STARTER_DATASETS.map(starter => <button key={starter.id} type="button" className="guided-starter" aria-pressed={starterId === starter.id} disabled={busy} onClick={() => loadStarter(starter)}>
          <FileSpreadsheet size={18} aria-hidden="true" /><span><strong>{starter.name}</strong><small>{starter.description}</small>{starterId === starter.id && <small className="guided-starter-next">{t('guided.afterTraining', { text: starter.tryAfter })}</small>}</span>
        </button>)}</div>
      </section>
      <TeacherDataset token={token} disabled={busy} preset={teacherPreset} onUse={(value, label) => { setStarterId(''); changeFile(value); setName(label); }} />
      {inspection && <TrainingSourcePreview inspection={inspection} mapping={mapping} disabled={busy} onChange={value => { setMappingJson(JSON.stringify(value)); setError(''); }} />}
      {fixed && <Notice tone="success" className="guided-fixed" role="status"><span>{fixed.message}</span><Button type="button" size="sm" variant="quiet" onClick={undoFix} disabled={busy}>{t('guided.undo')}</Button></Notice>}
      {inspection && <DatasetValidationWarnings report={validation} checking={checkingValidation} onFix={(code, rows) => void fixRows(code, rows)} fixing={fixing || busy || checkingValidation} />}
      <Disclosure summary={t('guided.formatHelp')} variant="quiet"><p className="muted">{t('guided.formatHelpBody')} <code>group_id</code></p><pre>{'{"messages":[{"role":"user","content":"How do I reset my password?"},{"role":"assistant","content":"Open Settings, then choose Reset password."}]}'}</pre><p className="muted">{t('guided.formatHelpChat')}</p></Disclosure>
      <div className="guided-actions" data-ui="actions"><Button type="button" disabled={busy} onClick={() => setStage(0)}>{t('guided.back')}</Button><Button type="button" onClick={() => void inspectFile()} disabled={busy || !file || !name.trim() || !inspection || !!mappingProblem || checkingValidation || !validation?.can_prepare}>{t('guided.preview')}</Button>{chatExamples > 0 && <Button type="button" variant="quiet" disabled={busy} onClick={() => void useChatExamples()}><GraduationCap size={16} aria-hidden="true" />{tp('guided.useChatExamples', chatExamples)}</Button>}</div>
      {preview && <div className="guided-preview"><h3>{t('guided.examplesReady', { count: preview.row_count })}</h3><p className="muted">{t('guided.previewSummary', { dropped: preview.dropped_count, objectives: preview.objectives.join(', ') })}</p><SplitCounts splits={preview.split_counts} />{preview.warnings.map(w => <Notice tone="caution" as="p" key={w}>{w}</Notice>)}<TrainingSampleRows rows={preview.sample_rows || preview.examples.map(blocks => ({ blocks }))} caption={t('guided.sampleCaption')} /><div data-ui="actions"><Button type="button" variant="primary" size="lg" onClick={() => void publish()} disabled={busy}>{t('guided.useDataset')} <ArrowRight size={16} aria-hidden="true" /></Button></div></div>}
    </>}
    {stage === 2 && <>
      <KeyValueList items={[{ label: t('train.summary.model'), value: modelLabel || t('train.summary.chooseModel') }, { label: t('train.summary.dataset'), value: datasetLabel || t('train.summary.chooseDataset') }]} />
      {datasetRevisionId && <Disclosure summary={t('guided.reviewPrepared')} variant="quiet"><PreparedDatasetPreview revisionId={datasetRevisionId} token={token} /></Disclosure>}
      <div className="guided-actions" data-ui="actions"><Button type="button" disabled={busy} onClick={() => setStage(0)}>{t('guided.changeModel')}</Button><Button type="button" disabled={busy} onClick={() => { setStage(1); setPreview(null); }}>{t('guided.changeDataset')}</Button></div>
    </>}
  </section>;
}

function SplitCounts({ splits }: { splits: Record<string, number> }) { return <dl className="guided-splits">{[['train', t('guided.split.train')], ['validation', t('guided.split.validation')], ['test', t('guided.split.test')]].map(([key, label]) => <div key={key}><dt>{label}</dt><dd>{splits[key] ?? 0}</dd></div>)}</dl>; }

/** A message that ends in a shell command: the words, and the command to show on its own line with a copy button. */
function splitCommand(text: string): { text: string; command?: string } {
  const match = /^(.*?:)\s*((?:python|python3|make|npm) [^\s].*)$/.exec(text ?? '');
  return match ? { text: match[1], command: match[2].replace(/\.$/, '') } : { text };
}
