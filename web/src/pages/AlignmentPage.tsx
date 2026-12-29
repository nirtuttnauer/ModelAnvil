import { shownRevision } from '../api/model-names';
import { Identifier, PathText } from '../components/shared/Identifier';
import { filterRuns } from '../api/run-filter';
import { Button, Dialog, Disclosure, FileInput, KeyValueList, Notice, RecordTable, Section, Select, StatusBadge, TextControl } from '../components/ui';
import { EmptyState } from '../components/shared/Feedback';
import { ConfigFields, RecordListEditor, VerifierFields } from '../components/shared/FormEditors';
import { alignmentFields, objectInput, preferenceFields, recordsInput } from '../components/shared/form-data';
import { useDraft, DraftIndicator } from '../components/shared/Draft';
import { DataInspector } from '../components/shared/DataInspector';
import { useEffect, useId, useRef, useState } from 'react';
import { apiRequest, errorMessage } from '../api/client';
import { allResources, type RegisteredModel } from '../api/resources';
import { alignmentAction, createAlignmentPlan, preferencePairs, registerPreferences, type AlignmentRun, type PreferenceArtifact } from '../api/alignment';
import { ResourceState } from '../components/shared/ResourceState';
import { statusLabel } from '../api/status';
import { BarChart, ChartPanel, LineChart } from '../components/shared/Charts';
import { numericEntries } from '../components/shared/chart-data';
import { t } from '../i18n';
import './styles/ml-pages.css';

// A function, so labels follow the active language.
const algorithmLabels = (): [string, string][] => [['dpo', t('align.algo.dpo')], ['reward_model', t('align.algo.reward')], ['ppo_rlhf', t('align.algo.ppo')], ['verifier_rl', t('align.algo.verifier')]];
// Removed in 0.3: no longer offered, but runs made with it still open.
const removedLabels = (): [string, string][] => [['grpo', t('align.algo.grpo')]];
type ModelInput = RegisteredModel & { metadata?: { model_role?: string } };
interface StepBudget { policy_id: string; name: string; unit: string; enabled: boolean }

export function AlignmentPage({ token, refreshKey }: { token: string; refreshKey: number }) {
  const planFormId = useId(), pairsFormId = useId();
  const draft = useDraft('alignment', { setup: false as boolean, upload: false as boolean, algorithm: 'dpo', policy: '', reference: '', reward: '', dataset: '', heldOut: '', steps: '10', hyperparameters: '{"learning_rate":0.05}', verifier: '{"type":"exact_match"}', artifactName: '', pairsJson: '', stepBudgetId: '' });
  const [runs, setRuns] = useState<AlignmentRun[]>([]), [models, setModels] = useState<ModelInput[]>([]), [artifacts, setArtifacts] = useState<PreferenceArtifact[]>([]);
  const [runQuery, setRunQuery] = useState('');
  const [stepBudgets, setStepBudgets] = useState<StepBudget[]>([]), [stepBudgetId, setStepBudgetId] = draft.field('stepBudgetId');
  const [loading, setLoading] = useState(true), [error, setError] = useState<string | null>(null), [retry, setRetry] = useState(0), [busy, setBusy] = useState(false), [notice, setNotice] = useState('');
  const [setup, setSetup] = draft.field('setup'), [upload, setUpload] = draft.field('upload'), [algorithm, setAlgorithm] = draft.field('algorithm');
  const [policy, setPolicy] = draft.field('policy'), [reference, setReference] = draft.field('reference'), [reward, setReward] = draft.field('reward'), [dataset, setDataset] = draft.field('dataset'), [heldOut, setHeldOut] = draft.field('heldOut');
  const [steps, setSteps] = draft.field('steps'), [hyperparameters, setHyperparameters] = draft.field('hyperparameters'), [verifier, setVerifier] = draft.field('verifier');
  const [selected, setSelected] = useState(''), [metricKey, setMetricKey] = useState(''), [artifactName, setArtifactName] = draft.field('artifactName'), [pairsJson, setPairsJson] = draft.field('pairsJson');
  const [executingId, setExecutingId] = useState(''), [cancelBusy, setCancelBusy] = useState(false);
  const actionRequest = useRef<AbortController | null>(null);
  const cancelRequest = useRef<AbortController | null>(null);
  useEffect(() => {
    const c = new AbortController(); setLoading(true); setError(null); setRuns([]); setModels([]); setArtifacts([]); setStepBudgets([]); setNotice('');
    Promise.all([allResources<AlignmentRun>('/api/v1/alignment-runs/', token, c.signal), allResources<ModelInput>('/api/v1/model-versions/', token, c.signal), allResources<PreferenceArtifact>('/api/v1/alignment-runs/preference-artifacts/', token, c.signal), allResources<StepBudget>('/api/v1/budget-policies/', token, c.signal)])
      .then(([r, m, a, budgets]) => { if (!c.signal.aborted) { setRuns(r); setModels(m); setArtifacts(a); const active = budgets.filter(b => b.enabled && b.unit === 'training_steps'); setStepBudgets(active); setStepBudgetId(current => active.some(b => b.policy_id === current) ? current : active.length === 1 ? active[0].policy_id : ''); } })
      .catch(e => { if (!c.signal.aborted) setError(errorMessage(e)); }).finally(() => { if (!c.signal.aborted) setLoading(false); });
    return () => c.abort();
  }, [token, refreshKey, retry]);
  useEffect(() => { setSelected('');  setBusy(false); setExecutingId(''); setCancelBusy(false); return () => { actionRequest.current?.abort(); actionRequest.current = null; cancelRequest.current?.abort(); cancelRequest.current = null; }; }, [token]);
  useEffect(() => {
    if (!executingId) return;
    const c = new AbortController();
    let pending = false;
    const interval = window.setInterval(async () => {
      if (pending || c.signal.aborted) return;
      pending = true;
      try { const updated = await apiRequest<AlignmentRun>(`/api/v1/alignment-runs/${executingId}/`, token, { signal: c.signal }); if (!c.signal.aborted) setRuns(current => current.map(r => r.run_id === updated.run_id ? updated : r)); }
      catch (e) { if (!c.signal.aborted) setError(errorMessage(e)); }
      finally { pending = false; }
    }, 1000);
    return () => { c.abort(); window.clearInterval(interval); };
  }, [executingId, token]);
  async function act(work: (signal: AbortSignal) => Promise<void>) {
    if (actionRequest.current) return;
    const c = new AbortController(); actionRequest.current = c; setBusy(true); setError(null); setNotice('');
    try { await work(c.signal); } catch (e) { if (!c.signal.aborted) setError(errorMessage(e)); }
    finally { if (!c.signal.aborted && actionRequest.current === c) { actionRequest.current = null; setBusy(false); } }
  }
  async function create(e: React.FormEvent) {
    e.preventDefault();
    await act(async signal => {
      const params = objectInput(hyperparameters);
      if (stepBudgetId) params.budget_policy_id = stepBudgetId;
      if (stepBudgets.length > 1 && !params.budget_policy_id) throw new Error(t('align.needBudget'));
      const r = await createAlignmentPlan(token, { algorithm, policy_model_version: Number(policy), reference_model_version: reference ? Number(reference) : null, reward_model_version: reward ? Number(reward) : null, train_dataset_artifact: dataset, held_out_dataset_artifact: heldOut, total_steps: Number(steps), hyperparameters: params, verifier_spec: { type: 'exact_match', ...objectInput(verifier) } }, signal);
      if (signal.aborted) return;
      setRuns(current => [r, ...current]); setSelected(r.run_id); setSetup(false); setNotice(t('align.planSaved'));
    });
  }
  async function register(e: React.FormEvent) {
    e.preventDefault();
    await act(async signal => {
      const artifact = await registerPreferences(token, artifactName, preferencePairs(JSON.stringify(recordsInput(pairsJson, preferenceFields, 32))), signal);
      if (signal.aborted) return;
      setArtifacts(current => [artifact, ...current]); setUpload(false); setArtifactName(''); setPairsJson(''); setNotice(t('align.committed', { name: artifact.name }));
    });
  }
  async function execute(action: 'execute' | 'cancel') {
    if (!run || (action === 'execute' && !run.execution_capabilities?.can_execute)) return;
    if (action === 'cancel') {
      if (cancelRequest.current) return;
      const c = new AbortController(); cancelRequest.current = c; setCancelBusy(true); setError(null);
      try { const updated = await alignmentAction(token, run.run_id, 'cancel', c.signal); if (!c.signal.aborted) { setRuns(current => current.map(r => r.run_id === updated.run_id ? updated : r)); setNotice(updated.execution_evidence?.level === 'fixture' ? t('align.demoCancelled') : t('align.stateKept', { status: statusLabel(updated.status) })); } }
      catch (e) { if (!c.signal.aborted) setError(errorMessage(e)); }
      finally { if (!c.signal.aborted && cancelRequest.current === c) { cancelRequest.current = null; setCancelBusy(false); } }
      return;
    }
    if (actionRequest.current) return;
    setExecutingId(run.run_id);
    await act(async signal => {
      const updated = await alignmentAction(token, run.run_id, action, signal);
      if (signal.aborted) return;
      setExecutingId('');
      setRuns(current => current.map(r => r.run_id === updated.run_id ? updated : r));
      const demo = updated.execution_evidence?.level === 'fixture';
      setNotice(demo ? t('align.demoState', { status: statusLabel(updated.status) }) : `${t('align.stepsCommitted', { status: statusLabel(updated.status), n: String(updated.current_step) })}${updated.output_model_version ? t('align.candidateRegistered') : ''}.`);
      if (updated.output_model_version) {
        const refreshed = await allResources<ModelInput>('/api/v1/model-versions/', token, signal);
        if (!signal.aborted) setModels(refreshed);
      }
    });
    if (actionRequest.current === null) setExecutingId('');
  }
  async function importPairs(file: File | undefined) {
    if (!file) return;
    if (file.size > 256 * 1024) { setError(t('align.fileTooBig')); return; }
    try { const raw = await file.text(); preferencePairs(raw); setPairsJson(raw); } catch (error) { setError(errorMessage(error)); }
  }
  function modelSelect(title: string, value: string, change: (value: string) => void, required = false, rewardOnly = false) {
    const available = models.filter(m => rewardOnly ? m.metadata?.model_role === 'reward_model' : m.metadata?.model_role !== 'reward_model');
    return <Select label={title} required={required} disabled={busy} value={value} onChange={e => change(e.target.value)}><option value="">{required ? t('align.selectVersion') : t('align.none')}</option>{available.map(m => <option key={m.id} value={m.id}>{shownRevision(m)}</option>)}</Select>;
  }
  function artifactSelect(title: string, value: string, change: (value: string) => void) {
    return <Select label={title} required disabled={busy} value={value} onChange={e => change(e.target.value)}><option value="">{t('align.selectBytes')}</option>{artifacts.map(a => <option key={a.artifact_id} value={a.artifact_id}>{t('align.pairs', { name: a.name, n: String(a.row_count) })}</option>)}</Select>;
  }
  const run = runs.find(r => r.run_id === selected) || runs[0];
  const runLabel = (id: string) => t('align.runN', { n: String(runs.findIndex(item => item.run_id === id) + 1) });
  const recordedMetrics = numericEntries(run?.latest_metrics);
  const focusedMetric = recordedMetrics.find(m => m.label === metricKey) || recordedMetrics.find(m => ['loss', 'policy loss', 'reward margin'].includes(m.label)) || recordedMetrics.find(m => m.label !== 'step' && m.label !== 'cpu seconds') || recordedMetrics[0];
  const metric = focusedMetric?.label.replaceAll(' ', '_');
  const points = (run?.metrics_history || []).flatMap((entry, index) => typeof entry[metric || ''] === 'number' ? [{ x: typeof entry.step === 'number' ? entry.step : index + 1, y: entry[metric || ''] as number }] : []);
  const modelName = (id: number | null | undefined) => { const m = models.find(model => model.id === id); return m ? shownRevision(m) : id == null ? t('align.notConfigured') : t('align.modelUnavailable'); };
  const artifactName_ = (id: string | null | undefined, fallback: string) => artifacts.find(item => item.artifact_id === id)?.name || fallback;

  const shownRuns = filterRuns(runs, runQuery, r => [runLabel(r.run_id), r.run_id, r.algorithm, statusLabel(r.status)]);
  return <div className="ml-page">
    <Section title={t('align.title')} description={t('align.hint')} actions={<>
      <Select aria-label={t('align.toVisualize')} value={run?.run_id || ''} onChange={e => setSelected(e.target.value)}>
        <option value="" disabled>{t('align.selectRun')}</option>{runs.map(r => <option key={r.run_id} value={r.run_id}>{runLabel(r.run_id)} · {r.algorithm} · {statusLabel(r.status)}</option>)}
      </Select>
      <Button type="button" variant="primary" disabled={loading || busy} onClick={() => setSetup(true)}>{t('align.newPlan')}</Button>
      <Button type="button" disabled={loading || busy} onClick={() => setUpload(true)}>{t('align.registerPairs')}</Button>
    </>}>
      <ResourceState loading={loading && !runs.length} error={error} onRetry={() => setRetry(v => v + 1)} />
      {notice && <Notice tone="success" role="status">{notice}</Notice>}
      {!loading && !error && !runs.length && <EmptyState kind="runs" title={t('align.empty')} description={t('align.emptyHint')} />}
      {run && <div className="ml-run">
        <div className="ml-run-head"><h3>{runLabel(run.run_id)}</h3><StatusBadge status={run.status} />{run.output_model_version && <span className="muted">{t('align.candidate', { name: modelName(run.output_model_version) })}</span>}</div>
        <p className="muted">{run.execution_capabilities?.reason || t('align.bounded')}</p>
        <div className="ml-progress"><span>{t('align.committedSteps')}</span><strong>{run.current_step} / {run.total_steps}</strong><progress value={run.current_step} max={run.total_steps || 1} aria-label={t('align.committedStepsLabel')} /></div>
        <div data-ui="actions">
          <Button type="button" variant="primary" disabled={busy || !run.execution_capabilities?.can_execute} onClick={() => void execute('execute')}>{busy ? t('align.updating') : t('align.execute')}</Button>
          {['pending', 'running'].includes(run.status) && <Button type="button" disabled={cancelBusy} onClick={() => void execute('cancel')}>{cancelBusy ? t('align.cancelling') : t('align.cancel')}</Button>}
          <Button type="button" variant="quiet" disabled={busy || loading} onClick={() => setRetry(v => v + 1)}>{t('align.refresh')}</Button>
        </div>
        <KeyValueList columns={2} items={[
          { label: t('align.algorithm'), value: [...algorithmLabels(), ...removedLabels()].find(([key]) => key === run.algorithm)?.[1] || run.algorithm },
          { label: t('align.policyModel'), value: modelName(run.policy_model_version) },
          { label: t('align.referenceModel'), value: modelName(run.reference_model_version) },
          { label: t('align.rewardModel'), value: modelName(run.reward_model_version) },
          { label: t('align.trainingPairs'), value: artifactName_(run.train_dataset_artifact, t('align.trainingArtifact')) },
          { label: t('align.heldOutPairs'), value: artifactName_(run.held_out_dataset_artifact, t('align.heldOutArtifact')) },
          { label: t('align.stopReason'), value: run.stop_reason || t('align.none') },
          { label: t('align.runId'), value: <Identifier value={run.run_id} label={t('align.runId')} display="code" /> },
        ]} />
        <ChartPanel title={points.length ? t('align.history') : t('align.snapshot')} description={run ? `${runLabel(run.run_id)} · ${run.algorithm}` : t('align.metricsAfter')} action={recordedMetrics.length > 0 && <Select aria-label={t('align.metricSelect')} value={focusedMetric?.label || ''} onChange={e => setMetricKey(e.target.value)}>{recordedMetrics.map(m => <option key={m.label}>{m.label}</option>)}</Select>}>
          {points.length ? <LineChart series={[{ name: focusedMetric?.label || t('align.metric'), points }]} yLabel={focusedMetric?.label} /> : <BarChart data={focusedMetric ? [focusedMetric] : []} unit={focusedMetric?.label || t('align.recordedValue')} emptyMessage={t('align.noMetrics')} />}
        </ChartPanel>
        {run.execution_evidence && <p className="ml-footnote"><PathText text={run.execution_evidence.source} /></p>}
        <Disclosure summary={t('align.details')} variant="quiet">
          <p className="muted">{t('align.trainingManifest')} <Identifier value={run.dataset_manifest_digest} label={t('align.trainingDigest')} display="code" /> · {t('align.heldOutManifest')} <Identifier value={run.held_out_validation_digest} label={t('align.heldOutDigest')} display="code" /></p>
          <DataInspector value={{ policy_model_record: run.policy_model_version, reference_model_record: run.reference_model_version, reward_model_record: run.reward_model_version, train_dataset_artifact: run.train_dataset_artifact, held_out_dataset_artifact: run.held_out_dataset_artifact, training_manifest: run.dataset_manifest_digest, validation_manifest: run.held_out_validation_digest, execution_pins: run.execution_pins, hyperparameters: run.hyperparameters, verifier: run.verifier_spec, output_model_version: run.output_model_version, latest_metrics: run.latest_metrics }} />
        </Disclosure>
      </div>}
    </Section>
    <Section title={t('align.historyTitle')} description={t('align.historyHint')}>
      {!loading && !error && !runs.length && <p className="muted">{t('align.noRuns')}</p>}
      {!!runs.length && <div className="run-history-filter"><TextControl type="search" label={t('align.searchRuns')} value={runQuery} onChange={event => setRunQuery(event.target.value)} />
        <span className="muted" role="status">{t('align.showingRuns', { shown: String(shownRuns.length), total: String(runs.length) })}</span></div>}
      {!!runs.length && <div className="table-scroll" tabIndex={0}><RecordTable>
        <thead><tr><th>{t('align.col.run')}</th><th>{t('align.algorithm')}</th><th>{t('common.state')}</th><th>{t('align.col.progress')}</th><th>{t('align.stopReason')}</th></tr></thead>
        <tbody>{shownRuns.map(r => <tr key={r.run_id} aria-selected={run?.run_id === r.run_id || undefined}>
          <td><Button type="button" variant="quiet" size="sm" onClick={() => setSelected(r.run_id)}>{runLabel(r.run_id)}</Button></td>
          <td>{r.algorithm}</td><td><StatusBadge status={r.status} /></td><td>{r.current_step}/{r.total_steps}</td><td>{r.stop_reason || t('align.none')}</td>
        </tr>)}</tbody>
      </RecordTable></div>}
    </Section>
    <Dialog title={t('align.newPlan')} description={t('align.planHint')} open={setup} onClose={() => setSetup(false)} size="lg"
      footer={<><Button type="button" disabled={busy} onClick={() => setSetup(false)}>{t('common.cancel')}</Button><Button form={planFormId} type="submit" variant="primary" disabled={busy || !policy || !dataset || !heldOut || dataset === heldOut}>{t('align.createConfig')}</Button></>}>
      <form id={planFormId} data-ui="form" onSubmit={create}>
        <DraftIndicator draft={draft} disabled={busy} />
        {error && setup && <Notice tone="error" role="alert">{error}</Notice>}
        <div data-ui="field-grid">
          <Select label={t('align.algorithm')} disabled={busy} value={algorithm} onChange={e => setAlgorithm(e.target.value)} options={algorithmLabels().map(([value, label]) => ({ value, label }))} />
          <TextControl label={t('align.totalSteps')} required disabled={busy} type="number" min="1" max="100" value={steps} onChange={e => setSteps(e.target.value)} />
          {modelSelect(t('align.policyVersion'), policy, setPolicy, true)}
          {modelSelect(t('align.referenceVersion'), reference, setReference, ['dpo', 'ppo_rlhf'].includes(algorithm))}
          {algorithm === 'ppo_rlhf' && modelSelect(t('align.rewardVersion'), reward, setReward, true, true)}
          {artifactSelect(t('align.trainingInput'), dataset, setDataset)}
          {artifactSelect(t('align.heldOutInput'), heldOut, setHeldOut)}
          <Select label={t('align.stepBudget')} disabled={busy} required={stepBudgets.length > 1} value={stepBudgetId} onChange={e => setStepBudgetId(e.target.value)}>
            <option value="">{stepBudgets.length ? t('align.chooseBudget') : t('align.noBudget')}</option>{stepBudgets.map(b => <option key={b.policy_id} value={b.policy_id}>{b.name} · training_steps</option>)}
          </Select>
        </div>
        <ConfigFields title={t('align.optimizer')} fields={alignmentFields(algorithm)} value={hyperparameters} onChange={setHyperparameters} disabled={busy} />
        {algorithm === 'verifier_rl' && <VerifierFields value={verifier} onChange={setVerifier} disabled={busy} />}
        <p className="muted">{t('align.limits')}</p>
      </form>
    </Dialog>
    <Dialog title={t('align.registerPairs')} description={t('align.pairsHint')} open={upload} onClose={() => setUpload(false)} size="lg"
      footer={<><Button type="button" disabled={busy} onClick={() => setUpload(false)}>{t('common.cancel')}</Button><Button form={pairsFormId} type="submit" variant="primary" disabled={busy}>{t('align.commitArtifact')}</Button></>}>
      <form id={pairsFormId} data-ui="form" onSubmit={register}>
        <DraftIndicator draft={draft} disabled={busy} />
        {error && upload && <Notice tone="error" role="alert">{error}</Notice>}
        <div data-ui="field-grid">
          <TextControl label={t('align.artifactName')} required maxLength={200} disabled={busy} value={artifactName} onChange={e => setArtifactName(e.target.value)} />
          <FileInput label={t('align.importFile')} hint={t('align.importHint')} accept="application/json,.json" disabled={busy} onChange={e => void importPairs(e.target.files?.[0])} />
        </div>
        <RecordListEditor title={t('align.pairsTitle')} itemName={t('align.pairItem')} fields={preferenceFields} maximum={32} value={pairsJson} onChange={setPairsJson} disabled={busy} description={t('align.pairsDescription')} />
        <p className="muted">{t('align.pairsLimits')}</p>
      </form>
    </Dialog>
  </div>;
}
