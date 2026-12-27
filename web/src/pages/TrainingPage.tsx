import { Button, Disclosure, Notice, Select, Tab, TabList } from '../components/ui';
import { EmptyState } from '../components/shared/Feedback';
import { GuidedFineTune } from '../components/training/GuidedFineTune';
import { DescribeModel } from '../components/models/DescribeModel';
import type { TeacherPreset } from '../components/training/TeacherDataset';
import { PreflightChecklist, type PreflightReport } from '../components/training/PreflightChecklist';
import { PageActions } from '../components/shell/PageActions';
import { JourneySteps } from '../components/primitives/Journey';
import { AdvancedTrainingForm } from '../components/training/AdvancedTrainingForm';
import { PluginPanels } from '../components/plugins/PluginPanels';
import { TrainingPlanPicker } from '../components/training/TrainingPlanPicker';
import { RunSummary } from '../components/training/RunSummary';
import { CurrentRun } from '../components/training/CurrentRun';
import { RunDetailsPanel } from '../components/training/RunDetailsPanel';
import { RunHistory } from '../components/training/RunHistory';
import { SweepPlanner } from '../components/training/SweepPlanner';
import { SweepResults } from '../components/training/SweepResults';
import { TrainingAdvice } from '../components/training/TrainingAdvice';
import { ScaleTrainingSettings } from '../components/training/ScaleTrainingSettings';
import { SCALE_MAX_STEPS, isScaleModel, parseScaleSettings } from '../api/scale-training';
import { adviceHardware } from '../api/training-advice';
import { ModelExport } from '../components/models/ModelExport';
import { useHardwareInventory } from '../components/training/useHardwareInventory';
import { guidedPlan, readGuidedValue, type GuidedInputs, type GuidedRevision } from '../api/guided-training';
import { earlyStopBlocker } from '../api/early-stopping';
import { distillationRole } from '../api/distillation';
import { trainingDefaults, legacyGuidedDefaults, preparedTrainingFields, migrateGuidedTraining, trainingStepCount, trainingLaunchPayload, trainingTab, latestTrainingRun, type TrainingTab } from '../api/training-workspace';
import { comparisonBlockers } from '../api/run-comparison';
import { allResources } from '../api/resources';
import { useResourceHandoff } from '../components/shared/ResourceHandoff';
import { useDraft, DraftIndicator } from '../components/shared/Draft';
import { useEffect, useState, useCallback, useRef } from 'react';
import { ApiRequestError, apiRequest, errorMessage, getActiveProjectId } from '../api/client';
import { retireFirstRun } from '../api/first-run';
import { ResourceState } from '../components/shared/ResourceState';
import { runHash } from '../api/runs';
import { GuidedTrainingAside } from '../components/training/GuidedTrainingAside';
import { trainingMethodLabel, trainingRunLabel, type BudgetPolicy, type DatasetRevision, type ModelVersion, type Runner, type Tokenizer, type TrainingRun, type WorkerPool } from '../api/training';
import './styles/training-workspace.css';
import { useFunTitle } from '../components/delight/useFun';
import { t, type MessageKey } from '../i18n';
import { retrainSuggestion } from '../api/retrain';
import { RotateCcw } from 'lucide-react';

export function TrainingPage({ token = '', refreshKey = 0 }: { token?: string; refreshKey?: number }) {
  const funTitle = useFunTitle();
  const hardware = useHardwareInventory(token, refreshKey);
  const [runs, setRuns] = useState<TrainingRun[]>([]);
  const [runsRefreshedAt, setRunsRefreshedAt] = useState(0);
  const [progressError, setProgressError] = useState<string | null>(null);
  const [tokenizers, setTokenizers] = useState<Tokenizer[]>([]);
  const [models, setModels] = useState<ModelVersion[]>([]);
  const [datasetRevisions, setDatasetRevisions] = useState<DatasetRevision[]>([]);
  const [pools, setPools] = useState<WorkerPool[]>([]);
  const [policies, setPolicies] = useState<BudgetPolicy[]>([]);
  const [runners, setRunners] = useState<Runner[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState('');
  const [retry, setRetry] = useState(0);
  const draft = useDraft('training', trainingDefaults);
  const legacy = useDraft('guided-fine-tune', legacyGuidedDefaults);
  const [advanced, setAdvanced] = draft.field('showForm');
  const [preset, setPreset] = draft.field('preset');
  const [revisionJson, setRevisionJson] = draft.field('revisionJson');
  const [modelName, setModelName] = draft.field('modelName');
  const [currentRunId, setCurrentRunId] = draft.field('currentRunId');
  const [project] = draft.field('project');
  const [launchKey, setLaunchKey] = draft.field('launchKey');
  const [launchInputs, setLaunchInputs] = draft.field('launchInputs');
  const [guidedStage, setGuidedStage] = draft.field('guidedStage');
  const [setupBusy, setSetupBusy] = useState(false);
  const [teacherPreset, setTeacherPreset] = useState<TeacherPreset | null>(null);
  const [routeHash, setRouteHash] = useState(window.location.hash);
  const tab = trainingTab(routeHash);
  const tabPanel = useRef<HTMLDivElement>(null);
  function navigateTab(next: TrainingTab, runId?: string) {
    const query = new URLSearchParams(window.location.hash.split('?')[1]);
    query.set('tab', next);
    query.delete('run'); query.delete('model_version'); query.delete('dataset_revision');
    if (runId) query.set('run', runId);
    window.location.hash = `training?${query}`;
    setRouteHash(window.location.hash);
  }
  useEffect(() => {
    function syncTab() { setRouteHash(window.location.hash); }
    window.addEventListener('hashchange', syncTab);
    return () => window.removeEventListener('hashchange', syncTab);
  }, []);
  // Consume the previous guided draft once; both modes now edit the training draft.
  useEffect(() => {
    if (!['saved', 'restored'].includes(legacy.status)) return;
    if (draft.status === 'empty') {
      const values = Object.fromEntries(Object.keys(legacyGuidedDefaults).map(key => [key, legacy.field(key as keyof typeof legacyGuidedDefaults)[0]])) as typeof legacyGuidedDefaults;
      const migrated = migrateGuidedTraining(values);
      for (const key of Object.keys(trainingDefaults) as Array<keyof typeof trainingDefaults>) draft.field(key)[1](migrated[key]);
      if (migrated.currentRunId) navigateTab('current-run', migrated.currentRunId);
    }
    legacy.discard();
  }, [legacy.status, draft.status]);

  const [learningRate, setLearningRate] = draft.field('learningRate'), [validationInterval] = draft.field('validationInterval');
  const [pilotSteps, setPilotSteps] = draft.field('pilotSteps'), [comparisonIds, setComparisonIds] = draft.field('comparisonIds');
  const [pilotReport, setPilotReport] = useState<PreflightReport | null>(null);
  const [pilotBusy, setPilotBusy] = useState(false);
  const [mode] = draft.field('mode'), [recipe, setRecipe] = draft.field('recipe'), [runner] = draft.field('runner');
  const [tokenizer, setTokenizer] = draft.field('tokenizer'), [base, setBase] = draft.field('base');
  const [selectedDataset, setSelectedDataset] = draft.field('selectedDataset');
  const [selectedPool] = draft.field('selectedPool'), [selectedPolicy] = draft.field('selectedPolicy');
  const [seed] = draft.field('seed'), [manualSteps, setSteps] = draft.field('steps');
  const [busy, setBusy] = useState(false);
  const [selected, setSelected] = useState<TrainingRun | null>(null);
  const uploadedRevision = readGuidedValue<GuidedRevision>(revisionJson);
  const registeredRevision = datasetRevisions.find(revision => String(revision.id) === selectedDataset);
  const revision = uploadedRevision && String(uploadedRevision.id) === selectedDataset ? uploadedRevision :
    registeredRevision?.metadata && registeredRevision.row_count != null ? registeredRevision as GuidedRevision : null;
  const [earlyStop, setEarlyStop] = draft.field('earlyStop'), [earlyPatience, setEarlyPatience] = draft.field('earlyPatience');
  const [teacher] = draft.field('teacher'), [distillTemperature] = draft.field('distillTemperature'), [distillAlpha] = draft.field('distillAlpha');
  const selectedModel = models.find(model => String(model.id) === base);
  // A teacher only applies to a model that can learn from one; switching models drops it from the request.
  const [scaleSettings, setScaleSettings] = draft.field('scaleSettings');
  const scaleModel = isScaleModel(selectedModel);
  const [archLayers] = draft.field('archLayers'), [archHeads] = draft.field('archHeads'), [archEmbd] = draft.field('archEmbd');
  const [archSpec] = draft.field('archSpec');
  const configuration = { ...trainingDefaults, mode, recipe, base, tokenizer, runner, selectedDataset, selectedPool, selectedPolicy,
    seed, steps: manualSteps, learningRate, validationInterval, preset, project, earlyStop, earlyPatience,
    teacher: distillationRole(selectedModel) === 'student' ? teacher : '', distillTemperature, distillAlpha,
    scaleSettings: scaleModel ? scaleSettings || '{}' : '', archLayers, archHeads, archEmbd, archSpec };
  const steps = trainingStepCount(configuration, revision);
  const plan = guidedPlan(revision, recipe === 'lora_adapter');
  const modelLabel = modelName || selectedModel?.model_name || '';
  const datasetLabel = registeredRevision?.dataset_name || (revision?.dataset_name ?? '');
  const canReview = !!tokenizer && (recipe === 'scratch_pretraining' || !!base) && Number.isInteger(steps) && steps > 0 && steps <= (scaleModel ? SCALE_MAX_STEPS : 3000) &&
    (mode === 'simulation' || !!selectedDataset && !!selectedPool && !!selectedPolicy && !!runner);
  const focusRun = latestTrainingRun(runs, currentRunId);
  function prepareModel(inputs: GuidedInputs, name: string) {
    const fields = preparedTrainingFields(inputs, name);
    for (const key of Object.keys(fields) as Array<keyof typeof fields>) draft.field(key)[1](fields[key]);
    setPreset('recommended');
    void loadDependencies();
  }
  function prepareDataset(value: GuidedRevision) {
    setSelectedDataset(String(value.id)); setRevisionJson(JSON.stringify(value)); setPreset('recommended');
    void loadDependencies();
  }
  /** Start the next fine-tune at the examples step; the base model stays selected. */
  function startNewRun() {
    setSelectedDataset(''); setRevisionJson(''); draft.field('name')[1](''); draft.field('resumeJson')[1](''); draft.field('columnMappingJson')[1]('{"mode":"auto"}');
    setPreset('recommended'); setAdvanced(false); setPreflight(null); setGuidedStage(base ? 1 : 0);
    navigateTab('configure');
  }
  const [preflight, setPreflight] = useState<PreflightReport | null>(null);
  const [preflightBusy, setPreflightBusy] = useState(false);
  const preflightGeneration = useRef(0);
  useEffect(() => {
    preflightGeneration.current += 1;
    setPreflight(null); setPreflightBusy(false); setPilotReport(null); setPilotBusy(false);
  }, [mode, recipe, tokenizer, base, selectedDataset, selectedPool, selectedPolicy, runner, steps, seed, learningRate, validationInterval, pilotSteps, scaleSettings, token, refreshKey]);

  const loadDependencies = useCallback(async (signal?: AbortSignal) => {
    setLoading(true);
    setError(null);
    try {
      const [r, toks, m, dRes, pRes, bRes, manifests] = await Promise.all([
        allResources<TrainingRun>('/api/v1/training-runs/', token, signal),
        allResources<Tokenizer>('/api/v1/tokenizers/', token, signal),
        allResources<ModelVersion>('/api/v1/model-versions/', token, signal),
        allResources<DatasetRevision>('/api/v1/dataset-revisions/', token, signal).catch(() => [] as DatasetRevision[]),
        allResources<WorkerPool>('/api/v1/worker-pools/', token, signal).catch(() => [] as WorkerPool[]),
        allResources<BudgetPolicy>('/api/v1/budget-policies/', token, signal),
        allResources<Runner>('/api/v1/runner-manifests/', token, signal),
      ]);
      if (!signal?.aborted) {
        setRuns(r); setRunsRefreshedAt(Date.now()); setProgressError(null);
        if (r.some(run => run.status === 'completed')) retireFirstRun(getActiveProjectId());
        setSelected(current => current ? r.find(run => run.run_id === current.run_id) || null : null);
        setTokenizers(toks); setModels(m);
        setDatasetRevisions(dRes.filter(d => d.state === 'published'));
        setPools(pRes.filter(p => p.status === 'active'));
        setPolicies(bRes.filter(p => p.enabled && p.unit === 'training_steps' && !p.currency));
        setRunners(manifests.filter(item => item.enabled && item.compatibility.contract_digest));
      }
    } catch (e) {
      if (!signal?.aborted) { setRuns([]); setTokenizers([]); setModels([]); setError(errorMessage(e)); }
    } finally {
      if (!signal?.aborted) setLoading(false);
    }
  }, [token]);

  useEffect(() => {
    const c = new AbortController();
    void loadDependencies(c.signal);
    return () => c.abort();
  }, [loadDependencies, refreshKey, retry]);

  useEffect(() => {
    const id = new URLSearchParams(routeHash.split('?')[1]).get('run');
    if (!id) return;
    if (tab === 'current-run') setCurrentRunId(id);
    else if (tab === 'history') setSelected(runs.find(run => run.run_id === id) || null);
  }, [routeHash, runs]);

  const progressRequest = useRef(false);
  const refreshProgress = useCallback(async (signal?: AbortSignal) => {
    if (progressRequest.current) return;
    progressRequest.current = true;
    try {
      const values = await allResources<TrainingRun>('/api/v1/training-runs/', token, signal);
      if (!signal?.aborted) {
        setRuns(values); setRunsRefreshedAt(Date.now()); setProgressError(null);
        setSelected(current => current ? values.find(run => run.run_id === current.run_id) || null : null);
      }
    } catch (e) { if (!signal?.aborted) setProgressError(errorMessage(e)); }
    finally { progressRequest.current = false; }
  }, [token]);
  const hasActiveRuns = runs.some(run => ['pending', 'running'].includes(run.status));
  useEffect(() => {
    if (!hasActiveRuns) return;
    const controller = new AbortController();
    const timer = setInterval(() => { if (document.visibilityState === 'visible') void refreshProgress(controller.signal); }, 3000);
    return () => { controller.abort(); clearInterval(timer); };
  }, [hasActiveRuns, refreshProgress]);

  const referenceRuntime = ['modelanvil.cpu-character-sft.v1', 'modelanvil.general-transformer-sft.v1'].includes(selectedModel?.architecture_ref || '');
  const validationExamples = revision?.metadata.split_counts.validation ?? 0;
  function launchPayload() { return trainingLaunchPayload(configuration, steps, referenceRuntime, validationExamples); }
  function requestKey(inputs: Record<string, unknown>) {
    const fingerprint = JSON.stringify(inputs);
    if (launchKey && launchInputs === fingerprint) return launchKey;
    const key = crypto.randomUUID(); setLaunchKey(key); setLaunchInputs(fingerprint); return key;
  }

  async function create(e: React.FormEvent) {
    e.preventDefault();
    if (!canReview || setupBusy || pilotBusy || (mode === 'worker' && (preflight?.status !== 'approved' || !preflight.preflight_token))) return;
    setBusy(true); setError(null); setNotice('');
    try {
      const inputs = launchPayload();
      const key = requestKey(inputs);
      const body = JSON.stringify({ ...inputs, ...(mode === 'worker' ? { preflight_token: preflight?.preflight_token } : {}) });
      const run = await apiRequest<TrainingRun>('/api/v1/training-runs/', token, { method: 'POST', headers: { 'Idempotency-Key': key }, body });
      setLaunchKey(''); setLaunchInputs('');
      setCurrentRunId(run.run_id);
      setNotice(t('train.started'));
      setPreflight(null); navigateTab('current-run', run.run_id); requestAnimationFrame(() => tabPanel.current?.focus());
      setRuns(current => [run, ...current]);
      setSelected(run);
    } catch (e) {
      setError(errorMessage(e));
      if (e instanceof ApiRequestError && e.status === 400) setPreflight(null);
    } finally {
      setBusy(false);
    }
  }

  async function cancelRun(runId: string) {
    setBusy(true); setError(null);
    try {
      const updated = await apiRequest<TrainingRun>(`/api/v1/training-runs/${runId}/cancel/`, token, { method: 'POST' });
      setNotice(updated.status === 'cancelled' ? t('train.cancelled') : t('train.cancelRequested'));
      setRuns(current => current.map(r => (r.run_id === runId ? updated : r)));
      setSelected(updated);
      if (tab === 'current-run') setCurrentRunId(runId);
    } catch (e) { setError(errorMessage(e)); }
    finally { setBusy(false); }
  }

  async function runPreflight() {
    if (!canReview || setupBusy) return;
    const generation = ++preflightGeneration.current;
    setPreflightBusy(true); setError(null); setPreflight(null);
    try {
      const report = await apiRequest<PreflightReport>('/api/v1/training-runs/preflight/', token, { method: 'POST', body: JSON.stringify(launchPayload()) });
      if (generation === preflightGeneration.current) setPreflight(report);
    } catch (e) { if (generation === preflightGeneration.current) setError(errorMessage(e)); }
    finally { if (generation === preflightGeneration.current) setPreflightBusy(false); }
  }

  async function previewPilot() {
    const generation = ++preflightGeneration.current;
    setPilotBusy(true); setError(null); setPilotReport(null);
    try { const report = await apiRequest<PreflightReport>('/api/v1/training-runs/preflight/', token, { method: 'POST', body: JSON.stringify({ ...launchPayload(), total_steps: Number(pilotSteps), purpose: 'pilot' }) }); if (generation === preflightGeneration.current) setPilotReport(report); }
    catch (e) { if (generation === preflightGeneration.current) setError(errorMessage(e)); } finally { if (generation === preflightGeneration.current) setPilotBusy(false); }
  }
  async function launchPilot() {
    if (pilotReport?.status !== 'approved' || !pilotReport.preflight_token || !canReview || busy || setupBusy || pilotBusy) return;
    setPilotBusy(true); setError(null);
    try {
      const inputs = { ...launchPayload(), total_steps: Number(pilotSteps), purpose: 'pilot' };
      const key = requestKey(inputs);
      const body = JSON.stringify({ ...inputs, preflight_token: pilotReport.preflight_token });
      const run = await apiRequest<TrainingRun>('/api/v1/training-runs/', token, { method: 'POST', headers: { 'Idempotency-Key': key }, body });
      setLaunchKey(''); setLaunchInputs(''); setPilotReport(null); setRuns(current => [run, ...current]); setSelected(run); setCurrentRunId(run.run_id); navigateTab('current-run', run.run_id);
      setNotice(t('train.pilotQueued', { steps: pilotSteps }));
    } catch (e) { setError(errorMessage(e)); } finally { setPilotBusy(false); }
  }
  const compared = comparisonIds.split(',').filter(Boolean).map(id => runs.find(run => run.run_id === id)).filter((run): run is TrainingRun => !!run);
  const compareBlocked = comparisonBlockers(compared);
  // Arriving from Datasets or Models preselects the resource and stays in the wizard.
  const handoffError = useResourceHandoff(token, (kind, value) => {
    if (kind === 'model-version') { setBase(String(value.id)); setTokenizer(String(value.tokenizer || '')); setGuidedStage(selectedDataset ? 2 : 1); }
    else { setSelectedDataset(String(value.id)); setGuidedStage(base ? 2 : 0); }
    setModelName(''); setPreset('recommended'); setAdvanced(false); setPreflight(null);
  });
  // A build link (#training?tab=configure&build=<id>, e.g. from the Overview scorecard) opens that build on the Describe card.
  const [buildRequest, setBuildRequest] = useState<{ id: string; key: number } | null>(null);
  useEffect(() => {
    const query = new URLSearchParams(routeHash.split('?')[1]);
    const id = query.get('build');
    if (!id) return;
    setAdvanced(false);
    setBuildRequest({ id, key: Date.now() });
    query.delete('build');
    window.history.replaceState(null, '', `#training?${query}`);
    setRouteHash(window.location.hash);
  }, [routeHash]);
  // A description from the Overview hero (#training?describe=<text>) is drafted on the Describe card, then dropped from the address.
  const [describeText, setDescribeText] = useState('');
  useEffect(() => {
    const query = new URLSearchParams(routeHash.split('?')[1]);
    const text = query.get('describe');
    if (text === null) return;
    if (text.trim()) { setAdvanced(false); setDescribeText(text); }
    query.delete('describe');
    window.history.replaceState(null, '', `#training?${query}`);
    setRouteHash(window.location.hash);
  }, [routeHash]);
  // "Train again" from a run report: same model and examples, plus the change its verdict suggests.
  const [retrainNote, setRetrainNote] = useState('');
  useEffect(() => {
    const query = new URLSearchParams(routeHash.split('?')[1]);
    const id = query.get('retrain');
    if (!id || loading) return;
    const source = runs.find(run => run.run_id === id);
    if (source) {
      const { fix, changes } = retrainSuggestion(source);
      for (const key of Object.keys(changes) as Array<keyof typeof changes>) draft.field(key)[1](changes[key] as never);
      setRevisionJson(''); setModelName(''); setAdvanced(false); setPreflight(null); setGuidedStage(changes.base && changes.selectedDataset ? 2 : changes.base ? 1 : 0);
      setRetrainNote(t(`retrain.${fix}` as MessageKey, { run: trainingRunLabel(runs, id), steps: changes.steps ?? '', rate: changes.learningRate ?? '' }));
    } else setRetrainNote(t('retrain.missing'));
    query.delete('retrain');
    window.history.replaceState(null, '', `#training?${query}`);
    setRouteHash(window.location.hash);
  }, [routeHash, loading, runs]);
  const tabs: Array<{ value: TrainingTab; label: string }> = [{ value: 'configure', label: t('train.tab.configure') }, { value: 'current-run', label: t('train.tab.currentRun') }, { value: 'history', label: t('train.tab.history') }, { value: 'sweeps', label: t('train.tab.sweeps') }];
  const locked = busy || setupBusy || pilotBusy;
  const historicalRuns = [...runs].sort((a, b) => Date.parse(b.created_at) - Date.parse(a.created_at));
  const runLabel = (id: string) => trainingRunLabel(runs, id);
  const runHref = (r: TrainingRun) => runHash('training', r.run_id);
  const showSummary = advanced || !!(base && selectedDataset);

  return <div className="training-page">
    <PageActions><Button type="button" variant="primary" hidden={tab === 'configure'} disabled={!token.trim() || loading} onClick={startNewRun}>{t('train.newRun')}</Button></PageActions>
    <TabList label={t('train.workspace')}>
      {tabs.map(item => <Tab key={item.value}
        type="button" id={`training-tab-${item.value}`} aria-controls={`training-panel-${item.value}`}
        aria-selected={tab === item.value} tabIndex={tab === item.value ? 0 : -1}
        onClick={() => navigateTab(item.value)}>{item.label}{item.value === 'current-run' && hasActiveRuns && <span className="training-live-dot" aria-label={t('train.active')} />}</Tab>)}
    </TabList>
    {handoffError && <p role="alert">{handoffError}</p>}
    <ResourceState loading={loading} error={error} onRetry={() => setRetry(v => v + 1)} />
    {notice && <Notice tone="success" role="status">{notice}</Notice>}
    {retrainNote && tab === 'configure' && <Notice tone="info" role="status" className="training-retrain-note"><RotateCcw size={16} aria-hidden="true" /><span>{retrainNote}</span><Button type="button" variant="quiet" size="sm" onClick={() => setRetrainNote('')}>{t('common.close')}</Button></Notice>}

    <div id="training-panel-configure" role="tabpanel" aria-labelledby="training-tab-configure" hidden={tab !== 'configure'}>
      <div className="training-config-toolbar" data-ui="toolbar">
        <div data-ui="toolbar-filters">{!advanced && mode === 'worker' && <JourneySteps steps={[t('train.guide.model'), t('train.guide.examples'), t('train.guide.plan')]} current={guidedStage} compact label={t('train.prepareSteps')} />}</div>
        <div data-ui="toolbar-actions"><Button type="button" aria-expanded={advanced} aria-controls="training-advanced-settings" disabled={locked || preflightBusy}
          onClick={() => { setAdvanced(value => !value); if (advanced) setGuidedStage(base && selectedDataset ? 2 : base ? 1 : 0); }}>{advanced ? t('train.hideAdvanced') : t('train.advanced')}</Button></div>
      </div>
      <div className={`training-config-layout${showSummary ? '' : ' training-config-guided'}`}>
        <div className="training-config-fields">
          <div hidden={advanced || mode !== 'worker'}>
            <DescribeModel token={token} disabled={locked || setupBusy} openRequest={buildRequest} initialText={describeText} onApply={brief => setTeacherPreset({ ...brief, key: Date.now() })} />
            <GuidedFineTune token={token} draft={draft} modelLabel={modelLabel} datasetLabel={datasetLabel} datasetRevisionId={registeredRevision?.revision_id || revision?.revision_id}
            onModelPrepared={prepareModel} onDatasetPrepared={prepareDataset} onBusyChange={setSetupBusy} teacherPreset={teacherPreset} /></div>
          <form id="training-launch" onSubmit={create}>
            <fieldset disabled={locked || preflightBusy} className="training-fieldset">
              <div id="training-advanced-settings">{advanced && <AdvancedTrainingForm draft={draft} tokenizers={tokenizers} models={models} datasetRevisions={datasetRevisions} pools={pools} policies={policies} runners={runners}
                loading={loading} busy={busy || preflightBusy} hardware={hardware} referenceRuntime={referenceRuntime} token={token} refreshKey={refreshKey} />}</div>
              {(advanced || selectedDataset) && <TrainingPlanPicker preset={preset} onPreset={setPreset} manualSteps={manualSteps} onSteps={setSteps} steps={steps} revision={revision} plan={plan} synthetic={mode === 'simulation'} canReview={canReview}
                earlyStop={{ enabled: earlyStop === 'on', patience: earlyPatience, onEnabled: value => setEarlyStop(value ? 'on' : ''), onPatience: setEarlyPatience,
                  blocker: earlyStopBlocker({ synthetic: mode === 'simulation', referenceRuntime, preset, validation: validationExamples, steps }) }} />}
            </fieldset>
          </form>
          {base && recipe !== 'scratch_pretraining' && <TrainingAdvice token={token} base={base} dataset={selectedDataset} hardware={adviceHardware(hardware.workers)}
            current={{ recipe, steps, learningRate, training: scaleModel ? scaleSettings || '{}' : '' }} allowLearningRate={mode === 'simulation' || referenceRuntime} disabled={locked || preflightBusy}
            onApply={changes => {
              if (changes.recipe) setRecipe(changes.recipe);
              if (changes.steps) { setPreset('custom'); setSteps(changes.steps); }
              if (changes.learningRate) setLearningRate(changes.learningRate);
              if (changes.training) setScaleSettings(changes.training);
              setNotice(changes.training ? t('scale.appliedAll') : t('train.adviceApplied'));
            }} />}
          {base && scaleModel && mode === 'worker' && <ScaleTrainingSettings token={token} base={base} recipe={recipe} steps={steps} hardware={adviceHardware(hardware.workers)}
            value={parseScaleSettings(scaleSettings)} disabled={locked || preflightBusy} onChange={next => setScaleSettings(JSON.stringify(next))}
            onRecipe={next => setRecipe(next)} />}
          {advanced && mode === 'worker' && <Disclosure summary={t('train.pilot.summary')}>
            <Select label={t('train.pilot.steps')} hint={t('train.pilot.stepsHint')} value={pilotSteps} onChange={e => setPilotSteps(e.target.value)} disabled={locked} options={['1', '2', '3', '5', '10'].map(value => ({ value, label: value }))} />
            <div data-ui="actions"><Button type="button" disabled={locked || !canReview} onClick={() => void previewPilot()}>{t('train.pilot.preflight')}</Button></div>
            {pilotReport && <PreflightChecklist report={pilotReport} busy={locked} title={t('train.pilot.preflightTitle')} launchLabel={t('train.pilot.start')} onLaunch={() => void launchPilot()} onRefresh={() => void previewPilot()} />}
          </Disclosure>}
          {advanced && <SweepPlanner token={token} basePayload={launchPayload} allowLearningRate={mode === 'simulation' || referenceRuntime} disabled={locked || !canReview}
            onLaunched={launched => { setRuns(current => [...launched, ...current]); setNotice(t('train.sweepStarted', { count: launched.length })); navigateTab('sweeps'); }} />}
          <Disclosure summary={t('train.savedConfiguration')} variant="quiet"><DraftIndicator draft={draft} disabled={locked || preflightBusy} /></Disclosure>
        </div>
        {!showSummary && mode === 'worker' && <GuidedTrainingAside current={guidedStage} />}
        {showSummary && <RunSummary model={base ? modelLabel || t('train.summary.modelNumber', { id: base }) : recipe === 'scratch_pretraining' ? t('train.summary.randomInit') : t('train.summary.chooseModel')}
          dataset={selectedDataset ? datasetLabel || t('train.summary.versionNumber', { id: selectedDataset }) : t('train.summary.chooseDataset')} recipe={recipe}
          compute={mode === 'simulation' ? t('train.syntheticRun') : pools.find(pool => String(pool.id) === selectedPool)?.name || t('train.summary.computeLater')}
          steps={steps} synthetic={mode === 'simulation'} canReview={canReview} busy={locked} checking={preflightBusy} onPreflight={() => void runPreflight()} />}
      </div>
      {preflight && <PreflightChecklist report={preflight} busy={locked || preflightBusy} form="training-launch" compact={!advanced} onRefresh={() => void runPreflight()} />}
      <div className="training-plugin-panels"><PluginPanels token={token} placement="training" /></div>
    </div>

    <div ref={tabPanel} tabIndex={-1} id="training-panel-current-run" role="tabpanel" aria-labelledby="training-tab-current-run" hidden={tab !== 'current-run'}>
      <div data-ui="toolbar" className="training-run-toolbar"><div data-ui="toolbar-filters">
        <Select aria-label={t('train.currentRunSelect')} value={focusRun?.run_id || ''} onChange={event => { setCurrentRunId(event.target.value); navigateTab('current-run', event.target.value); }}>
          <option value="">{t('train.selectRun')}</option>{historicalRuns.map(run => <option key={run.run_id} value={run.run_id}>{runLabel(run.run_id)} · {trainingMethodLabel(run.recipe_type)} · {run.status}</option>)}
        </Select>
      </div></div>
      {!loading && !focusRun && <EmptyState kind="runs" layout="centered" title={currentRunId ? t('train.unavailable') : funTitle(t('train.empty.title'), 'fun.empty.trainingRun')} description={currentRunId ? t('train.unavailableHint') : t('train.empty.description')} action={<Button type="button" onClick={() => navigateTab('configure')}>{t('train.newRun')}</Button>} />}
      {focusRun && tab === 'current-run' && <CurrentRun run={focusRun} label={runLabel(focusRun.run_id)} refreshedAt={runsRefreshedAt} progressError={progressError} onRefresh={() => void refreshProgress()} onCancel={cancelRun} busy={busy} token={token} tokenizers={tokenizers} models={models} />}
    </div>

    <div id="training-panel-sweeps" role="tabpanel" aria-labelledby="training-tab-sweeps" hidden={tab !== 'sweeps'}>
      {tab === 'sweeps' && <SweepResults runs={historicalRuns} runHref={runHref} onStart={() => { setAdvanced(true); navigateTab('configure'); }} />}
    </div>

    <div id="training-panel-history" role="tabpanel" aria-labelledby="training-tab-history" hidden={tab !== 'history'}>
      <RunHistory runs={historicalRuns} models={models} datasets={datasetRevisions} selectedId={selected?.run_id} comparisonIds={comparisonIds} onComparisonChange={setComparisonIds} compared={compared} compareBlocked={compareBlocked}
        runLabel={runLabel} runHref={runHref} onInspect={run => { setSelected(run); navigateTab('history', run.run_id); }} onMonitor={run => { setCurrentRunId(run.run_id); navigateTab('current-run', run.run_id); }} />
      {selected && tab === 'history' && <RunDetailsPanel run={selected} label={runLabel(selected.run_id)} tokenizers={tokenizers} models={models} token={token} variant="history" busy={busy} onCancel={cancelRun} onClose={() => { setSelected(null); navigateTab('history'); }}>
        {selected.status === 'completed' && <ModelExport key={`export-${selected.run_id}`} runId={selected.run_id} options={selected.export_options || []} token={token} checkpointStep={selected.quality_summary?.selected_step ?? selected.total_steps} synthetic={selected.runtime?.execution_mode === 'simulation'} />}
      </RunDetailsPanel>}
    </div>
  </div>;
}
