import { pickedModel, shownModel, shownRevision, type BuiltVersionName } from '../api/model-names';
import { ListPlus, PanelRightOpen, Plus } from 'lucide-react';
import { Identifier } from '../components/shared/Identifier';
import { ImprovementDecision, type Decision } from '../components/evaluation/ImprovementDecision';
import { GuidedEvaluation, type GuidedEvaluationPreparation, type GuidedEvaluationRun } from '../components/evaluation/GuidedEvaluation';
import { ImprovementReport, ReviewedModelExport, type DecisionReport } from '../components/evaluation/ImprovementReport';
import { evaluationSelection } from '../api/improvement';
import { Button, Checkbox, Dialog, Disclosure, KeyValueList, LinkButton, Notice, RecordTable, Section, Select, StatusBadge, TextControl, When } from '../components/ui';
import { EmptyState } from '../components/shared/Feedback';
import { MetricComparison } from '../components/shared/MetricComparison';
import { EvaluationVerdict } from '../components/evaluation/EvaluationVerdict';
import { summarizeEvaluation } from '../components/evaluation/evaluation-summary';
import { ResourcePicker } from '../components/shared/ResourcePicker';
import { resourceHash } from '../api/resource-routes';
import { RecordListEditor } from '../components/shared/FormEditors';
import { evaluationFields, recordsInput } from '../components/shared/form-data';
import { useResourceHandoff } from '../components/shared/ResourceHandoff';
import { useDraft, DraftIndicator } from '../components/shared/Draft';
import { EvaluationCase } from '../components/shared/DataInspector';
import { useEffect, useId, useRef, useState } from 'react';
import { filterRuns } from '../api/run-filter';
import { apiPage, apiRequest, errorMessage, nextPagePath } from '../api/client';
import { allResources, type RegisteredModel } from '../api/resources';
import { ResourceState } from '../components/shared/ResourceState';
import { runHash } from '../api/runs';
import { statusLabel } from '../api/status';
import { BarChart, ChartPanel, ChartEmpty, MetricsChart, SegmentBar } from '../components/shared/Charts';
import { pluginContributions, pluginMetricValue, scorerLabel, scorerRequest, type Contributions } from '../api/plugins';
import { PluginPanels } from '../components/plugins/PluginPanels';
import './styles/ml-pages.css';
import './styles/improvement.css';
import { DecisionReport as DecisionGateReport, type DecisionReportData } from '../components/evaluation/DecisionReport';
import { DevelopmentHandoff } from '../components/evaluation/DevelopmentHandoff';
import { evidenceTitle } from '../api/evidence-label';
import { ArenaLeaderboard } from '../components/evaluation/ArenaLeaderboard';
import { RegressionTests } from '../components/evaluation/RegressionTests';
import { StressTest } from '../components/evaluation/StressTest';
import { ModelShowdown } from '../components/evaluation/ModelShowdown';
import { useFunTitle } from '../components/delight/useFun';
import { t, tp } from '../i18n';
import { madeName } from '../api/made-names';

interface Suite { id: number; suite?: number; suite_version_id: string; suite_name: string; revision_no: number; cases_count: number; source_group_count?: number | null; blind_test?: boolean; scorer_type: string; scorer_config?: { plugin?: string; plugin_version?: string; metric?: { name?: string } } | null; protected_role: string }
interface Metric { key: string; slice_name: string; value: number; sample_count: number; uncertainty_interval: unknown }
interface Coverage { completed: number; missing: number | null; failed: number; total: number | null }
interface Comparison { compatible: boolean; reason: string }
interface Pins { scorer_version?: string; decoding?: string; prompt_format?: string; device?: string; runtime?: string; training_overlap?: string; environment?: { runtime?: string; device?: string; prompt_format?: string; decoding?: string } }
interface Pool { id: number; name: string; status: string }
interface Budget { policy_id: string; name: string; unit: string; enabled: boolean; allowance?: { remaining_amount: string } }
const isActiveRun = (run: Run) => Boolean(run.job) && ['pending', 'running'].includes(run.status);
interface Run { candidate_name?: string; baseline_name?: string; candidate_built_version?: BuiltVersionName | null; baseline_built_version?: BuiltVersionName | null; decision_report?: DecisionReport; improvement_decision?: Decision | null; job?: string | null; protocol_ref?: { completed_cases?: number; total_cases?: number; decoding?: string; pins?: Pins }; case_coverage?: Coverage; comparison?: Comparison; execution_evidence?: { level: string; source: string }; run_id: string; suite_version: number; candidate_model_version: number; baseline_model_version: number | null; status: string; metrics: Metric[]; baseline_metrics?: Metric[]; created_at: string }
interface Case { result_id: string; case_id: string; input_prompt: string; candidate_output: string; expected_output: string; score: number | null; passed: boolean; failure_reason: string; slice_name: string; baseline_output?: string | null; baseline_score?: number | null }

export function EvaluationPage({ token, refreshKey }: { token: string; refreshKey: number }) {
  const funTitle = useFunTitle();
  const setupFormId = useId(), suiteFormId = useId();
  const draft = useDraft('evaluation', { pool: '', budget: '', showSuiteForm: false as boolean, suiteName: '', suiteTarget: '', suiteScorer: 'exact_match', suiteRole: 'protected_eval', suiteCases: '[{\n  "case_id": "case-1",\n  "input_prompt": "Hello",\n  "expected_output": "hello",\n  "slice": "general",\n  "source_group_id": "held-out"\n}]', maxTokens: '8', setup: false as boolean, suite: '', candidate: '', baseline: '' });
  const [runs, setRuns] = useState<Run[]>([]); const [models, setModels] = useState<RegisteredModel[]>([]); const [suites, setSuites] = useState<Suite[]>([]);
  const [pools, setPools] = useState<Pool[]>([]); const [budgets, setBudgets] = useState<Budget[]>([]); const [pool, setPool] = draft.field('pool'); const [budget, setBudget] = draft.field('budget');
  const [loading, setLoading] = useState(true); const [error, setError] = useState<string | null>(null); const [retry, setRetry] = useState(0); const [selectedPoll, setSelectedPoll] = useState(0); const [busy, setBusy] = useState(false); const [notice, setNotice] = useState('');
  const [runQuery, setRunQuery] = useState('');
  const [showSuiteForm, setShowSuiteForm] = draft.field('showSuiteForm'); const [suiteName, setSuiteName] = draft.field('suiteName'); const [suiteTarget, setSuiteTarget] = draft.field('suiteTarget'); const [suiteScorer, setSuiteScorer] = draft.field('suiteScorer'); const [suiteRole, setSuiteRole] = draft.field('suiteRole'); const [suiteCases, setSuiteCases] = draft.field('suiteCases'); const [maxTokens, setMaxTokens] = draft.field('maxTokens');
  const [setup, setSetup] = draft.field('setup'); const [suite, setSuite] = draft.field('suite'); const [candidate, setCandidate] = draft.field('candidate'); const [baseline, setBaseline] = draft.field('baseline');
  const [route, setRoute] = useState(() => evaluationSelection(window.location.hash));
  const [selectedId, setSelectedId] = useState(() => route.evaluationRun); const [cases, setCases] = useState<Case[]>([]); const [casesLoading, setCasesLoading] = useState(false); const [next, setNext] = useState<string | null>(null); const [failuresOnly, setFailuresOnly] = useState(false);
  const selected = runs.find(r => r.run_id === selectedId);
  const [generatedMax, setGeneratedMax] = useState(32);
  const [gateReport, setGateReport] = useState<DecisionReportData | null | undefined>(undefined);
  const [plugins, setPlugins] = useState<Contributions | null>(null);
  useEffect(() => { let live = true; pluginContributions(token).then(value => { if (live) setPlugins(value); }).catch(() => { if (live) setPlugins(null); }); return () => { live = false; }; }, [token, refreshKey]);
  const [testSetsKey, setTestSetsKey] = useState(0);
  useEffect(() => { const c = new AbortController();
    apiRequest<{ generated_tokens?: number }>('/api/v1/capability-ledger/', token, { signal: c.signal }).then(result => { if (!c.signal.aborted && Number.isInteger(result.generated_tokens) && (result.generated_tokens || 0) >= 1) setGeneratedMax(result.generated_tokens as number); }).catch(() => {});
    return () => c.abort();
  }, [token]);
  useEffect(() => { const c = new AbortController(); setGateReport(undefined); if (!selectedId) return () => c.abort();
    apiRequest<DecisionReportData>(`/api/v1/evaluation-runs/${selectedId}/decision-report/`, token, { signal: c.signal }).then(result => { if (!c.signal.aborted) setGateReport(result); }).catch(() => { if (!c.signal.aborted) setGateReport(null); });
    return () => c.abort();
  }, [selectedId, token, refreshKey, retry, selectedPoll]);
  const runLabel = (id: string) => t('eval.runNumber', { number: String(runs.findIndex(item => item.run_id === id) + 1) });
  const modelName = (id: number | null) => models.find(m => m.id === id) ? shownRevision(models.find(m => m.id === id)!) : id === null ? t('common.none') : t('eval.modelUnavailable');
  const sideName = (run: Run, side: 'candidate' | 'baseline') => shownModel({ name: run[`${side}_name`], built_version: run[`${side}_built_version`] }) || modelName(run[`${side}_model_version`]);
  useEffect(() => { const changed = () => { const value = evaluationSelection(window.location.hash); setRoute(value); if (value.evaluationRun) setSelectedId(value.evaluationRun); }; window.addEventListener('hashchange', changed); return () => window.removeEventListener('hashchange', changed); }, []);
  function selectRun(id: string) { setSelectedId(id); window.location.hash = id ? `evaluation?run=${encodeURIComponent(id)}` : 'evaluation'; }
  function prepared(value: GuidedEvaluationPreparation) {
    setRuns(current => [value.evaluation as Run, ...current.filter(item => item.run_id !== value.evaluation.run_id)]);
    setSuites(current => [value.suite, ...current.filter(item => item.id !== value.suite.id)]);
    setSelectedId(value.evaluation.run_id); setPool(String(value.launch.pool)); setBudget(value.launch.budget_policy_id); setMaxTokens(String(value.launch.max_tokens)); setSetup(false);
  }
  function queued(value: GuidedEvaluationRun) { setRuns(current => current.map(item => item.run_id === value.run_id ? value as Run : item)); setSelectedId(value.run_id); setRetry(value => value + 1); }
  useEffect(() => { const c = new AbortController(); setLoading(true); setError(null);
    Promise.all([allResources<Run>('/api/v1/evaluation-runs/', token, c.signal), allResources<RegisteredModel>('/api/v1/model-versions/', token, c.signal), allResources<Suite>('/api/v1/evaluation-suite-versions/', token, c.signal), allResources<Pool>('/api/v1/worker-pools/', token, c.signal), allResources<Budget>('/api/v1/budget-policies/', token, c.signal)])
      .then(([r, m, s, p, b]) => { if (!c.signal.aborted) { setRuns(r); setModels(m); setSuites(s); setPools(p.filter(v => v.status === 'active')); setBudgets(b.filter(v => v.enabled && v.unit === 'evaluation_cases')); const requested = evaluationSelection(window.location.hash).evaluationRun; setSelectedId(current => requested ? r.some(run => run.run_id === requested) ? requested : '' : r.some(run => run.run_id === current) ? current : r[0]?.run_id || ''); if (requested && !r.some(run => run.run_id === requested)) setError(t('eval.notInProject')); } }).catch(e => { if (!c.signal.aborted) setError(errorMessage(e)); }).finally(() => { if (!c.signal.aborted) setLoading(false); });
    return () => c.abort();
  }, [token, refreshKey, retry]);
  useEffect(() => { const c = new AbortController(); setCases([]); setNext(null); setCasesLoading(false); if (!selectedId) return () => c.abort(); setCasesLoading(true);
    apiPage<Case>(`/api/v1/evaluation-runs/${selectedId}/cases/`, token, c.signal).then(p => { if (!c.signal.aborted) { setCases(p.results); setNext(p.next || null); } }).catch(e => { if (!c.signal.aborted) setError(errorMessage(e)); }).finally(() => { if (!c.signal.aborted) setCasesLoading(false); }); return () => c.abort();
  }, [selectedId, token, refreshKey, retry, selectedPoll]);
  // While a run executes, refresh only the evaluation list, and the selected run's cases while it changes.
  // Models, suites, pools and budgets do not change with run progress, so they load once.
  const hasActiveRun = runs.some(isActiveRun);
  const runsRef = useRef(runs); runsRef.current = runs;
  const selectedRef = useRef(selectedId); selectedRef.current = selectedId;
  useEffect(() => {
    if (!hasActiveRun) return;
    const c = new AbortController(); let pending = false;
    const timer = window.setInterval(() => {
      if (pending || document.visibilityState !== 'visible') return;
      pending = true;
      allResources<Run>('/api/v1/evaluation-runs/', token, c.signal)
        .then(r => {
          if (c.signal.aborted) return;
          const before = runsRef.current.find(run => run.run_id === selectedRef.current), after = r.find(run => run.run_id === selectedRef.current);
          setRuns(r);
          if (after && (isActiveRun(after) || before?.status !== after.status)) setSelectedPoll(v => v + 1);
        })
        .catch(() => {})
        .finally(() => { pending = false; });
    }, 3000);
    return () => { c.abort(); window.clearInterval(timer); };
  }, [hasActiveRun, token]);
  async function create(e: React.FormEvent) {
    e.preventDefault(); setBusy(true); setError(null);
    try { const r = await apiRequest<Run>('/api/v1/evaluation-runs/', token, { method: 'POST', body: JSON.stringify({ suite_version: Number(suite), candidate_model_version: Number(candidate), baseline_model_version: baseline ? Number(baseline) : null }) }); setRuns(current => [r, ...current]); setSelectedId(r.run_id); setSetup(false); setNotice(t('eval.created', { status: statusLabel(r.status) })); }
    catch(e) { setError(errorMessage(e)); } finally { setBusy(false); }
  }
  async function registerSuite(e: React.FormEvent) {
    e.preventDefault(); setBusy(true); setError(null);
    try {
      const parsed = recordsInput(suiteCases, evaluationFields, 64, 'case_id');
      const version = await apiRequest<Suite>('/api/v1/evaluation-suites/register-cpu/', token, { method: 'POST', body: JSON.stringify({ name: suiteName.trim(), protected_role: suiteRole, ...scorerRequest(suiteScorer), cases: parsed, ...(suiteTarget ? { suite: Number(suiteTarget) } : {}) }) });
      setSuites(current => [version, ...current.filter(item => item.id !== version.id)]); setSuite(String(version.id)); setShowSuiteForm(false); if (!route.trainingRun) setSetup(true); const groupCount = version.source_group_count;
      const groupLabel = groupCount == null ? t('eval.groupsUnreported') : tp('eval.groups', groupCount);
      setNotice(t(version.protected_role === 'development' ? 'eval.suitePinnedDev' : 'eval.suitePinned', { revision: String(version.revision_no), groups: groupLabel }));
    } catch(e) { setError(errorMessage(e)); } finally { setBusy(false); }
  }
  async function executeSelected() {
    if (!selected) return; setBusy(true); setError(null);
    try {
      const updated = await apiRequest<Run>(`/api/v1/evaluation-runs/${selected.run_id}/execute/`, token, { method: 'POST', body: JSON.stringify({ max_tokens: Number(maxTokens), pool: Number(pool), budget_policy_id: budget }) });
      setRuns(current => current.map(r => r.run_id === updated.run_id ? updated : r)); setRetry(v => v + 1); setNotice(updated.execution_evidence?.level === 'fixture' ? t('eval.demoDone') : t('eval.queued'));
    } catch(e) { setError(errorMessage(e)); } finally { setBusy(false); }
  }
  async function loadMore() { if (!next) return; setBusy(true); setError(null); try { const p = await apiPage<Case>(nextPagePath(next, `/api/v1/evaluation-runs/${selectedId}/cases/`), token); setCases(current => [...current, ...p.results]); setNext(p.next || null); } catch(e) { setError(errorMessage(e)); } finally { setBusy(false); } }
  const suiteFamilies = [...suites.reduce((map, item) => { if (item.suite == null || item.blind_test) return map; const current = map.get(item.suite); if (!current || item.revision_no > current.revision_no) map.set(item.suite, item); return map; }, new Map<number, Suite>()).values()];
  async function handoff(corrections: { case_id: string; corrected_output: string }[], datasetName: string) {
    if (!selected) return; setBusy(true); setError(null);
    try {
      const result = await apiRequest<{ next_step: string }>(`/api/v1/evaluation-runs/${selected.run_id}/development-handoff/`, token, { method: 'POST', body: JSON.stringify({ corrections, dataset_name: datasetName }) });
      setNotice(result.next_step); setRetry(value => value + 1);
    } catch (e) { setError(errorMessage(e)); } finally { setBusy(false); }
  }
  const selectedSuite = suites.find(s => s.id === selected?.suite_version);
  const pins = selected?.protocol_ref?.pins;
  const environment = pins?.environment;
  const overlap = pins?.training_overlap === 'known_lineage_checked' ? t('eval.lineageChecked') : pins?.training_overlap === 'external_training_history_unknown' ? t('eval.historyUnknown') : t('common.notReported');
  const coverage = selected?.case_coverage;
  const recordedCases = coverage?.completed ?? selected?.protocol_ref?.completed_cases;
  const totalCases = coverage?.total ?? selected?.protocol_ref?.total_cases ?? selectedSuite?.cases_count;
  const missingCases = coverage?.missing ?? (typeof recordedCases === 'number' && typeof totalCases === 'number' ? Math.max(0, totalCases - recordedCases) : null);
  const loadedPassing = cases.filter(c => c.passed).length;
  const allSamples = t('eval.allSamples');
  const sliceCases = [...new Set(cases.map(c => c.slice_name || allSamples))].map(slice => ({ label: slice, value: cases.filter(c => (c.slice_name || allSamples) === slice).length, color: 0 }));
  const canQueue = !!selected && selected.status === 'pending' && !selected.job && !route.trainingRun && !selected.decision_report?.training_run_id;
  const shownRuns = filterRuns(runs, runQuery, r => [runLabel(r.run_id), r.run_id, modelName(r.candidate_model_version),
    modelName(r.baseline_model_version), madeName(suites.find(s => s.id === r.suite_version)?.suite_name ?? ''), statusLabel(r.status)]);
  const modelOptions = models.map(m => ({ value: String(m.id), id: m.model_version_id, ...pickedModel(m), state: m.state, href: resourceHash('model-version', m.model_version_id), description: m.capabilities?.evaluate.reason, unavailable: m.capabilities?.evaluate.eligible === false ? m.capabilities.evaluate.reason || t('eval.unavailable') : undefined }));

  const handoffError = useResourceHandoff(token, (kind, value) => { if (kind === 'model-version') { setCandidate(String(value.id)); setSetup(true); } });
  return <div className="ml-page">
    <Section title={t('eval.comparison')} description={t('eval.comparisonHint')} actions={<>
      {runs.length > 0 && <Select aria-label={t('eval.runToShow')} disabled={busy} value={selectedId} onChange={e => selectRun(e.target.value)}>
        <option value="">{t('eval.select')}</option>{runs.map(r => <option key={r.run_id} value={r.run_id}>{runLabel(r.run_id)} · {modelName(r.candidate_model_version)} · {statusLabel(r.status)}</option>)}
      </Select>}
      <Button type="button" variant="quiet" disabled={loading || busy || !token.trim()} onClick={() => setShowSuiteForm(true)}><ListPlus size={16} aria-hidden="true" />{t('eval.registerSuite')}</Button>
      <Button type="button" variant="primary" disabled={loading || busy} onClick={() => setSetup(true)}><Plus size={16} aria-hidden="true" />{t('eval.new')}</Button>
    </>}>
      {route.trainingRun && <GuidedEvaluation key={`${token}-${route.trainingRun}-${route.suiteVersion}`} token={token} trainingRun={route.trainingRun} currentRun={selected} suites={suites} suiteVersion={route.suiteVersion} suitesLoading={loading} onPrepared={prepared} onQueued={queued} />}
      {!route.trainingRun && selected?.status === 'pending' && !selected.job && selected.decision_report?.training_run_id && <p><LinkButton variant="primary" href={`#evaluation?training_run=${encodeURIComponent(selected.decision_report.training_run_id)}${selectedSuite ? `&suite_version=${encodeURIComponent(selectedSuite.suite_version_id)}` : ''}`}>{t('eval.reviewAndRun')}</LinkButton></p>}
      {selected?.decision_report && <ImprovementReport report={selected.decision_report} runId={selected.run_id} candidateName={sideName(selected, 'candidate')} baselineName={sideName(selected, 'baseline')} />}
      {selected && gateReport && <Disclosure summary={t('eval.gate')} variant="quiet"><DecisionGateReport report={gateReport} /></Disclosure>}
      {selected && selectedSuite?.protected_role === 'development' && <DevelopmentHandoff key={`handoff-${selected.run_id}`} cases={cases} busy={busy} onSubmit={(corrections, datasetName) => void handoff(corrections, datasetName)} />}
      {handoffError && <p role="alert" className="error-text">{handoffError}</p>}
      <ResourceState loading={loading && !runs.length} error={error} onRetry={() => setRetry(v => v + 1)} />
      {notice && <Notice tone="success" role="status">{notice}</Notice>}
      {!loading && !error && !runs.length && <EmptyState kind="evaluations" title={funTitle(t('eval.empty'), 'fun.empty.evaluations')} description={t('eval.emptyHint')}
        action={<LinkButton variant="secondary" size="sm" href="#training">{t('eval.goTrain')}</LinkButton>} />}
      {selected && <div className="ml-run">
        <div className="ml-run-head"><h3>{runLabel(selected.run_id)}</h3><StatusBadge status={selected.status} /><LinkButton size="sm" href={runHash('evaluation', selected.run_id)}>{t('eval.openRun')}</LinkButton><Button type="button" variant="quiet" size="sm" disabled={busy} onClick={() => selectRun('')}>{t('eval.closeDetails')}</Button></div>
        <EvaluationVerdict candidateName={sideName(selected, 'candidate')} baselineName={sideName(selected, 'baseline')}
          summary={summarizeEvaluation({ status: selected.status, metrics: selected.metrics, baseline: selected.baseline_metrics, compatible: selected.comparison?.compatible ?? true,
            result: gateReport && { outcome: gateReport.outcome, reason: gateReport.gate.reason, cases: gateReport.sample_count, slices: gateReport.slices },
            coverage: typeof recordedCases === 'number' ? { completed: recordedCases, total: typeof totalCases === 'number' ? totalCases : null } : null })} />
        <KeyValueList columns={2} items={[
          { label: t('eval.candidate'), value: modelName(selected.candidate_model_version) },
          { label: t('eval.baseline'), value: modelName(selected.baseline_model_version) },
          { label: t('eval.suite'), value: selectedSuite ? `${madeName(selectedSuite.suite_name)} · r${selectedSuite.revision_no}` : t('eval.suiteUnavailable') },
          { label: t('eval.scorer'), value: scorerLabel(selectedSuite?.scorer_type, selectedSuite?.scorer_config) },
          { label: t('eval.evidence'), value: `${evidenceTitle(selected.execution_evidence?.level)} · ${selected.execution_evidence?.source || t('eval.noSource')}` },
          { label: t('eval.cases'), value: t(typeof totalCases === 'number' ? 'eval.casesSummaryOf' : 'eval.casesSummary', { recorded: String(recordedCases ?? t('common.notReported')), total: String(totalCases ?? ''), missing: String(missingCases ?? t('eval.notReportedLower')), failed: String(coverage?.failed ?? t('eval.notReportedLower')) }) },
          { label: t('eval.createdAt'), value: <When value={selected.created_at} /> },
        ]} />
        {canQueue && <form data-ui="form" onSubmit={e => { e.preventDefault(); void executeSelected(); }}>
          <div data-ui="field-grid">
            <TextControl label={t('eval.maxTokens')} required type="number" min="1" max={generatedMax} value={maxTokens} onChange={e => setMaxTokens(e.target.value)} />
            <Select label={t('eval.pool')} required value={pool} onChange={e => setPool(e.target.value)}><option value="">{t('eval.selectPool')}</option>{pools.map(p => <option key={p.id} value={p.id}>{p.name}</option>)}</Select>
            <Select label={t('eval.budget')} required value={budget} onChange={e => setBudget(e.target.value)}><option value="">{t('eval.selectBudget')}</option>{budgets.map(b => <option key={b.policy_id} value={b.policy_id}>{b.name} · {t('eval.casesRemaining', { count: b.allowance?.remaining_amount ?? t('common.unknown') })}</option>)}</Select>
          </div>
          <div data-ui="actions"><Button variant="primary" disabled={busy || !pool || !budget || !token.trim() || !Number.isInteger(Number(maxTokens)) || Number(maxTokens) < 1 || Number(maxTokens) > 32}>{busy ? t('eval.queueing') : t('eval.queue')}</Button><span className="muted">{t('eval.queueHint')}</span></div>
        </form>}
        {selected.comparison && !selected.comparison.compatible && <p className="muted">{selected.comparison.reason}</p>}
        <Disclosure summary={t('evs.allMeasurements')} variant="quiet"><MetricComparison metrics={selected.metrics} baseline={selected.comparison?.compatible ? selected.baseline_metrics : []} candidateName={modelName(selected.candidate_model_version)} baselineName={modelName(selected.baseline_model_version)} /></Disclosure>
        <h4>{t('eval.caseResults')}</h4>
        <Checkbox label={t('eval.failuresOnly')} checked={failuresOnly} onChange={e => setFailuresOnly(e.target.checked)} />
        <ResourceState loading={casesLoading} />
        <div className="ml-cases evaluation-case-list">{cases.filter(c => !failuresOnly || !c.passed).map(c => <EvaluationCase key={c.result_id} result={c} />)}</div>
        {!casesLoading && !cases.length && <p className="muted">{t('eval.noCases')}</p>}
        {next && <div data-ui="actions"><Button type="button" disabled={busy} onClick={() => void loadMore()}>{t('eval.loadMore')}</Button></div>}
        <Disclosure summary={t('eval.evidence')} variant="quiet"><KeyValueList columns={2} items={[
          { label: t('eval.scorerVersion'), value: pins?.scorer_version || t('common.notReported') },
          { label: t('eval.protectedRole'), value: selectedSuite?.protected_role === 'protected_eval' ? t('eval.role.protected') : (selectedSuite?.protected_role || t('common.notReported')) },
          { label: t('eval.sourceGroups'), value: selectedSuite?.source_group_count == null ? t('common.notReported') : selectedSuite.source_group_count },
          { label: t('eval.environment'), value: environment ? `${environment.device || t('eval.deviceUnreported')} · ${environment.prompt_format || t('eval.templateUnreported')} · ${environment.decoding || t('eval.decodingUnreported')}` : t('common.notReported') },
          { label: t('eval.overlap'), value: overlap },
          { label: t('eval.qualification'), value: t('eval.qualificationUnavailable') },
          { label: t('eval.suiteVersionId'), value: <Identifier value={selectedSuite?.suite_version_id || selected.suite_version} label={t('eval.suiteVersionIdLabel')} display="code" /> },
          { label: t('eval.runId'), value: <Identifier value={selected.run_id} label={t('eval.runId')} display="code" /> },
        ]} /></Disclosure>
        <Disclosure summary={t('eval.insights')} variant="quiet"><div className="ml-charts">
          <MetricsChart key={selected.run_id} metrics={selected.metrics} />
          <ChartPanel title={t('eval.outcomes')} description={tp('eval.outcomesHint', cases.length)}>{cases.length > 0 ? <SegmentBar data={[{ label: t('eval.passed'), value: loadedPassing, color: 1 }, { label: t('eval.failed'), value: cases.length - loadedPassing, color: 3 }]} unit={t('eval.casesUnit')} /> : <ChartEmpty message={t('eval.noLoaded')} />}</ChartPanel>
          <ChartPanel title={t('eval.coverage')} description={t('eval.coverageHint')}><BarChart data={sliceCases} unit={t('eval.loadedCases')} emptyMessage={t('eval.coverageEmpty')} /></ChartPanel>
        </div></Disclosure>
      </div>}
      {/* The decision comes after the evidence it is based on. */}
      {selected && <ImprovementDecision key={selected.run_id} token={token} run={selected.run_id} acceptBlockedReason={gateReport && gateReport.eligible && gateReport.recommended_outcome !== 'accept' ? gateReport.gate.reason : ''} decision={selected.improvement_decision} eligible={selected.status === 'completed' && !!selected.job && !!selected.baseline_model_version && selected.baseline_model_version !== selected.candidate_model_version && selected.execution_evidence?.level === 'integrated_execution'} onRecorded={decision => setRuns(current => current.map(item => item.run_id === selected.run_id ? { ...item, improvement_decision: decision } : item))} />}
      {selected?.decision_report?.export_available && selected.decision_report.training_run_id && <ReviewedModelExport key={selected.run_id} token={token} trainingRun={selected.decision_report.training_run_id} candidate={selected.candidate_model_version} decision={selected.improvement_decision} evaluationRun={selected.run_id} />}
    </Section>
    <StressTest token={token} onSavedSet={() => setTestSetsKey(v => v + 1)} />
    <RegressionTests token={token} refreshKey={testSetsKey} />
    <ModelShowdown token={token} />
    <ArenaLeaderboard token={token} refreshKey={refreshKey} />
    <Section title={t('eval.history')} description={t('eval.historyHint')}>
      {!!runs.length && <div className="run-history-filter"><TextControl type="search" label={t('eval.searchRuns')} value={runQuery} onChange={event => setRunQuery(event.target.value)} />
        <span className="muted" role="status">{t('eval.showingRuns', { shown: String(shownRuns.length), total: String(runs.length) })}</span></div>}
      {!!runs.length && <div className="table-scroll" tabIndex={0}><RecordTable>
        <thead><tr><th>{t('eval.col.run')}</th><th>{t('eval.col.candidate')}</th><th>{t('eval.col.baseline')}</th><th>{t('eval.col.suite')}</th><th>{t('eval.col.state')}</th><th><span className="sr-only">{t('eval.col.actions')}</span></th></tr></thead>
        <tbody>{shownRuns.map(r => <tr key={r.run_id} aria-selected={r.run_id === selectedId || undefined}>
          <td><a href={runHash('evaluation', r.run_id)}>{runLabel(r.run_id)}</a></td>
          <td>{modelName(r.candidate_model_version)}</td><td>{modelName(r.baseline_model_version)}</td>
          <td>{madeName(suites.find(s => s.id === r.suite_version)?.suite_name ?? '') || t('eval.suiteUnavailable')}</td>
          <td><StatusBadge status={r.status} /><small title={r.execution_evidence?.source}>{evidenceTitle(r.execution_evidence?.level)}</small></td>
          <td className="ops-row-end"><Button type="button" variant="quiet" size="sm" icon disabled={busy} aria-label={t('eval.inlineDetailsFor', { run: runLabel(r.run_id) })} title={t('eval.inlineDetails')} aria-pressed={r.run_id === selectedId} onClick={() => selectRun(r.run_id)}><PanelRightOpen size={16} aria-hidden="true" /></Button></td>
        </tr>)}</tbody>
      </RecordTable></div>}
    </Section>
    <Dialog title={t('eval.new')} description={t('eval.newHint')} open={setup} onClose={() => setSetup(false)} size="lg"
      footer={<><Button type="button" disabled={busy} onClick={() => setSetup(false)}>{t('common.cancel')}</Button><Button form={setupFormId} type="submit" variant="primary" disabled={busy || !suite || !candidate}>{t('eval.createConfig')}</Button></>}>
      <form id={setupFormId} data-ui="form" onSubmit={create}>
        <DraftIndicator draft={draft} disabled={busy} />
        <Select label={t('eval.suiteVersion')} required value={suite} onChange={e => setSuite(e.target.value)}>
          <option value="">{t('eval.selectSuite')}</option>{suites.map(s => <option key={s.id} value={s.id}>{madeName(s.suite_name)} · r{s.revision_no} · {tp('eval.caseCount', s.cases_count)} · {s.protected_role === 'protected_eval' ? t('eval.role.protectedLower') : (s.protected_role || t('eval.roleUndeclared'))} · {s.source_group_count == null ? t('eval.groupsUndeclared') : tp('eval.groups', s.source_group_count)}</option>)}
        </Select>
        <ResourcePicker label={t('eval.candidate')} loading={loading} required disabled={busy} value={candidate} onChange={setCandidate} options={modelOptions} />
        <ResourcePicker label={t('eval.baselineOptional')} loading={loading} disabled={busy} value={baseline} onChange={setBaseline} placeholder={t('eval.noBaseline')} options={modelOptions} />
        <p className="muted">{t('eval.newNote')}</p>
        {!suites.length && <p className="muted">{t('eval.registerFirst')}</p>}
      </form>
    </Dialog>
    <Dialog title={t('eval.registerSuite')} description={t('eval.registerSuiteHint')} open={showSuiteForm} onClose={() => setShowSuiteForm(false)} size="lg"
      footer={<><Button type="button" disabled={busy} onClick={() => setShowSuiteForm(false)}>{t('common.cancel')}</Button><Button form={suiteFormId} type="submit" variant="primary" disabled={busy || !suiteName.trim()}>{busy ? t('manual.registering') : suiteTarget ? t('eval.pinNext') : t('eval.pinSuite')}</Button></>}>
      <form id={suiteFormId} data-ui="form" onSubmit={registerSuite}>
        <DraftIndicator draft={draft} disabled={busy} />
        <div data-ui="field-grid">
          <Select label={t('eval.suiteVersionShort')} value={suiteTarget} onChange={e => { const value = e.target.value; setSuiteTarget(value); const chosen = suiteFamilies.find(item => String(item.suite) === value); if (chosen) setSuiteName(chosen.suite_name); }}>
            <option value="">{t('eval.newSuite')}</option>{suiteFamilies.map(item => <option key={item.suite} value={item.suite}>{madeName(item.suite_name)} · {t('eval.currentR', { revision: String(item.revision_no) })}</option>)}
          </Select>
          <TextControl label={t('eval.suiteName')} required maxLength={200} readOnly={Boolean(suiteTarget)} value={suiteName} onChange={e => setSuiteName(e.target.value)} />
          <Select label={t('eval.protectedRoleLabel')} required value="protected_eval" onChange={() => undefined} options={[{ value: 'protected_eval', label: t('eval.role.protectedHeldOut') }]} />
          <Select label={t('eval.scoring')} value={suiteScorer} onChange={e => setSuiteScorer(e.target.value)} options={[{ value: 'exact_match', label: t('eval.scoring.exact') }, { value: 'substring', label: t('eval.scoring.substring') }, { value: 'numeric_tolerance', label: t('eval.scoring.numeric') },
            ...(plugins?.metrics ?? []).map(metric => ({ value: pluginMetricValue(metric.plugin, metric.id), label: t('eval.scoring.plugin', { name: metric.name, plugin: metric.plugin_name }) }))]}
            hint={plugins?.metrics.find(metric => pluginMetricValue(metric.plugin, metric.id) === suiteScorer)?.description} />
          <Select label={t('eval.suiteRole')} value={suiteRole} onChange={e => setSuiteRole(e.target.value)} options={[{ value: 'protected_eval', label: t('eval.role.protected') }, { value: 'development', label: t('eval.role.development') }]} />
        </div>
        <RecordListEditor title={t('eval.casesTitle')} itemName={t('eval.caseItem')} fields={evaluationFields} maximum={64} uniqueKey="case_id" value={suiteCases} onChange={setSuiteCases} disabled={busy} description={t('eval.casesHint')} />
        <p className="muted">{t('eval.pinNote')}</p>
      </form>
    </Dialog>
    <PluginPanels token={token} placement="evaluation" contributions={plugins} />
  </div>;
}
