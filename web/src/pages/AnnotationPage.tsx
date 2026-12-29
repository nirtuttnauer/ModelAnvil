import { shownRevision } from '../api/model-names';
import { Identifier, isOpaqueIdentifier } from '../components/shared/Identifier';
import { Badge, Button, Checkbox, Dialog, Disclosure, FileInput, LinkButton, MultilineControl, Notice, Section, Select, StatusBadge, TextControl } from '../components/ui';
import { EmptyState } from '../components/shared/Feedback';
import { ObjectFields, RecordListEditor } from '../components/shared/FormEditors';
import { readRecords, recordsInput, sampleFields, spanFields, structuredInput } from '../components/shared/form-data';
import { resourceHash, handoffHash } from '../api/resource-routes';
import { useResourceHandoff } from '../components/shared/ResourceHandoff';
import { DataInspector } from '../components/shared/DataInspector';
import { DraftScope, useDraft, DraftIndicator } from '../components/shared/Draft';
import { useContext, useEffect, useId, useRef, useState } from 'react';
import { ApiRequestError, apiPage, apiRequest, errorMessage, nextPagePath } from '../api/client';
import { allResources, downloadAnnotationSnapshot, type RegisteredModel, type SnapshotExportFormat } from '../api/resources';
import { ResourceState } from '../components/shared/ResourceState';
import { statusLabel } from '../api/status';
import { BarChart, ChartPanel, LineChart, SegmentBar } from '../components/shared/Charts';
import { campaignFromHash, campaignOverride, initialLabel, isTypingTarget, matchesQueue, nextPending, parseSamples, preferenceLabels, readAutoAdvance, validLabel, validateSamples, writeAutoAdvance, type AnnotationTask as Task, type Review } from '../api/annotation';
import './styles/ml-pages.css';
import './styles/annotation.css';
import { ApplicationFeedback } from '../components/annotation/ApplicationFeedback';
import { CampaignCycleSetup, emptyCycle, type CampaignCycleConfig } from '../components/annotation/CampaignCycleSetup';
import { useReviewOnly } from '../components/access/Access';
import { modifierKey } from '../components/shell/KeyboardShortcuts';
import { t } from '../i18n';

function kindLabel(kind: string): string {
  const known = ['classification', 'text_generation', 'preference_ranking', 'ner_span', 'rubric_scoring'];
  return known.includes(kind) ? t(`ann.kind.${kind}` as 'ann.kind.classification') : kind.replaceAll('_', ' ');
}

interface Batch { batch_id: string; cycle_no: number; status: string; sample_count: number; reviewed_count: number; approved_count: number; drafting_model_id: string | null; selection_policy?: string; accepted_without_edit_rate?: number | null }
interface Snapshot { dataset_revision_id?: string | null; snapshot_id: string; cycle_no: number; item_count: number; manifest_digest: string }
interface LabelForecast {
  state: 'reached' | 'needs_cycles' | 'not_improving' | 'unsteady' | 'out_of_reach' | 'forecast';
  target_accuracy: number; current_labels: number; cycles_used: number[];
  cycles_short?: number; max_growth?: number; more_labels?: number; range?: [number, number];
}
function forecastText(f: LabelForecast): string {
  const goal = `${Math.round(f.target_accuracy * 100)}%`;
  if (f.state === 'forecast' && f.range && f.more_labels !== undefined) {
    const low = f.range[0] - f.current_labels, high = f.range[1] - f.current_labels;
    return t(low === high ? 'ann.forecastExact' : 'ann.forecastRange', { more: f.more_labels, low, high, goal, cycles: f.cycles_used.length });
  }
  if (f.state === 'needs_cycles') return t('ann.forecastNeedsCycles', { n: f.cycles_short || 1, goal });
  if (f.state === 'out_of_reach') return t('ann.forecastOutOfReach', { goal, times: f.max_growth || 20, count: f.current_labels });
  return t(f.state === 'reached' ? 'ann.forecastReached' : f.state === 'unsteady' ? 'ann.forecastUnsteady' : 'ann.forecastNotImproving', { goal });
}
interface ThroughputCycle {
  cycle_no: number; reviewed_count: number; approved_count: number; accepted_without_edit_count: number;
  accepted_without_edit_rate: number | null; labels_per_hour: number | null; median_seconds_per_approved_label: number | null;
  total_active_seconds: number; timed_review_count: number;
}
interface ReviewThroughput {
  reviewed_count: number; approved_count: number; accepted_without_edit_count: number;
  accepted_without_edit_rate: number | null; labels_per_hour: number | null; median_seconds_per_approved_label: number | null;
  total_active_seconds: number; timed_review_count: number;
  idle_gap_cap_seconds: number; policy: string; cycles: ThroughputCycle[];
}
interface Campaign {
  configuration?: { source_revision?: string; protected_source_groups?: string[]; audit_sample_refs?: string[] }; campaign_id: string; name: string; status: string; seed_mode: string; current_cycle: number; max_cycles: number;
  budget_limit_dollars: number; accumulated_cost_dollars: number; active_model_id: string | null;
  label_schema: { kind: string; classes: string[] }; rubric: { guidelines_text: string } | null;
  batches: Batch[]; snapshots: Snapshot[]; label_forecast?: LabelForecast | null; review_throughput?: ReviewThroughput | null;
}
function spanRows(raw: string): boolean {
  try { return readRecords(raw).every(row => Object.keys(row).every(key => ['start', 'end', 'label'].includes(key))); }
  catch { return false; }
}
export function AnnotationPage({ token, refreshKey }: { token: string; refreshKey: number }) {
  const campaignFormId = useId(), batchFormId = useId(), keyHintId = useId();
  const [campaigns, setCampaigns] = useState<Campaign[]>([]);
  const [models, setModels] = useState<RegisteredModel[]>([]);
  const selectionDraft = useDraft('annotation-selection', { campaignId: campaignFromHash(window.location.hash), batchId: '', taskId: '', blindReview: false as boolean });
  const [campaignId, setCampaignId] = selectionDraft.field('campaignId');
  const [batchId, setBatchId] = selectionDraft.field('batchId');
  const [queue, setQueue] = useState<{ key: string; tasks: Task[] }>({ key: '', tasks: [] });
  const [blindReview, setBlindReview] = selectionDraft.field('blindReview');
  const draftScope = useContext(DraftScope);
  const preferenceScope = draftScope?.organization || 'device';
  const [autoAdvance, setAutoAdvanceState] = useState<boolean>(() => readAutoAdvance(undefined, preferenceScope));
  useEffect(() => { setAutoAdvanceState(readAutoAdvance(undefined, preferenceScope)); }, [preferenceScope]);
  function setAutoAdvance(enabled: boolean) { setAutoAdvanceState(enabled); writeAutoAdvance(enabled, undefined, preferenceScope); }
  const queueKey = `${batchId}:${blindReview}`;
  const tasks = queue.key === queueKey ? queue.tasks : [];
  function setTasks(update: (current: Task[]) => Task[]) { setQueue(current => current.key === queueKey ? { ...current, tasks: update(current.tasks) } : current); }
  const [taskId, setTaskId] = selectionDraft.field('taskId');
  const [hash, setHash] = useState(() => window.location.hash);
  const campaignIdRef = useRef(campaignId); campaignIdRef.current = campaignId;
  useEffect(() => {
    const sync = () => setHash(window.location.hash);
    window.addEventListener('hashchange', sync);
    return () => window.removeEventListener('hashchange', sync);
  }, []);
  useEffect(() => {
    // An explicit campaign in the URL wins over a restored selection draft.
    const next = campaignOverride(hash, campaignIdRef.current);
    if (next) selectCampaign(next);
  }, [hash]);
  const [history, setHistory] = useState<Review[] | null>(null);
  const [historyNext, setHistoryNext] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [queueLoading, setQueueLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState('');
  const [retry, setRetry] = useState(0);
  const [queueRetry, setQueueRetry] = useState(0);
  const [busy, setBusy] = useState(false);
  const busyRef = useRef(false);
  const editorRef = useRef<HTMLElement>(null);
  const [conflict, setConflict] = useState(false);
  const [openImportId, setOpenImportId] = useState('');
  const [search, setSearch] = useState('');
  const draft = useDraft('annotation-campaign', { setup: false as boolean, name: '', kind: 'classification', classes: 'positive, negative', guidelines: '', seed: 'manual', model: '', cycles: '3', budget: '100', auditRefs: '', sourceRevision: '' });
  const [setup, setSetup] = draft.field('setup');
  const [name, setName] = draft.field('name');
  const [kind, setKind] = draft.field('kind');
  const [classes, setClasses] = draft.field('classes');
  const [guidelines, setGuidelines] = draft.field('guidelines');
  const [seed, setSeed] = draft.field('seed');
  const [model, setModel] = draft.field('model');
  const [cycles, setCycles] = draft.field('cycles');
  const [budget, setBudget] = draft.field('budget');
  const [auditRefs, setAuditRefs] = draft.field('auditRefs');
  const batchDraft = useDraft('annotation-batch', { samples: '', importOpen: false as boolean, selectionPolicy: 'manual' }, campaignId);
  const [samples, setSamples] = batchDraft.field('samples');
  const [selectionPolicy, setSelectionPolicy] = batchDraft.field('selectionPolicy');
  const [sourceRevision, setSourceRevision] = draft.field('sourceRevision');
  const [revisions, setRevisions] = useState<{ revision_id: string; dataset_name: string; revision_no: number; state: string }[]>([]);
  const [batchLimit, setBatchLimit] = useState('100');
  const [cycleConfig, setCycleConfig] = useState<CampaignCycleConfig | null>(null);
  const [draftPrompt, setDraftPrompt] = useState('');
  const [feedbackOpen, setFeedbackOpen] = useState(false);
  const reviewOnly = useReviewOnly();
  const feedbackReview = useRef('');
  const [reviewers, setReviewers] = useState<{ principal_id: string; name: string }[]>([]);
  const [assignmentAllowed, setAssignmentAllowed] = useState(false);
  const [online, setOnline] = useState(navigator.onLine);
  useEffect(() => { const change = () => setOnline(navigator.onLine); window.addEventListener('online', change); window.addEventListener('offline', change); return () => { window.removeEventListener('online', change); window.removeEventListener('offline', change); }; }, []);
  useEffect(() => { const c = new AbortController(); allResources<typeof revisions[number]>('/api/v1/dataset-revisions/', token, c.signal).then(rows => { if (!c.signal.aborted) setRevisions(rows.filter(r => r.state === 'published')); }).catch(e => { if (!c.signal.aborted) setError(errorMessage(e)); }); return () => c.abort(); }, [token, refreshKey]);
  const handoffError = useResourceHandoff(token, (kind, value) => { if (kind === 'dataset-revision') { setSourceRevision(value.revision_id || ''); setSetup(true); } });
  const [importOpen, setImportOpen] = batchDraft.field('importOpen');
  const [queueFilter, setQueueFilter] = useState('all');
  const campaign = campaigns.find(c => c.campaign_id === campaignId);
  const sourceFields = sampleFields;
  const batch = campaign?.batches.find(b => b.batch_id === batchId);
  const task = batch ? tasks.find(entry => entry.task_id === taskId) : undefined;
  const reviewDraft = useDraft('annotation-review', { label: !blindReview && task ? initialLabel(task) : '', revision: task?.latest_review?.revision_no || 0 }, `${taskId}:${blindReview ? 'blind' : 'assisted'}`);
  const [label, setLabel] = reviewDraft.field('label');
  const canReview = !!task && !queueLoading && online && campaign?.status === 'active' && !!batch && batch.status !== 'closed';
  const staleDraft = !!task && reviewDraft.field('revision')[0] !== (task.latest_review?.revision_no || 0);
  const labelValid = !!campaign && validLabel(campaign.label_schema, label);
  const reviewBlocked = busy || !canReview || staleDraft || conflict || !!task?.needs_adjudication;
  const taskPath = task ? `/api/v1/annotation-tasks/${task.task_id}/` : '';
  const blindQuery = blindReview ? '?blind=1' : '';
  const pendingCount = tasks.filter(entry => !entry.latest_review && !entry.needs_adjudication).length;
  const flaggedCount = tasks.filter(entry => entry.needs_adjudication).length;

  useEffect(() => {
    const controller = new AbortController(); setLoading(true); setError(null); setCampaigns([]); setModels([]);
    Promise.all([allResources<Campaign>('/api/v1/labeling-campaigns/', token, controller.signal), allResources<RegisteredModel>('/api/v1/model-versions/', token, controller.signal)])
      .then(([c, m]) => { if (!controller.signal.aborted) { setCampaigns(c); setModels(m); setCampaignId(current => c.some(item => item.campaign_id === current) ? current : c[0]?.campaign_id || ''); } })
      .catch(e => { if (!controller.signal.aborted) setError(errorMessage(e)); })
      .finally(() => { if (!controller.signal.aborted) setLoading(false); });
    return () => controller.abort();
  }, [token, refreshKey, retry]);

  useEffect(() => {
    if (!campaign) return;
    setBatchId(current => campaign.batches.some(b => b.batch_id === current) ? current : [...campaign.batches].sort((a, b) => b.cycle_no - a.cycle_no)[0]?.batch_id || '');
  }, [campaign]);

  useEffect(() => {
    const controller = new AbortController(); setHistory(null); setHistoryNext(null);
    if (!batch) return () => controller.abort();
    setQueueLoading(true);
    allResources<Task>(`/api/v1/labeling-batches/${batchId}/tasks/${blindQuery}`, token, controller.signal)
      .then(rows => { if (!controller.signal.aborted) {
        setQueue({ key: queueKey, tasks: rows });
        setTaskId(current => rows.some(entry => entry.task_id === current) ? current : rows.find(entry => !entry.latest_review && !entry.needs_adjudication)?.task_id || rows[0]?.task_id || '');
      } })
      .catch(e => { if (!controller.signal.aborted) setError(errorMessage(e)); })
      .finally(() => { if (!controller.signal.aborted) setQueueLoading(false); });
    return () => controller.abort();
  }, [batchId, !!batch, token, refreshKey, queueRetry, blindReview]);

  useEffect(() => { setHistory(null); setHistoryNext(null); setConflict(false); }, [taskId, batchId, blindReview]);

  async function mutate<T>(path: string, body: unknown, success: (result: T) => void) {
    if (busyRef.current) return;
    busyRef.current = true; setBusy(true); setError(null); setNotice('');
    try { success(await apiRequest<T>(path, token, { method: 'POST', body: JSON.stringify(body) })); }
    catch (e) { setError(errorMessage(e)); }
    finally { busyRef.current = false; setBusy(false); }
  }
  function updateCampaign(value: Campaign) { setCampaigns(current => current.map(c => c.campaign_id === value.campaign_id ? value : c)); }
  function selectCampaign(id: string) { setCampaignId(id); setBatchId(''); setTaskId(''); setQueueFilter('all'); setSearch(''); setError(null); setNotice(''); setImportOpen(false); window.history.replaceState(null, '', `#annotation${id ? `?campaign=${id}` : ''}`); }
  async function create(e: React.FormEvent) {
    e.preventDefault();
    await mutate<Campaign>('/api/v1/labeling-campaigns/', {
      name, kind, ...(sourceRevision ? { source_revision: sourceRevision } : {}), classes: kind === 'classification' ? classes.split(',').map(v => v.trim()).filter(Boolean) : [],
      guidelines, ...(draftPrompt.trim() ? { draft_prompt: draftPrompt } : {}), seed_mode: seed, drafting_model_id: seed === 'existing_model' ? model : null,
      max_cycles: Number(cycles), budget_limit_dollars: cycleConfig ? 0 : Number(budget), ...(cycleConfig ? { cycle: cycleConfig } : {}), audit_sample_refs: auditRefs.split('\n').map(v => v.trim()).filter(Boolean),
    }, c => { draft.discard(); setCampaigns(current => [c, ...current]); selectCampaign(c.campaign_id); setSetup(false); setName(''); setOpenImportId(c.campaign_id); setNotice(t('ann.campaignCreated')); });
  }
  useEffect(() => { if (openImportId && campaignId === openImportId) { setImportOpen(true); setOpenImportId(''); } }, [campaignId, openImportId]);
  async function importBatch(e: React.FormEvent) {
    e.preventDefault(); if (!campaign) return;
    let parsed: unknown;
    if (!campaign.configuration?.source_revision) try { parsed = recordsInput(samples, sourceFields, 500, 'id'); validateSamples(parsed as Record<string, unknown>[], campaign.label_schema, campaign.active_model_id, campaign.configuration?.audit_sample_refs); }
    catch (e) { setError(errorMessage(e)); return; }
    await mutate<Batch>(`/api/v1/labeling-campaigns/${campaign.campaign_id}/batches/`, {
      ...(campaign.configuration?.source_revision ? { limit: Number(batchLimit) } : { samples: parsed }),
      selection_policy: selectionPolicy, selection_seed: 0,
    }, b => {
      batchDraft.discard(); updateCampaign({ ...campaign, batches: [...campaign.batches, b] }); setBatchId(b.batch_id); setSamples(''); setImportOpen(false); setNotice(t('ann.cycleOpened', { cycle: String(b.cycle_no), count: String(b.sample_count) }));
    });
  }
  async function review(decision: string, adjudicate = false) {
    if (!task || !campaign || !batch || busyRef.current || !canReview || staleDraft || conflict || (task.needs_adjudication && !adjudicate)) return;
    if (!['skipped', 'rejected'].includes(decision) && !labelValid) { setError(t('ann.chooseValid')); return; }
    let value: unknown = label;
    if (decision !== 'skipped' && decision !== 'rejected' && ['ner_span', 'rubric_scoring'].includes(campaign.label_schema.kind)) {
      try {
        value = campaign.label_schema.kind === 'ner_span' && spanRows(label) ? recordsInput(label, spanFields, Infinity) : structuredInput(label);
        if (campaign.label_schema.kind === 'ner_span' && Array.isArray(value) && value.some(span => typeof span.start === 'number' && typeof span.end === 'number' && span.end <= span.start)) throw new Error(t('ann.spanOrder'));
      } catch (e) { setError(errorMessage(e)); return; }
    }
    busyRef.current = true; setBusy(true); setError(null); setNotice('');
    try {
      const updated = await apiRequest<Task>(`${taskPath}review/${blindQuery}`, token, { method: 'POST', body: JSON.stringify({
        decision, blind_review: blindReview, adjudicate, human_label: ['skipped', 'rejected'].includes(decision) ? {} : { label: value }, expected_revision: reviewDraft.field('revision')[0] + 1,
      }) });
      reviewDraft.discard(); setTasks(current => current.map(entry => entry.task_id === updated.task_id ? updated : entry));
      updateCampaign({ ...campaign, batches: campaign.batches.map(b => b.batch_id === batch.batch_id ? { ...b, reviewed_count: b.reviewed_count + (task.latest_review ? 0 : 1) } : b) });
      if (autoAdvance && !updated.needs_adjudication) {
        const remaining = tasks.map(entry => entry.task_id === updated.task_id ? updated : entry);
        const next = nextPending(remaining, task.task_id);
        if (next) { setTaskId(next); focusEditor(); }
      }
      setNotice(updated.needs_adjudication ? t('ann.savedEscalated', { sample: sampleName(task) }) : t('ann.saved', { sample: sampleName(task) }));
    } catch (e) {
      setError(errorMessage(e));
      if (e instanceof ApiRequestError && e.status === 409) {
        setConflict(true);
        try {
          const latest = await apiRequest<Task>(`${taskPath}${blindQuery}`, token);
          setTasks(current => current.map(entry => entry.task_id === latest.task_id ? latest : entry));
        } catch { /* Retain the draft and require an explicit refresh before retrying. */ }
      }
    } finally { busyRef.current = false; setBusy(false); }
  }
  async function importFile(file: File) {
    if (!campaign || busyRef.current) return;
    if (file.size > 1_000_000) { setError(t('ann.fileTooLarge')); return; }
    busyRef.current = true; setBusy(true); setError(null);
    try {
      const added = parseSamples(await file.text());
      const existing = samples.trim() ? recordsInput(samples, sourceFields, 500, 'id') : [];
      const combined = [...existing, ...added];
      validateSamples(combined, campaign.label_schema, campaign.active_model_id, campaign.configuration?.audit_sample_refs);
      setSamples(JSON.stringify(combined));
      setNotice(t('ann.samplesAdded', { count: String(added.length), file: file.name }));
    } catch (e) { setError(errorMessage(e)); }
    finally { busyRef.current = false; setBusy(false); }
  }
  useEffect(() => {
    const c = new AbortController(); setReviewers([]); setAssignmentAllowed(false);
    if (taskId) apiRequest<{ reviewers: typeof reviewers }>(`/api/v1/annotation-tasks/${taskId}/assignment/`, token, { signal: c.signal }).then(result => { if (!c.signal.aborted) { setReviewers(result.reviewers); setAssignmentAllowed(true); } }).catch(() => {});
    return () => c.abort();
  }, [taskId, token]);
  async function startSampleCampaign() {
    if (busyRef.current) return;
    busyRef.current = true; setBusy(true); setError(null); setNotice('');
    try {
      const created = await apiRequest<Campaign>('/api/v1/labeling-campaigns/sample/', token, { method: 'POST', body: JSON.stringify({}) });
      setCampaigns(current => current.some(c => c.campaign_id === created.campaign_id) ? current.map(c => c.campaign_id === created.campaign_id ? created : c) : [created, ...current]);
      selectCampaign(created.campaign_id);
      if (created.batches[0]) setBatchId(created.batches[0].batch_id);
      setNotice('Sample campaign ready — press 1–3 to pick a label, Ctrl/Cmd+Enter to save & advance, then close the batch to export your first labeled dataset.');
    } catch (e) { setError(errorMessage(e)); }
    finally { busyRef.current = false; setBusy(false); }
  }
  async function closeBatch() {
    if (!campaign || !batch) return;
    await mutate<Snapshot>(`/api/v1/labeling-batches/${batch.batch_id}/close/`, {}, s => {
      setNotice(t('ann.cycleClosed', { cycle: String(s.cycle_no), count: String(s.item_count) }));
      setRetry(v => v + 1); setQueueRetry(v => v + 1);
    });
  }
  async function refreshLatest() {
    if (!task || !campaign || busyRef.current) return;
    busyRef.current = true; setBusy(true); setError(null);
    try {
      const [latest, currentCampaign] = await Promise.all([
        apiRequest<Task>(`${taskPath}${blindQuery}`, token),
        apiRequest<Campaign>(`/api/v1/labeling-campaigns/${campaign.campaign_id}/`, token),
      ]);
      setTasks(current => current.map(entry => entry.task_id === latest.task_id ? latest : entry));
      updateCampaign(currentCampaign); setConflict(false);
    } catch (e) { setError(errorMessage(e)); }
    finally { busyRef.current = false; setBusy(false); }
  }
  async function loadHistory(more = false) {
    if (!task) return;
    setBusy(true); setError(null);
    try {
      const path = `${taskPath}history/${blindQuery}`;
      const page = await apiPage<Review>(more && historyNext ? nextPagePath(historyNext, path) : path, token);
      setHistory(current => more ? [...current || [], ...page.results] : page.results); setHistoryNext(page.next || null);
    } catch (e) { setError(errorMessage(e)); } finally { setBusy(false); }
  }
  async function exportSnapshot(snapshot: Snapshot, exportFormat: SnapshotExportFormat = 'modelanvil') {
    setBusy(true); setError(null);
    try { await downloadAnnotationSnapshot(snapshot, token, exportFormat); }
    catch(e) { setError(errorMessage(e)); } finally { setBusy(false); }
  }
  function sampleName(item: Task) { return isOpaqueIdentifier(item.sample_ref) ? t('ann.sampleN', { n: String(tasks.findIndex(row => row.task_id === item.task_id) + 1) }) : item.sample_ref; }
  const visibleTasks = tasks.filter(entry => matchesQueue(entry, queueFilter, search) || (isOpaqueIdentifier(entry.sample_ref) && matchesQueue(entry, queueFilter) && sampleName(entry).toLocaleLowerCase().includes(search.trim().toLocaleLowerCase())));

  const taskIndex = visibleTasks.findIndex(entry => entry.task_id === taskId);
  function navigate(direction: number) {
    const next = visibleTasks[taskIndex + direction];
    if (next && !busy) setTaskId(next.task_id);
  }
  const labelOptions = campaign?.label_schema.kind === 'classification' ? campaign.label_schema.classes : campaign?.label_schema.kind === 'preference_ranking' ? preferenceLabels : [];
  // Review keys work anywhere on the page while a sample is open, not only while the editor has focus. Fields that take
  // typing keep their keys (Find sample, campaign forms), except Ctrl/⌘+Enter and Alt+arrows inside the editor itself.
  function reviewKeys(e: KeyboardEvent) {
    if (e.repeat || e.defaultPrevented || busy || document.querySelector('dialog[open]')) return;
    const target = e.target instanceof HTMLElement ? e.target : null;
    const typing = isTypingTarget(target);
    if (typing && !(target && editorRef.current?.contains(target))) return;
    if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
      e.preventDefault(); if (!reviewBlocked && labelValid) void review('corrected'); return;
    }
    if (e.altKey && ['ArrowLeft', 'ArrowRight'].includes(e.key)) {
      e.preventDefault(); navigate(e.key === 'ArrowLeft' ? -1 : 1); return;
    }
    if (e.ctrlKey || e.metaKey || e.altKey || typing) return;
    const number = Number(e.key);
    if (!reviewBlocked && /^[1-9]$/.test(e.key) && labelOptions[number - 1]) { e.preventDefault(); setLabel(labelOptions[number - 1]); }
  }
  const latestReviewKeys = useRef(reviewKeys);
  useEffect(() => { latestReviewKeys.current = reviewKeys; });
  const reviewing = !!task;
  useEffect(() => {
    if (!reviewing) return;
    const keydown = (event: KeyboardEvent) => latestReviewKeys.current(event);
    window.addEventListener('keydown', keydown);
    return () => window.removeEventListener('keydown', keydown);
  }, [reviewing]);
  const focusEditor = () => requestAnimationFrame(() => editorRef.current?.focus({ preventScroll: true }));
  const dialogOpen = setup || importOpen;
  const errorNotice = error ? <Notice tone="error" role="alert">{error}</Notice> : null;
  const batchReady = !!batch && !queueLoading && tasks.length === batch.sample_count && batch.reviewed_count === batch.sample_count && !flaggedCount && batch.status !== 'closed';
  const sampleFormat = campaign ? JSON.stringify({ id: 'sample-1', ...(campaign.label_schema.kind === 'preference_ranking' ? { prompt: 'Question to compare', candidate_a: 'First response', candidate_b: 'Second response' } : { text: 'Source content to label' }), ...(campaign.active_model_id ? { draft_prediction: { predicted_label: campaign.label_schema.kind === 'classification' ? campaign.label_schema.classes[0] : campaign.label_schema.kind === 'preference_ranking' ? 'candidate_a' : 'Draft response', model_version_id: campaign.active_model_id } } : {}) }, null, 2) : '';

  return <div className="ml-page annotation-page">
    <Disclosure summary={t('ann.feedback')} variant="card" open={feedbackOpen} onToggle={event => setFeedbackOpen(event.currentTarget.open)}>{feedbackOpen && <ApplicationFeedback key={token} token={token} refreshKey={refreshKey} reviewOnly={reviewOnly} onReview={id => { feedbackReview.current = id; selectCampaign(id); setRetry(v => v + 1); }} onDeleted={id => { if (id && id === campaignId) selectCampaign(''); setRetry(v => v + 1); }} />}</Disclosure>
    <Section title={t('ann.review')} description={t('ann.reviewDesc')} actions={<>
      {!!campaigns.length && <Select aria-label={t('ann.campaign')} value={campaignId} disabled={busy} onChange={e => selectCampaign(e.target.value)}><option value="">{t('ann.selectCampaign')}</option>{campaigns.map(c => <option key={c.campaign_id} value={c.campaign_id}>{t('ann.campaignOption', { name: c.name, status: statusLabel(c.status), current: String(c.current_cycle), max: String(c.max_cycles) })}</option>)}</Select>}
      {!!campaign?.batches.length && <Select aria-label={t('ann.batch')} value={batchId} disabled={busy} onChange={e => setBatchId(e.target.value)}>{[...campaign.batches].sort((a, b) => b.cycle_no - a.cycle_no).map(b => <option key={b.batch_id} value={b.batch_id}>{t('ann.batchOption', { cycle: String(b.cycle_no), status: statusLabel(b.status), reviewed: String(b.reviewed_count), total: String(b.sample_count) })}</option>)}</Select>}
      <Button type="button" variant="primary" disabled={loading || busy} onClick={() => setSetup(true)}>{t('ann.newCampaign')}</Button>
      {campaign && <Button type="button" disabled={busy || campaign.status !== 'active' || campaign.batches.some(b => b.status !== 'closed')} onClick={() => setImportOpen(true)}>{t('ann.addBatch')}</Button>}
    </>}>
      {handoffError && <p role="alert" className="error-text">{handoffError}</p>}
      {!online && <p role="status" className="muted">{t('ann.offline')}</p>}
      {!dialogOpen && errorNotice}
      <ResourceState loading={loading} onRetry={() => { setRetry(v => v + 1); setQueueRetry(v => v + 1); }} />
      {notice && <Notice tone="success" role="status">{notice}</Notice>}
      {!loading && !error && !campaigns.length && !setup && <EmptyState kind="annotations" title={t('ann.emptyTitle')} description={t('ann.emptyDesc')} action={<><Button type="button" variant="primary" disabled={busy} onClick={() => void startSampleCampaign()}>Try sample campaign</Button><Button type="button" disabled={busy} onClick={() => setSetup(true)}>{t('ann.setUp')}</Button></>} />}
      {campaign && <Disclosure summary={t('ann.settings')} variant="quiet">
        <div className="annotation-campaign">
          <div><h3>{campaign.name} <StatusBadge status={campaign.status} /></h3><p className="muted">{kindLabel(campaign.label_schema.kind)} · {campaign.seed_mode === 'manual' ? t('ann.manualSeed') : t('ann.importedDrafts')} · {t('ann.cyclesClosed', { current: String(campaign.current_cycle), max: String(campaign.max_cycles) })} · {t('ann.spend', { spent: `$${campaign.accumulated_cost_dollars.toFixed(2)}`, limit: `$${campaign.budget_limit_dollars.toFixed(2)}` })}</p></div>
          <div data-ui="actions">{['active', 'paused'].includes(campaign.status) && <Button type="button" size="sm" disabled={busy || !online} onClick={() => void mutate<Campaign>(`/api/v1/labeling-campaigns/${campaign.campaign_id}/lifecycle/`, { transition: campaign.status === 'paused' ? 'resume' : 'pause' }, updateCampaign)}>{campaign.status === 'paused' ? t('ann.resume') : t('ann.pause')}</Button>}</div>
        </div>
      </Disclosure>}
      {campaign?.status === 'paused' && <p className="muted">{t('ann.pausedNote')}</p>}
      {campaign && batch && <>
        <div className="annotation-batch-bar">
          <strong>{t('ann.reviewedOf', { reviewed: String(batch.reviewed_count), total: String(batch.sample_count) })}</strong>
          <progress value={batch.reviewed_count} max={batch.sample_count || 1} aria-label={t('ann.progress')} />
          <StatusBadge status={batch.status} />
          {batch.status !== 'closed' && <Button type="button" variant="primary" disabled={busy || !online || campaign.status !== 'active' || !batchReady} onClick={() => void closeBatch()}>{t('ann.closeBatch')}</Button>}
        </div>
        <p className="muted">{t('ann.batchEffect', {
          policy: batch.selection_policy === 'uncertainty' ? t('ann.selectionUncertainty') : t('ann.selectionManual'),
          accepted: batch.accepted_without_edit_rate !== null && batch.accepted_without_edit_rate !== undefined
            ? `${Math.round(batch.accepted_without_edit_rate * 100)}%` : '—',
        })}</p>
        {flaggedCount > 0 && <p className="muted">{t('ann.flagged', { count: String(flaggedCount) })}</p>}
        <ResourceState loading={queueLoading} />
        {batchReady && <Notice tone="success">{t('ann.ready')}</Notice>}
        <div className="annotation-workspace">
          <section className="review-queue" aria-label={t('ann.queue')}>
            <h3>{t('ann.queue')}</h3>
            <div className="annotation-queue-tools">
              <Checkbox label={t('ann.blind')} disabled={busy || queueLoading} checked={blindReview} onChange={e => setBlindReview(e.target.checked)} />
              <TextControl label={t('ann.find')} type="search" value={search} onChange={e => setSearch(e.target.value)} placeholder={t('ann.findPlaceholder')} />
              <Select label={t('ann.show')} value={queueFilter} onChange={e => setQueueFilter(e.target.value)}><option value="all">{t('ann.filterAll', { count: String(tasks.length) })}</option><option value="pending">{t('ann.filterPending', { count: String(pendingCount) })}</option><option value="reviewed">{t('ann.filterReviewed', { count: String(tasks.filter(entry => entry.latest_review).length) })}</option><option value="flagged">{t('ann.filterFlagged', { count: String(flaggedCount) })}</option><option value="skipped">{t('ann.filterSkipped', { count: String(tasks.filter(entry => entry.latest_review?.decision === 'skipped').length) })}</option></Select>
              {blindReview && <p className="muted">{t('ann.blindNote')}</p>}
              <p className="annotation-queue-count">{t('ann.queueCount', { shown: String(visibleTasks.length), total: String(tasks.length) })}</p>
            </div>
            <div className="annotation-queue-list">
              {visibleTasks.map(entry => <div className="annotation-queue-row" key={entry.task_id}><Button type="button" disabled={busy} aria-current={taskId === entry.task_id ? 'true' : undefined} className={`queue-item ${taskId === entry.task_id ? 'selected' : ''}`} onClick={() => { setTaskId(entry.task_id); focusEditor(); }}><strong>{sampleName(entry)}</strong><span>{entry.needs_adjudication ? t('ann.needsAdjudication') : entry.latest_review ? statusLabel(entry.latest_review.decision) : t('ann.awaiting')}</span></Button><Identifier value={entry.sample_ref} label={t('ann.sourceId')} /></div>)}
              {!queueLoading && !visibleTasks.length && <p className="muted">{t('ann.noMatch')}{(search || queueFilter !== 'all') && <Button type="button" variant="quiet" size="sm" onClick={() => { setSearch(''); setQueueFilter('all'); }}>{t('ann.clearFilters')}</Button>}</p>}
            </div>
          </section>
          {task && <section ref={editorRef} tabIndex={-1} aria-label={t('ann.reviewSample', { sample: sampleName(task) })} className="review-editor" aria-describedby={canReview ? keyHintId : undefined}>
            <div className="annotation-review-toolbar">
              <Button type="button" size="sm" aria-label={t('ann.previousSample')} disabled={busy || taskIndex <= 0} onClick={() => navigate(-1)}>{t('ann.previous')}</Button>
              <span>{taskIndex >= 0 ? t('ann.position', { n: String(taskIndex + 1), total: String(visibleTasks.length) }) : t('ann.outside')}</span>
              <Button type="button" size="sm" aria-label={t('ann.nextSample')} disabled={busy || taskIndex >= visibleTasks.length - 1} onClick={() => navigate(1)}>{t('ann.next')}</Button>
              <Checkbox label={t('ann.autoAdvance')} disabled={busy} checked={autoAdvance} onChange={e => setAutoAdvance(e.target.checked)} />
            </div>
            <div className="annotation-source">
              <div className="annotation-section-title"><h3>{isOpaqueIdentifier(task.sample_ref) ? sampleName(task) : t('ann.sampleRef', { ref: task.sample_ref })} <Identifier value={task.sample_ref} label={t('ann.sourceId')} /><Identifier value={task.task_id} label={t('ann.taskId')} /></h3><Badge>{task.latest_review ? statusLabel(task.latest_review.decision) : t('ann.awaiting')}</Badge></div>
              {campaign.rubric && <Disclosure summary={t('ann.guidelines')} variant="quiet" open><p className="ml-prose" dir="auto">{campaign.rubric.guidelines_text}</p></Disclosure>}
              <div className="annotation-source-blocks">{Object.entries(task.content).filter(([key]) => !['draft_prediction', 'id'].includes(key)).map(([key, value]) => <article className="annotation-content-block" key={key}><span>{key.replaceAll('_', ' ')}</span>{typeof value === 'string' ? isOpaqueIdentifier(value) ? <Identifier value={value} label={key.replaceAll('_', ' ')} /> : <p dir="auto">{value}</p> : <DataInspector value={value} />}</article>)}</div>
              {!blindReview && task.content.draft_prediction && <Disclosure summary={t('ann.originalPrediction')} variant="quiet" open><DataInspector value={task.content.draft_prediction} /></Disclosure>}
            </div>
            <div className="annotation-decision">
              <h3>{t('ann.reviewAnnotation')}</h3>
              <DraftIndicator draft={reviewDraft} disabled={busy || !canReview} />
              {task.needs_adjudication && <p role="alert" className="error-text">{t('ann.adjudicationAlert')}</p>}
              {(staleDraft || conflict) && <Notice tone="caution"><p role="alert">{t('ann.staleAlert')}</p><div data-ui="actions"><Button type="button" size="sm" disabled={busy} onClick={() => void refreshLatest()}>{t('ann.refreshLatest')}</Button><Button type="button" size="sm" disabled={busy || conflict} onClick={() => reviewDraft.field('revision')[1](task.latest_review?.revision_no || 0)}>{t('ann.keepMine')}</Button><Button type="button" size="sm" disabled={busy || conflict} onClick={() => reviewDraft.discard()}>{t('ann.discardMine')}</Button></div>{!blindReview && <DataInspector value={task.latest_review?.human_label || {}} />}</Notice>}
              {assignmentAllowed && <Select label={t('ann.assigned')} disabled={busy || !canReview} value={task.assigned_reviewer || ''} onChange={e => void mutate<Task>(`${taskPath}assignment/${blindQuery}`, { reviewer: e.target.value }, updated => setTasks(current => current.map(entry => entry.task_id === updated.task_id ? updated : entry)))}><option value="">{t('ann.anyReviewer')}</option>{reviewers.map(r => <option key={r.principal_id} value={r.principal_id}>{r.name}</option>)}</Select>}
              {['ner_span', 'rubric_scoring'].includes(campaign.label_schema.kind) && <p role="status" className="muted">{t('ann.structuredNote')}</p>}
              <p className="muted">{kindLabel(campaign.label_schema.kind)} · {t('ann.revision', { n: String((task.latest_review?.revision_no || 0) + 1) })}</p>
              {['classification', 'preference_ranking'].includes(campaign.label_schema.kind) ? <fieldset className="annotation-label-options" disabled={busy || !canReview}><legend>{t('ann.humanLabel')}</legend>{(campaign.label_schema.kind === 'classification' ? campaign.label_schema.classes : preferenceLabels).map((value, index) => <label className={`annotation-label-option ${label === value ? 'selected' : ''}`} key={value}><input type="radio" name={`label-${task.task_id}`} value={value} checked={label === value} onChange={() => setLabel(value)} /><span>{value.replaceAll('_', ' ')}</span>{index < 9 && <kbd className="annotation-label-number">{index + 1}</kbd>}</label>)}</fieldset>
                : campaign.label_schema.kind === 'ner_span' && spanRows(label) ? <RecordListEditor title={t('ann.entitySpans')} itemName={t('ann.entitySpan')} fields={spanFields} value={label} onChange={setLabel} disabled={busy || !canReview} description={t('ann.spanHelp')} />
                : ['ner_span', 'rubric_scoring'].includes(campaign.label_schema.kind) ? <ObjectFields title={campaign.label_schema.kind === 'ner_span' ? t('ann.entityLabels') : t('ann.rubricScores')} value={label} onChange={setLabel} disabled={busy || !canReview} nameLabel={campaign.label_schema.kind === 'rubric_scoring' ? t('ann.criterion') : t('ann.fieldName')} valueLabel={campaign.label_schema.kind === 'rubric_scoring' ? t('ann.score') : t('ann.value')} defaultKind={campaign.label_schema.kind === 'rubric_scoring' ? 'number' : 'text'} />
                : <MultilineControl label={t('ann.humanLabel')} disabled={busy || !canReview} rows={7} value={label} onChange={e => setLabel(e.target.value)} />}
              {canReview && <p className="annotation-key-hint" id={keyHintId}>
                {labelOptions.length > 0 && <><span><kbd>1</kbd>{labelOptions.length > 1 && <>–<kbd>{Math.min(labelOptions.length, 9)}</kbd></>} {t('shortcuts.chooseLabel')}</span><span aria-hidden="true"> · </span></>}
                <span><kbd>{modifierKey}</kbd>+<kbd>Enter</kbd> {t('shortcuts.saveLabel')}</span><span aria-hidden="true"> · </span>
                <span><kbd>Alt</kbd>+<kbd>←</kbd>/<kbd>→</kbd> {t('shortcuts.moveSamples')}</span>
              </p>}
              {canReview && <div className="annotation-review-actions"><Button type="button" variant="primary" disabled={reviewBlocked || !labelValid} onClick={() => void review('corrected')}>{busy ? t('ann.saving') : autoAdvance ? t('ann.saveNext') : t('ann.save')}</Button>{!blindReview && task.content.draft_prediction && <Button type="button" size="sm" disabled={reviewBlocked || !labelValid || label !== initialLabel({ ...task, latest_review: null })} onClick={() => void review('accepted_without_edit')}>{t('ann.accept')}</Button>}<Button type="button" size="sm" disabled={reviewBlocked} onClick={() => void review('rejected')}>{t('ann.reject')}</Button><Button type="button" size="sm" disabled={reviewBlocked} onClick={() => void review('skipped')}>{t('ann.skip')}</Button><Button type="button" size="sm" disabled={busy || !!task.needs_adjudication} onClick={() => void mutate<Task>(`${taskPath}escalate/${blindQuery}`, { reason: 'Reviewer requested adjudication.' }, updated => setTasks(current => current.map(entry => entry.task_id === updated.task_id ? updated : entry)))}>{t('ann.escalate')}</Button>{task.needs_adjudication && assignmentAllowed && <Button type="button" size="sm" disabled={busy || !labelValid || staleDraft || conflict} onClick={() => void review('corrected', true)}>{t('ann.adjudicate')}</Button>}</div>}
              {!canReview && <p className="muted">{!online ? t('ann.reconnect') : batch.status === 'closed' ? t('ann.closedNote') : t('ann.resumeNote')}</p>}
              <div data-ui="actions"><Button type="button" variant="quiet" size="sm" disabled={busy} onClick={() => void loadHistory()}>{t('ann.viewHistory')}</Button></div>
              {history && <div className="review-history"><h4>{t('ann.history')}</h4>{history.length ? history.map(r => <Disclosure key={r.record_id} variant="quiet" summary={t('ann.historyItem', { n: String(r.revision_no), decision: statusLabel(r.decision), when: new Date(r.created_at).toLocaleString() })}><p className="muted">{t('ann.reviewer')} <Identifier value={r.reviewer_id} label={t('ann.reviewerId')} /> {t('ann.review')} <Identifier value={r.record_id} label={t('ann.reviewId')} /></p><DataInspector value={{ original_prediction: r.original_prediction, human_label: r.human_label }} /></Disclosure>) : <p className="muted">{t('ann.noReviews')}</p>}{historyNext && <Button type="button" size="sm" disabled={busy} onClick={() => void loadHistory(true)}>{t('ann.loadEarlier')}</Button>}</div>}
            </div>
          </section>}
        </div>
      </>}
    </Section>
    {campaign && <Section title={t('ann.snapshots')} description={t('ann.snapshotsDesc')}>
      {campaign.label_forecast && <Notice as="p" tone={campaign.label_forecast.state === 'forecast' || campaign.label_forecast.state === 'reached' ? 'info' : 'neutral'} role="status"><strong>{t('ann.forecast')}</strong> {forecastText(campaign.label_forecast)}</Notice>}
      {campaign.snapshots.length ? campaign.snapshots.map(s => <div className="snapshot-row" key={s.snapshot_id}><div><strong>{t('ann.snapshotRow', { cycle: String(s.cycle_no), count: String(s.item_count) })}</strong><span>{t('ann.snapshot')} <Identifier value={s.snapshot_id} label={t('ann.snapshotId')} display="code" /></span></div><div data-ui="actions"><Button type="button" size="sm" disabled={busy} onClick={() => void exportSnapshot(s)}>{t('ann.export')}</Button><Button type="button" size="sm" disabled={busy} onClick={() => void exportSnapshot(s, 'label_studio')}>Label Studio</Button><Button type="button" size="sm" disabled={busy} onClick={() => void exportSnapshot(s, 'hf_jsonl')}>HF datasets</Button>{s.dataset_revision_id && <><LinkButton size="sm" href={resourceHash('dataset-revision', s.dataset_revision_id)}>{t('ann.openVersion')}</LinkButton><LinkButton size="sm" variant="primary" href={handoffHash('training', 'dataset-revision', s.dataset_revision_id)}>{t('ann.train')}</LinkButton></>}</div></div>) : <p className="muted">{t('ann.noSnapshots')}</p>}
    </Section>}
    {campaign?.review_throughput && <Section title="Review throughput" description={campaign.review_throughput.policy}>
      <div className="ml-charts">
        <div className="snapshot-row">
          <div><strong>Labels / hour</strong><span>{campaign.review_throughput.labels_per_hour !== null ? `${campaign.review_throughput.labels_per_hour}/hr` : '—'}</span></div>
          <div><strong>Median time / approved label</strong><span>{campaign.review_throughput.median_seconds_per_approved_label !== null ? `${campaign.review_throughput.median_seconds_per_approved_label}s` : '—'}</span></div>
          <div><strong>Accepted without edit</strong><span>{campaign.review_throughput.accepted_without_edit_rate !== null ? `${Math.round(campaign.review_throughput.accepted_without_edit_rate * 100)}% (${campaign.review_throughput.accepted_without_edit_count}/${campaign.review_throughput.approved_count})` : '—'}</span></div>
        </div>
        {campaign.review_throughput.cycles.some(c => c.labels_per_hour !== null) && <ChartPanel title="Throughput across cycles" description="Labels/hour per batch cycle (idle gaps excluded)"><LineChart series={[{ name: 'Labels / hour', points: campaign.review_throughput.cycles.filter(c => c.labels_per_hour !== null).map(c => ({ x: c.cycle_no, y: c.labels_per_hour as number })) }]} xLabel="Cycle" yLabel="Labels / hr" /></ChartPanel>}
        {!!campaign.review_throughput.cycles.length && <div className="annotation-throughput-table">
          <table>
            <caption>Per-batch review quality and effort</caption>
            <thead><tr><th scope="col">Cycle</th><th scope="col">Labels / hour</th><th scope="col">Median / approved</th><th scope="col">Accepted without edit</th><th scope="col">Timed reviews</th></tr></thead>
            <tbody>{campaign.review_throughput.cycles.map(cycle => <tr key={cycle.cycle_no}>
              <th scope="row">{cycle.cycle_no}</th>
              <td>{cycle.labels_per_hour !== null ? `${cycle.labels_per_hour}/hr` : '—'}</td>
              <td>{cycle.median_seconds_per_approved_label !== null ? `${cycle.median_seconds_per_approved_label}s` : '—'}</td>
              <td>{cycle.accepted_without_edit_rate !== null ? `${Math.round(cycle.accepted_without_edit_rate * 100)}% (${cycle.accepted_without_edit_count}/${cycle.approved_count})` : '—'}</td>
              <td>{cycle.timed_review_count}/{cycle.reviewed_count}</td>
            </tr>)}</tbody>
          </table>
        </div>}
      </div>
    </Section>}
    {campaign && batch && <Disclosure summary={t('ann.insights')} variant="card"><div className="ml-charts">
      <ChartPanel title={t('ann.batchProgress')} description={t('ann.batchProgressDesc', { cycle: String(batch.cycle_no) })}><SegmentBar data={[{ label: t('ann.reviewed'), value: batch.reviewed_count }, { label: t('ann.awaiting'), value: Math.max(0, batch.sample_count - batch.reviewed_count), color: 4 }]} unit={t('ann.unitSamples')} /></ChartPanel>
      <ChartPanel title={t('ann.decisions')} description={t('ann.decisionsDesc', { count: String(tasks.length) })}><BarChart data={[...new Set(tasks.flatMap(item => item.latest_review ? [item.latest_review.decision] : []))].map(decision => ({ label: decision.replaceAll('_', ' '), value: tasks.filter(item => item.latest_review?.decision === decision).length }))} unit={t('ann.unitSamplesCap')} emptyMessage={t('ann.decisionsEmpty')} /></ChartPanel>
      {campaign.snapshots.length > 0 && <ChartPanel title={t('ann.growth')} description={t('ann.growthDesc')}><LineChart series={[{ name: t('ann.growthSeries'), points: campaign.snapshots.map(snapshot => ({ x: snapshot.cycle_no, y: snapshot.item_count })) }]} xLabel={t('ann.closedCycle')} yLabel={t('ann.cumulative')} /></ChartPanel>}
    </div></Disclosure>}
    <Dialog title={t('ann.newCampaign')} description={t('ann.newDesc')} open={setup} onClose={() => setSetup(false)} size="lg"
      footer={<><Button type="button" disabled={busy} onClick={() => setSetup(false)}>{t('common.cancel')}</Button><Button form={campaignFormId} type="submit" variant="primary" disabled={busy || !online || (kind === 'preference_ranking' && !!sourceRevision) || (seed === 'existing_model' && !model) || (!!cycleConfig && (!sourceRevision || kind === 'preference_ranking'))}>{busy ? t('ann.creating') : t('ann.create')}</Button></>}>
      <form id={campaignFormId} data-ui="form" onSubmit={create}>
        <DraftIndicator draft={draft} disabled={busy} />
        {setup && errorNotice}
        <div data-ui="field-grid">
          <TextControl label={t('ann.name')} required maxLength={180} value={name} onChange={e => setName(e.target.value)} />
          <Select label={t('ann.sourceRevision')} value={sourceRevision} onChange={e => setSourceRevision(e.target.value)}><option value="">{t('ann.manualSamples')}</option>{revisions.map((r, index) => <option key={r.revision_id} value={r.revision_id} disabled={kind === 'preference_ranking'}>{r.dataset_name || t('ann.datasetN', { n: String(index + 1) })}  · r{r.revision_no}</option>)}</Select>
          <Select label={t('ann.schema')} value={kind} onChange={e => setKind(e.target.value)}><option value="classification">{t('ann.schema.classification')}</option><option value="text_generation">{t('ann.schema.text')}</option><option value="preference_ranking" disabled={!!sourceRevision}>{t('ann.schema.preference')}</option><option value="ner_span" disabled>{t('ann.schema.ner')}</option><option value="rubric_scoring" disabled>{t('ann.schema.rubric')}</option></Select>
          <Select label={t('ann.seedMode')} value={seed} onChange={e => setSeed(e.target.value)} options={[{ value: 'manual', label: t('ann.seedManual') }, { value: 'existing_model', label: t('ann.seedModel') }]} />
          {kind === 'classification' && <div data-span="full"><TextControl label={t('ann.classes')} required value={classes} onChange={e => setClasses(e.target.value)} /></div>}
          {seed === 'existing_model' && <Select label={t('ann.draftModel')} required value={model} onChange={e => setModel(e.target.value)}><option value="">{t('ann.pinnedVersion')}</option>{models.map(m => <option key={m.id} value={m.model_version_id}>{shownRevision(m)}</option>)}</Select>}
          <div data-span="full"><MultilineControl label={t('ann.guidelines')} rows={3} value={guidelines} onChange={e => setGuidelines(e.target.value)} placeholder={t('ann.guidelinesPlaceholder')} /></div>
          <div data-span="full"><MultilineControl label={t('ann.prompt')} rows={2} maxLength={4000} value={draftPrompt} onChange={e => setDraftPrompt(e.target.value)} hint={t('ann.promptHint')} /></div>
          <div data-span="full"><Checkbox label={t('ann.cycleTrain')} checked={!!cycleConfig} onChange={e => setCycleConfig(e.target.checked ? { ...emptyCycle, base_model_version: model } : null)} /></div>
          {cycleConfig && <div data-span="full"><CampaignCycleSetup token={token} value={cycleConfig} onChange={setCycleConfig} /></div>}
        </div>
        <Disclosure summary={t('ann.limits')} variant="quiet">
          <div data-ui="field-grid">
            <TextControl label={t('ann.cycleLimit')} type="number" min="1" max="100" required value={cycles} onChange={e => setCycles(e.target.value)} />
            <TextControl label={t('ann.budget')} type="number" min="0" max="1000000" step="0.01" required value={budget} onChange={e => setBudget(e.target.value)} />
            <div data-span="full"><MultilineControl label={t('ann.audit')} rows={2} value={auditRefs} onChange={e => setAuditRefs(e.target.value)} placeholder={t('ann.auditPlaceholder')} /></div>
          </div>
        </Disclosure>
        <p className="muted">{t('ann.draftsNote')}</p>
      </form>
    </Dialog>
    <Dialog title={t('ann.addBatch')} description={t('ann.batchDesc')} open={importOpen} onClose={() => setImportOpen(false)} size="lg"
      footer={<><Button type="button" disabled={busy} onClick={() => setImportOpen(false)}>{t('common.cancel')}</Button><Button form={batchFormId} type="submit" variant="primary" disabled={busy || !online || !campaign || campaign.status !== 'active' || (!campaign.configuration?.source_revision && !samples.trim())}>{t('ann.openBatch')}</Button></>}>
      {campaign && <form id={batchFormId} data-ui="form" onSubmit={importBatch}>
        <DraftIndicator draft={batchDraft} disabled={busy} />
        {importOpen && errorNotice}
        <Select label={t('ann.selectionPolicy')} hint={t('ann.selectionHint')} value={selectionPolicy} onChange={e => setSelectionPolicy(e.target.value)} options={[
          { value: 'manual', label: t('ann.selectionManual') },
          { value: 'uncertainty', label: t('ann.selectionUncertainty') },
        ]} />
        {campaign.configuration?.source_revision ? <>
          <TextControl label={t('ann.eligible')} hint={t('ann.eligibleHint')} type="number" required min="1" max="500" value={batchLimit} onChange={e => setBatchLimit(e.target.value)} />
          <div data-ui="actions"><LinkButton size="sm" href={resourceHash('dataset-revision', campaign.configuration.source_revision)}>{t('ann.openSource')}</LinkButton></div>
        </> : <>
          <FileInput label={t('ann.file')} hint={t('ann.fileHint')} accept=".json,.jsonl,.ndjson,application/json,application/x-ndjson" disabled={busy} onChange={e => { const file = e.target.files?.[0]; e.target.value = ''; if (file) void importFile(file); }} />
          <Disclosure summary={t('ann.format')} variant="quiet"><pre className="annotation-format">{sampleFormat}</pre></Disclosure>
          <RecordListEditor title={t('ann.sources')} itemName={t('ann.sample')} fields={sourceFields} maximum={500} uniqueKey="id" value={samples} onChange={setSamples} disabled={busy} description={t('ann.sourcesHelp')} />
        </>}
        <p className="muted">{t('ann.limitNote')}</p>
      </form>}
    </Dialog>
  </div>;
}
