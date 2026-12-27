import { Identifier } from '../components/shared/Identifier';
import { Badge, Button, Checkbox, Dialog, Disclosure, Field, KeyValueList, LinkButton, Notice, RecordTable, Section, Select, StatusBadge, TextControl } from '../components/ui';
import { EmptyState } from '../components/shared/Feedback';
import { InspectorPanel } from '../components/shared/InspectorPanel';
import { useDraft, DraftIndicator } from '../components/shared/Draft';
import { resourceHash } from '../api/resource-routes';
import { runHash } from '../api/runs';
import { DataInspector } from '../components/shared/DataInspector';
import React from 'react';
import { apiRequest, errorMessage, saveArtifact } from '../api/client';
import { allResources } from '../api/resources';
import { ResourceState } from '../components/shared/ResourceState';
import { t } from '../i18n';
import './styles/ml-pages.css';

interface DatasetBankPageProps { token?: string; refreshKey?: number; onImportSuccess?: () => void }
interface BankSource {
  id: string; name: string; category: string; source_kind: string; description: string;
  source_url: string; modalities: string[]; use_cases: string[]; license: string;
  eligibility: string; download_enabled: boolean; acquisition_available: boolean;
  acquisition_status: string; acquisition_blocked_reason: string; pinned_revision: string;
  acquisition_record_limit?: number;
  full_acquisition_available?: boolean;
  full_acquisition?: { pinned_revision: string; measured_selected_bytes: number; record_limit: number };
  size_bytes: number | null; is_size_measured: boolean;
}
interface BudgetPolicy { policy_id: string; name: string; unit: string; currency: string; enabled: boolean }
interface Acquisition {
  source_revision: string; snapshot_id: string; source_id: string; state: string; verified_records: number; planned_records: number;
  transferred_bytes: number; planned_bytes: number; row_count: number | null; revision_id: string | null;
  download_scope?: string; source_files?: { path: string; artifact_id: string; size: number; sha256: string }[]; manifest_artifact_id?: string;
  revision_no: number | null; manifest_digest: string; failures: unknown[]; job: { job_id?: string; status: string; desired_action: string } | null;
}

// Only useState, useRef and useEffect are used here: tests/dataset-bank.test.mjs renders this page with a React stub.
const words = (value: string) => { const text = value.replaceAll('_', ' '); return text ? text[0].toUpperCase() + text.slice(1) : text; };

export function DatasetBankPage({ token, onImportSuccess, refreshKey = 0 }: DatasetBankPageProps) {
  const [error, setError] = React.useState<string | null>(null);
  const [sources, setSources] = React.useState<BankSource[]>([]);
  const [loading, setLoading] = React.useState(true);
  const draft = useDraft('dataset-bank', { query: '', selectedModality: 'all', selectedId: '', budgetPolicyId: '', estimatedAmount: '', shareAlikeSourceId: '', downloadScope: 'sample', storageQuota: '', recordLimit: '' });
  const [recordLimit, setRecordLimit] = draft.field('recordLimit');
  const [history, setHistory] = React.useState<Acquisition[]>([]);
  const [historyError, setHistoryError] = React.useState('');
  const [review, setReview] = React.useState<{ source: BankSource; key: string; body: Record<string, unknown>; preview: unknown; preflight: unknown } | null>(null);
  const [query, setQuery] = draft.field('query');
  const [selectedModality, setSelectedModality] = draft.field('selectedModality');
  const [selectedId, setSelectedId] = draft.field('selectedId');
  const focusInspector = React.useRef(false);
  const [importingId, setImportingId] = React.useState<string | null>(null);
  const [importStatus, setImportStatus] = React.useState<Record<string, { success: boolean; message: string }>>({});
  const [acquisitions, setAcquisitions] = React.useState<Record<string, Acquisition>>({});
  const [budgetPolicies, setBudgetPolicies] = React.useState<BudgetPolicy[]>([]);
  const [budgetLoading, setBudgetLoading] = React.useState(true);
  const [budgetError, setBudgetError] = React.useState<string | null>(null);
  const [budgetRetry, setBudgetRetry] = React.useState(0);
  const [budgetPolicyId, setBudgetPolicyId] = draft.field('budgetPolicyId');
  const [estimatedAmount, setEstimatedAmount] = draft.field('estimatedAmount');
  const [shareAlikeSourceId, setShareAlikeSourceId] = draft.field('shareAlikeSourceId');
  const [downloadScope, setDownloadScope] = draft.field('downloadScope');
  const [storageQuota, setStorageQuota] = draft.field('storageQuota');
  const acquisitionKey = (source: BankSource) => source.id + (downloadScope === 'full' ? ':full' : '');
  const available = (source: BankSource) => downloadScope === 'full' ? source.full_acquisition_available : source.acquisition_available;
  const qualifiedBytes = (source: BankSource) => downloadScope === 'full' ? source.full_acquisition?.measured_selected_bytes : source.size_bytes;
  const qualifiedCount = (source: BankSource) => acquisitions[acquisitionKey(source)]?.planned_records ?? (downloadScope === 'full' ? source.full_acquisition?.record_limit : recordLimit ? Number(recordLimit) : source.acquisition_record_limit);
  const storageBytes = (source: BankSource) => storageQuota ? Number(storageQuota) : 2 * (qualifiedBytes(source) || 0);
  const storageReady = (source: BankSource) => downloadScope !== 'full' || Number.isSafeInteger(storageBytes(source)) && storageBytes(source) >= 2 * (qualifiedBytes(source) || 0);
  const selectedBudget = budgetPolicies.find(policy => policy.policy_id === budgetPolicyId);
  const validEstimate = /^\d{1,18}(?:\.\d{1,6})?$/.test(estimatedAmount.trim()) && Number(estimatedAmount) > 0;
  const budgetReady = !budgetLoading && !budgetError && (!budgetPolicies.length || (selectedBudget?.unit === 'bank_acquisition_records' && validEstimate));
  const budgetBody = budgetPolicies.length ? { budget_policy_id: budgetPolicyId, estimated_amount: estimatedAmount.trim() } : {};
  const licenseReady = (source: BankSource) => source.eligibility === 'eligible' || (source.eligibility === 'opt_in_required' && shareAlikeSourceId === source.id);
  const scopeBody = (source: BankSource) => ({ ...(downloadScope === 'full' ? { download_scope: 'full' } : {}),
    ...(source.eligibility === 'opt_in_required' || downloadScope === 'full' ? { project_policy: {
      ...(source.eligibility === 'opt_in_required' ? { allow_share_alike: true } : {}),
      ...(downloadScope === 'full' ? { max_storage_quota_bytes: storageBytes(source) } : {}),
    } } : {}) });
  const acquisitionBody = (source: BankSource) => ({ ...budgetBody, ...scopeBody(source), source_revision: downloadScope === 'full' ? source.full_acquisition?.pinned_revision : source.pinned_revision, ...(recordLimit && downloadScope !== 'full' ? { record_limit: Number(recordLimit) } : {}) });
  const acquisitionRequest = React.useRef<AbortController | null>(null);
  const currentToken = React.useRef(token);
  currentToken.current = token;

  React.useEffect(() => {
    setAcquisitions({}); setImportStatus({}); setImportingId(null);
    return () => { acquisitionRequest.current?.abort(); acquisitionRequest.current = null; };
  }, [token]);
  React.useEffect(() => {
    const controller = new AbortController();
    setSources([]); setError(null);
    if (!token?.trim()) { setLoading(false); setError(t('bank.needKey')); return; }
    setLoading(true);
    apiRequest<{ sources: BankSource[] }>('/api/v1/dataset-bank/sources/', token, { signal: controller.signal })
      .then(data => { if (!controller.signal.aborted) setSources(data.sources); })
      .catch(err => { if (!controller.signal.aborted) setError(errorMessage(err)); })
      .finally(() => { if (!controller.signal.aborted) setLoading(false); });
    return () => controller.abort();
  }, [token, refreshKey]);

  React.useEffect(() => {
    const controller = new AbortController();
    setBudgetLoading(true); setBudgetError(null); setBudgetPolicies([]);
    allResources<BudgetPolicy>('/api/v1/budget-policies/', token || '', controller.signal)
      .then(policies => { if (!controller.signal.aborted) {
        const enabled = policies.filter(policy => policy.enabled);
        setBudgetPolicies(enabled);
        setBudgetPolicyId(current => enabled.some(policy => policy.policy_id === current) ? current : '');
      } })
      .catch(err => { if (!controller.signal.aborted) setBudgetError(errorMessage(err)); })
      .finally(() => { if (!controller.signal.aborted) setBudgetLoading(false); });
    return () => controller.abort();
  }, [token, refreshKey, budgetRetry]);

  React.useEffect(() => {
    const c = new AbortController(); setHistoryError('');
    allResources<Acquisition>('/api/v1/dataset-bank/acquisitions/', token || '', c.signal)
      .then(rows => { if (!c.signal.aborted) { setHistory(rows); const latest: Record<string, Acquisition> = {}; for (const row of rows) { const key = row.source_id + (row.download_scope === 'full' ? ':full' : ''); if (!latest[key]) latest[key] = row; } setAcquisitions(latest); } })
      .catch(e => { if (!c.signal.aborted) setHistoryError(errorMessage(e)); });
    return () => c.abort();
  }, [token, refreshKey]);
  React.useEffect(() => { focusInspector.current = false; });

  async function reviewAcquisition(source: BankSource) {
    if (!token?.trim() || acquisitionRequest.current || !budgetReady || !available(source) || !storageReady(source) || !source.download_enabled || !licenseReady(source)) return;
    const c = new AbortController(); acquisitionRequest.current = c; setImportingId(source.id); setReview(null);
    const body = acquisitionBody(source);
    try {
      const [card, preview, preflight] = await Promise.all([
        apiRequest(`/api/v1/dataset-bank/sources/${source.id}/`, token, { signal: c.signal }),
        apiRequest(`/api/v1/dataset-bank/sources/${source.id}/preview/?limit=3`, token, { signal: c.signal }),
        apiRequest(`/api/v1/dataset-bank/sources/${source.id}/preflight/`, token, { method: 'POST', body: JSON.stringify(body), signal: c.signal }),
      ]);
      if (!c.signal.aborted) setReview({ source, key: acquisitionKey(source), body, preview: { card, samples: preview }, preflight });
    } catch (e) { if (!c.signal.aborted) setImportStatus(prior => ({ ...prior, [acquisitionKey(source)]: { success: false, message: errorMessage(e) } })); }
    finally { if (acquisitionRequest.current === c) { acquisitionRequest.current = null; setImportingId(null); } }
  }

  async function handleImport(source: BankSource, body: Record<string, unknown> = acquisitionBody(source), key = acquisitionKey(source)) {
    if (!token?.trim() || acquisitionRequest.current || !budgetReady || !available(source) || !storageReady(source) || !source.download_enabled || !licenseReady(source)) return;
    const requestToken = token;
    const controller = new AbortController();
    acquisitionRequest.current = controller;
    const isCurrent = () => !controller.signal.aborted && acquisitionRequest.current === controller && currentToken.current === requestToken;
    setImportingId(source.id);
    try {
      await apiRequest(`/api/v1/dataset-bank/sources/${source.id}/preflight/`, token, { method: 'POST', body: JSON.stringify(body), signal: controller.signal });
      if (!isCurrent()) return;
      const data = await apiRequest<Acquisition>(`/api/v1/dataset-bank/sources/${source.id}/acquisitions/`, token, { method: 'POST', body: JSON.stringify(body), signal: controller.signal });
      if (!isCurrent()) return;
      setReview(null); setAcquisitions(previous => ({ ...previous, [key]: data }));
      setImportStatus(prev => ({ ...prev, [key]: { success: true, message: data.revision_id ? t('bank.publishedRevision', { n: String(data.revision_no), rows: data.row_count?.toLocaleString() ?? '' }) : downloadScope === 'full' ? t('bank.fullQueued') : t('bank.queued') } }));
      if (data.revision_id) onImportSuccess?.();
    } catch (err) {
      if (isCurrent()) setImportStatus(prev => ({ ...prev, [key]: { success: false, message: errorMessage(err) } }));
    } finally { if (isCurrent()) { acquisitionRequest.current = null; setImportingId(null); } }
  }

  async function updateAcquisition(source: BankSource, action?: 'cancel' | 'resume') {
    const acquisition = acquisitions[acquisitionKey(source)];
    if (!acquisition || !token?.trim() || acquisitionRequest.current || (action === 'resume' && !budgetReady)) return;
    const requestToken = token;
    const controller = new AbortController();
    acquisitionRequest.current = controller;
    const isCurrent = () => !controller.signal.aborted && acquisitionRequest.current === controller && currentToken.current === requestToken;
    setImportingId(source.id);
    try {
      const data = await apiRequest<Acquisition>(`/api/v1/dataset-bank/acquisitions/${acquisition.snapshot_id}/${action ? `${action}/` : ''}`, token, action ? { method: 'POST', body: JSON.stringify(action === 'resume' ? budgetBody : {}), signal: controller.signal } : { signal: controller.signal });
      if (!isCurrent()) return;
      setAcquisitions(previous => ({ ...previous, [acquisitionKey(source)]: data }));
      setImportStatus(previous => ({ ...previous, [acquisitionKey(source)]: { success: data.state !== 'failed', message: data.revision_id ? t('bank.publishedRevision', { n: String(data.revision_no), rows: data.row_count?.toLocaleString() ?? '' }) : t('bank.progress', { state: words(data.state), done: String(data.verified_records), total: String(data.planned_records), unit: data.download_scope === 'full' ? t('bank.files') : t('bank.records') }) } }));
      if (data.revision_id && !acquisition.revision_id) onImportSuccess?.();
    } catch (err) {
      if (isCurrent()) setImportStatus(previous => ({ ...previous, [acquisitionKey(source)]: { success: false, message: errorMessage(err) } }));
    } finally { if (isCurrent()) { acquisitionRequest.current = null; setImportingId(null); } }
  }

  async function downloadFile(source: BankSource, artifactId: string, name: string) {
    if (!token || acquisitionRequest.current) return;
    const controller = new AbortController();
    acquisitionRequest.current = controller;
    setImportingId(source.id);
    try { await saveArtifact(artifactId, name, token, controller.signal); }
    catch (err) { if (!controller.signal.aborted) setImportStatus(previous => ({ ...previous, [acquisitionKey(source)]: { success: false, message: errorMessage(err) } })); }
    finally { if (acquisitionRequest.current === controller) { acquisitionRequest.current = null; setImportingId(null); } }
  }

  const modalities = [...new Set(sources.flatMap(source => source.modalities || []))].sort();
  const filtered = sources.filter(source => [source.name, source.description, source.license].some(value => value.toLowerCase().includes(query.toLowerCase()))
    && (selectedModality === 'all' || source.modalities?.includes(selectedModality)));
  const selected = filtered.find(source => source.id === selectedId);
  const status = selected ? importStatus[acquisitionKey(selected)] : undefined;
  const acquisition = selected ? acquisitions[acquisitionKey(selected)] : undefined;
  const busy = importingId !== null;
  const sourceHistory = selected ? history.filter(item => item.source_id === selected.id && (item.download_scope || 'sample') === downloadScope) : [];
  const pinnedRevision = selected ? (downloadScope === 'full' ? selected.full_acquisition?.pinned_revision : selected.pinned_revision) : undefined;
  const unitLabel = downloadScope === 'full' ? t('bank.sourceFiles') : t('bank.records');

  return <div className="ml-page">
    <Section title={t('bank.title')} description={t('bank.hint')} actions={<>
      <Field className="ml-search" aria-label={t('bank.search')} placeholder={t('bank.searchPlaceholder')} value={query} onChange={e => setQuery(e.target.value)} />
      <Select aria-label={t('bank.modality')} value={selectedModality} onChange={e => setSelectedModality(e.target.value)}><option value="all">{t('bank.allModalities')}</option>{modalities.map(modality => <option key={modality} value={modality}>{modality}</option>)}</Select>
      <Button type="button" variant="quiet" onClick={() => { setQuery(''); setSelectedModality('all'); }} disabled={!query && selectedModality === 'all'}>{t('bank.clear')}</Button>
    </>}>
      <ResourceState loading={loading} error={error} />
      <div data-ui="split" data-open={selected ? '' : undefined}>
        <div className="ml-list">
          {!loading && !error && <p className="ml-footnote">{t('bank.count', { shown: String(filtered.length), total: String(sources.length) })}</p>}
          {!loading && !error && !filtered.length && <EmptyState kind="search" title={t('bank.noMatch')} description={t('bank.noMatchHint')} />}
          {filtered.length > 0 && <div className="table-scroll" tabIndex={0}><RecordTable>
            <thead><tr><th>{t('bank.col.source')}</th><th>{t('bank.modality')}</th><th>{t('bank.col.license')}</th><th>{t('bank.col.eligibility')}</th><th>{t('bank.col.details')}</th></tr></thead>
            <tbody>{filtered.map(source => <tr key={source.id} aria-selected={selected?.id === source.id || undefined}>
              <td><strong>{source.name}</strong><small dir="auto">{source.description}</small></td>
              <td><div data-ui="actions">{source.modalities?.map(modality => <Badge key={modality}>{modality}</Badge>)}</div></td>
              <td>{source.license || t('bank.notProvided')}</td>
              <td><StatusBadge status={source.eligibility} label={words(source.eligibility)} /></td>
              <td><Button type="button" size="sm" aria-pressed={selected?.id === source.id} aria-label={t('bank.inspectName', { name: source.name })} disabled={busy} onClick={() => { focusInspector.current = true; setSelectedId(source.id); setReview(null); }}>{t('bank.inspect')}</Button></td>
            </tr>)}</tbody>
          </RecordTable></div>}
        </div>
        {selected && <InspectorPanel key={selected.id} eyebrow={t('bank.col.source')} title={selected.name} closeLabel={t('bank.close')} onClose={() => { setSelectedId(''); setReview(null); }} focusOnOpen={focusInspector.current}>
          <p className="muted" dir="auto">{selected.description}</p>
          <KeyValueList items={[
            { label: t('bank.col.license'), value: selected.license || t('bank.notProvided') },
            { label: t('bank.category'), value: `${selected.category} · ${words(selected.source_kind)}` },
            { label: t('bank.modalities'), value: selected.modalities?.join(', ') || t('bank.notProvided') },
            { label: t('bank.col.eligibility'), value: <StatusBadge status={selected.eligibility} label={words(selected.eligibility)} /> },
            { label: t('bank.acquisition'), value: available(selected) ? t('bank.qualified', { scope: qualifiedCount(selected) ? `${qualifiedCount(selected)} ${unitLabel}` : t('bank.scopeNotQualified') }) : t('bank.unavailable') },
            { label: t('bank.pinned'), value: pinnedRevision ? <Identifier value={pinnedRevision} label={t('spec.pinnedRevision')} display="code" /> : t('bank.notQualified') },
            { label: t('bank.size'), value: qualifiedBytes(selected) != null ? t('bank.measuredBytes', { n: qualifiedBytes(selected)?.toLocaleString() ?? '' }) : t('bank.notMeasured') },
          ]} />
          {!!selected.use_cases?.length && <div data-ui="actions">{selected.use_cases.map(useCase => <Badge key={useCase}>{words(useCase)}</Badge>)}</div>}
          <Select label={t('bank.scope')} value={downloadScope} disabled={busy} onChange={event => { setDownloadScope(event.target.value); setStorageQuota(''); }}><option value="sample">{t('bank.samplesScope')}</option><option value="full" disabled={!selected.full_acquisition_available}>{t('bank.fullScope')}</option></Select>
          {downloadScope === 'full' && <TextControl label={t('bank.storage')} hint={t('bank.storageHint', { n: (2 * (qualifiedBytes(selected) || 0)).toLocaleString() })} type="number" min={2 * (qualifiedBytes(selected) || 0)} step="1" value={storageQuota || String(2 * (qualifiedBytes(selected) || 0))} disabled={busy} onChange={event => setStorageQuota(event.target.value)} aria-invalid={!storageReady(selected)} />}
          {!acquisition && downloadScope === 'sample' && <TextControl label={t('bank.recordsToAcquire')} type="number" min="1" max={selected.acquisition_record_limit} value={recordLimit} disabled={busy} placeholder={String(selected.acquisition_record_limit || '')} onChange={e => setRecordLimit(e.target.value)} />}
          {status && <Notice tone={status.success ? 'success' : 'error'} role={status.success ? 'status' : 'alert'}>{status.message}</Notice>}
          {historyError && <p role="alert" className="error-text">{t('bank.historyError', { error: historyError })}</p>}
          {acquisition ? <div data-ui="form">
            <KeyValueList items={[
              { label: t('bank.transferState'), value: <StatusBadge status={acquisition.state} label={words(acquisition.state)} /> },
              { label: t('bank.job'), value: acquisition.job?.status ? words(acquisition.job.status) : t('bank.notRecorded') },
              ...(acquisition.job?.desired_action ? [{ label: t('bank.requestedAction'), value: words(acquisition.job.desired_action) }] : []),
              { label: downloadScope === 'full' ? t('bank.verifiedFiles') : t('bank.verifiedRecords'), value: `${acquisition.verified_records} / ${acquisition.planned_records}` },
              { label: t('bank.verifiedBytes'), value: `${acquisition.transferred_bytes.toLocaleString()} / ${acquisition.planned_bytes.toLocaleString()}` },
            ]} />
            <progress value={acquisition.transferred_bytes} max={acquisition.planned_bytes || 1} aria-label={t('bank.bytesLabel')} />
            <div data-ui="actions">
              <Button type="button" size="sm" disabled={busy} onClick={() => void updateAcquisition(selected)}>{t('bank.refresh')}</Button>
              {!acquisition.revision_id && acquisition.state === 'ingesting' && <Button type="button" size="sm" disabled={busy || acquisition.job?.desired_action === 'cancel'} onClick={() => void updateAcquisition(selected, 'cancel')}>{acquisition.job?.desired_action === 'cancel' ? t('bank.cancelRequested') : t('bank.cancel')}</Button>}
              {['failed', 'cancelled'].includes(acquisition.state) && <Button type="button" size="sm" disabled={busy || !budgetReady} onClick={() => void updateAcquisition(selected, 'resume')}>{t('bank.resume')}</Button>}
              {acquisition.job?.job_id && <LinkButton size="sm" href={runHash('job', acquisition.job.job_id)}>{t('bank.openJob')}</LinkButton>}
              {acquisition.revision_id && <LinkButton size="sm" variant="primary" href={resourceHash('dataset-revision', acquisition.revision_id)}>{t('bank.openVersion')}</LinkButton>}
            </div>
            {!!acquisition.failures?.length && <Disclosure summary={t('bank.failures')} variant="quiet"><DataInspector value={acquisition.failures} /></Disclosure>}
            {acquisition.state === 'ready' && acquisition.download_scope === 'full' && <Disclosure summary={t('bank.releaseFiles')} variant="quiet"><div data-ui="actions">{acquisition.source_files?.map(file => <Button key={file.path} type="button" size="sm" disabled={busy} onClick={() => void downloadFile(selected, file.artifact_id, file.path.split('/').at(-1) || 'dataset')}>{t('bank.saveFile', { path: file.path, n: file.size.toLocaleString() })}</Button>)}{acquisition.manifest_artifact_id && <Button type="button" size="sm" disabled={busy} onClick={() => void downloadFile(selected, acquisition.manifest_artifact_id!, 'full-release.json')}>{t('bank.saveManifest')}</Button>}</div></Disclosure>}
          </div> : <div data-ui="actions"><Button type="button" variant="primary" onClick={() => void reviewAcquisition(selected)} disabled={!token?.trim() || busy || !budgetReady || !selected.download_enabled || !available(selected) || !storageReady(selected) || !licenseReady(selected)}>{importingId === selected.id ? t('bank.checking') : t('bank.review')}</Button></div>}
          {!available(selected) && <p className="muted">{selected.acquisition_blocked_reason || t('bank.noConnector')}</p>}
          {review?.source.id === selected.id && <Dialog title={t('bank.confirmTitle')} description={t('bank.confirmHint')} open onClose={() => setReview(null)} size="lg">
            <Disclosure summary={t('bank.preview')} variant="quiet" open><DataInspector value={review.preview} /></Disclosure>
            <Disclosure summary={t('bank.preflight')} variant="quiet"><DataInspector value={review.preflight} /></Disclosure>
            <Disclosure summary={t('bank.request')} variant="quiet"><DataInspector value={review.body} /></Disclosure>
            <div data-ui="actions"><Button type="button" variant="primary" disabled={busy} onClick={() => void handleImport(review.source, review.body, review.key)}>{t('bank.confirm')}</Button><Button type="button" disabled={busy} onClick={() => setReview(null)}>{t('bank.closeReview')}</Button></div>
          </Dialog>}
          {(available(selected) || acquisition) && <Disclosure summary={t('bank.budgetConsent')} variant="quiet" open>
            <div data-ui="form">
              {budgetLoading ? <p className="muted" role="status">{t('bank.checkingBudget')}</p> : budgetError ? <Notice tone="error" role="alert">{t('bank.budgetError', { error: budgetError })} <Button type="button" size="sm" disabled={busy} onClick={() => setBudgetRetry(value => value + 1)}>{t('bank.retryBudget')}</Button></Notice> : budgetPolicies.length ? <>
                <Select label={t('bank.policy')} hint={budgetPolicies.some(policy => policy.unit === 'bank_acquisition_records') ? t('bank.planned', { n: String(qualifiedCount(selected) ?? t('bank.checkPreflight')), unit: unitLabel }) : t('bank.noCompatible')} disabled={busy} value={budgetPolicyId} onChange={event => { setBudgetPolicyId(event.target.value); setEstimatedAmount(''); }}><option value="">{t('bank.choosePolicy')}</option>{budgetPolicies.filter(policy => policy.unit === 'bank_acquisition_records').map(policy => <option value={policy.policy_id} key={policy.policy_id}>{policy.name}{policy.currency ? ` · ${policy.currency}` : ''}</option>)}</Select>
                <TextControl label={t('bank.estimate', { unit: `${selectedBudget?.unit === 'bank_acquisition_records' ? t('bank.records') : selectedBudget?.unit || t('bank.records')}${selectedBudget?.currency ? ` · ${selectedBudget.currency}` : ''}` })} hint={t('bank.estimateHint')} disabled={busy} type="number" min="0.000001" step="0.000001" inputMode="decimal" value={estimatedAmount} onChange={event => setEstimatedAmount(event.target.value)} aria-invalid={!!estimatedAmount && !validEstimate} placeholder={t('bank.estimatePlaceholder')} />
              </> : <p className="muted">{t('bank.noPolicies')}</p>}
              {!acquisition && selected.eligibility === 'opt_in_required' && available(selected) && <Checkbox label={t('bank.shareAlike')} checked={shareAlikeSourceId === selected.id} disabled={busy} onChange={event => setShareAlikeSourceId(event.target.checked ? selected.id : '')} />}
            </div>
          </Disclosure>}
          {sourceHistory.length > 0 && <Disclosure summary={t('bank.history')} variant="quiet">
            <Select label={t('bank.saved')} value={acquisition?.snapshot_id || ''} disabled={busy} onChange={e => { const saved = history.find(item => item.snapshot_id === e.target.value); if (saved) setAcquisitions(previous => ({ ...previous, [acquisitionKey(selected)]: saved })); }}>{sourceHistory.map(item => <option key={item.snapshot_id} value={item.snapshot_id}>{item.source_revision} · {words(item.state)} · {item.verified_records}/{item.planned_records}</option>)}</Select>
          </Disclosure>}
          <DraftIndicator draft={draft} disabled={busy} />
          <p className="ml-footnote"><a href={selected.source_url} target="_blank" rel="noopener noreferrer">{t('bank.viewSource')}</a></p>
        </InspectorPanel>}
      </div>
    </Section>
  </div>;
}
