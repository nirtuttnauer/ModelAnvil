import { Button, Disclosure, Field, KeyValueList, RecordTable, Section, Select, StatusBadge } from '../components/ui';
import { EmptyState } from '../components/shared/Feedback';
import { Identifier } from '../components/shared/Identifier';
import { InspectorPanel } from '../components/shared/InspectorPanel';
import { DataInspector } from '../components/shared/DataInspector';
import { useEffect, useState } from 'react';
import { apiRequest, errorMessage } from '../api/client';
import { ComputeSetup } from '../components/operations/ComputeSetup';
import { computeReadiness } from '../api/compute';
import { allResources } from '../api/resources';
import { ResourceState } from '../components/shared/ResourceState';
import { statusLabel } from '../api/status';
import { ChartPanel, BarChart } from '../components/shared/Charts';
import { t, tp } from '../i18n';
import './styles/operations.css';
import { ExternalCompute } from '../components/operations/ExternalCompute';
import { HomeComputers } from '../components/operations/HomeComputers';
import { PhoneHelpers } from '../components/operations/PhoneHelpers';

interface Pool { id: number; name: string; status: string; queue_name: string; result_egress: string }
interface Worker { id: number; name: string; pool: number; pool_name: string; status: string; slots: number; capabilities: { setup_profile?: string; training_runtime?: string; memory_bytes?: number }; capacity?: { configured_slots: number; allocated_slots: number; free_slots: number | null; active_jobs: number; drain_requested: boolean; drain_acknowledged_at: string | null; ownership_unresolved: boolean; reason: string; observed_at: string }; connection_state?: string; last_heartbeat_at: string | null }
interface Runner { manifest_id: string; name: string; version: string; enabled: boolean; compatibility: unknown }
interface QueuedJob { job_id: string; name: string; queue_age_seconds: number; reason: string; requirements: unknown }

export function InfrastructurePage({ token, refreshKey }: { token: string; refreshKey: number }) {
  const [pools, setPools] = useState<Pool[]>([]); const [workers, setWorkers] = useState<Worker[]>([]); const [runners, setRunners] = useState<Runner[]>([]);
  const [loading, setLoading] = useState(true); const [error, setError] = useState<string | null>(null); const [retry, setRetry] = useState(0);
  const [poolFilter, setPoolFilter] = useState('all');
  const [query, setQuery] = useState('');
  const [selectedWorker, setSelectedWorker] = useState<Worker | null>(null);
  const [canAdmin, setCanAdmin] = useState(false);
  const [setupOpen, setSetupOpen] = useState(false);
  const [externalOpen, setExternalOpen] = useState(false);
  const [actionError, setActionError] = useState('');
  const [queue, setQueue] = useState<QueuedJob[]>([]);
  const [queueError, setQueueError] = useState('');
  const [actionBusy, setActionBusy] = useState(false);
  async function revoke(worker: Worker) {
    setActionBusy(true); setActionError('');
    try { await apiRequest(`/api/v1/workers/${worker.id}/credential/revoke/`, token, { method: 'POST', body: '{}' }); setRetry(v => v + 1); }
    catch(e) { setActionError(errorMessage(e)); } finally { setActionBusy(false); }
  }
  useEffect(() => { const c = new AbortController(); setLoading(true); setError(null); setPools([]); setWorkers([]); setRunners([]); Promise.all([allResources<Pool>('/api/v1/worker-pools/', token, c.signal), allResources<Worker>('/api/v1/worker-inventory/', token, c.signal), allResources<Runner>('/api/v1/runner-manifests/', token, c.signal)]).then(([p, w, r]) => { if (!c.signal.aborted) { setPools(p); setWorkers(w); setRunners(r); setSelectedWorker(current => current ? w.find(worker => worker.id === current.id) || null : null); } }).catch(e => { if (!c.signal.aborted) setError(errorMessage(e)); }).finally(() => { if (!c.signal.aborted) setLoading(false); }); return () => c.abort(); }, [token, refreshKey, retry]);
  useEffect(() => { const c = new AbortController(); apiRequest<{ rows: QueuedJob[] }>('/api/v1/worker-inventory/queue-diagnosis/', token, { signal: c.signal }).then(result => { if (!c.signal.aborted) { setQueue(result.rows); setQueueError(''); } }).catch(e => { if (!c.signal.aborted) setQueueError(errorMessage(e)); }); return () => c.abort(); }, [token, refreshKey, retry]);
  useEffect(() => { const timer = setInterval(() => { if (document.visibilityState === 'visible') setRetry(v => v+1); }, 15000); return () => clearInterval(timer); }, []);
  async function drain(type: 'worker-inventory' | 'worker-pools', id: number, draining: boolean) {
    setActionBusy(true); setActionError('');
    try { await apiRequest(`/api/v1/${type}/${id}/drain/`, token, { method: 'POST', body: JSON.stringify({ draining }) }); setRetry(v => v+1); }
    catch (e) { setActionError(errorMessage(e)); } finally { setActionBusy(false); }
  }
  async function changeEgress(pool: Pool, result_egress: string) {
    setActionBusy(true); setActionError('');
    try { await apiRequest(`/api/v1/worker-pools/${pool.id}/result-policy/`, token, { method: 'POST', body: JSON.stringify({ result_egress }) }); setRetry(v => v+1); }
    catch (e) { setActionError(errorMessage(e)); } finally { setActionBusy(false); }
  }
  const filtered = workers.filter(w => (poolFilter === 'all' || String(w.pool) === poolFilter) && `${w.name} ${w.pool_name} ${w.status}`.toLowerCase().includes(query.toLowerCase()));
  const configured = (w: Worker) => w.capacity?.configured_slots ?? w.slots;
  const slotInventory = pools.map(p => ({ label: p.name, value: workers.filter(w => w.pool === p.id).reduce((total, w) => total + configured(w), 0), detail: t('infra.registeredWorkers', { n: String(workers.filter(w => w.pool === p.id).length) }), color: 0 }));
  const workerCounts = pools.map(p => ({ label: p.name, value: workers.filter(w => w.pool === p.id).length, color: 0 }));
  const capacity = selectedWorker?.capacity;
  const drainText = capacity ? capacity.drain_requested ? capacity.drain_acknowledged_at ? t('infra.drainAck') : t('infra.drainRequested') : t('infra.claimsEnabled') : null;

  return <div className="ops-page">
    <HomeComputers token={token} refreshKey={refreshKey} onChange={() => setRetry(v => v + 1)} />
    <PhoneHelpers token={token} refreshKey={refreshKey} />
    <Section title={t('infra.workers')} description={t('infra.workersHint')} actions={<>
      <Field className="ops-search" aria-label={t('infra.search')} placeholder={t('infra.search')} value={query} onChange={e => setQuery(e.target.value)} />
      <Select aria-label={t('infra.filterPool')} value={poolFilter} onChange={e => setPoolFilter(e.target.value)}><option value="all">{t('infra.allPools')}</option>{pools.map(p => <option key={p.id} value={p.id}>{p.name}</option>)}</Select>
      {canAdmin && <Button type="button" variant="primary" onClick={() => setSetupOpen(true)}>{t('infra.register')}</Button>}
      <Button type="button" variant="quiet" disabled={loading} onClick={() => setRetry(v => v + 1)}>{t('common.refresh')}</Button>
    </>}>
      <ResourceState loading={loading && !workers.length} error={error} onRetry={() => setRetry(v => v + 1)} />
      {actionError && <p role="alert" className="error-text">{actionError}</p>}
      <div data-ui="split" data-open={selectedWorker ? '' : undefined}>
        <div className="ops-main">
          {!loading && !error && <p className="ops-count">{t('infra.count', { shown: String(filtered.length), total: String(workers.length) })} · {tp('infra.poolCount', pools.length)}</p>}
          {!loading && !error && !filtered.length && <EmptyState kind={workers.length ? 'search' : 'workers'} title={workers.length ? t('infra.noMatch') : t('infra.noWorkers')} description={workers.length ? t('infra.noMatchHint') : t('infra.noWorkersHint')} />}
          {!!filtered.length && <div className="table-scroll" tabIndex={0}><RecordTable>
            <thead><tr><th>{t('infra.worker')}</th><th>{t('infra.pool')}</th><th>{t('common.state')}</th><th>{t('infra.slots')}</th><th>{t('infra.lastHeartbeat')}</th></tr></thead>
            <tbody>{filtered.map(w => <tr key={w.id} aria-selected={selectedWorker?.id === w.id || undefined}>
              <td><Button type="button" variant="quiet" size="sm" onClick={() => setSelectedWorker(w)}>{w.name}</Button></td>
              <td>{w.pool_name || t('infra.workerPool')}</td>
              <td><StatusBadge status={w.status} /></td>
              <td>{t('infra.configured', { n: String(configured(w)) })}<small>{t('infra.allocFree', { allocated: String(w.capacity?.allocated_slots ?? t('common.unknown')), free: String(w.capacity?.free_slots ?? t('common.unknown')) })}</small></td>
              <td>{w.last_heartbeat_at ? new Date(w.last_heartbeat_at).toLocaleString() : t('common.notReported')}</td>
            </tr>)}</tbody>
          </RecordTable></div>}
        </div>
        {selectedWorker && <InspectorPanel key={selectedWorker.id} eyebrow={t('infra.worker')} title={selectedWorker.name} closeLabel={t('infra.closeWorker')} onClose={() => setSelectedWorker(null)}>
          <div data-ui="actions"><StatusBadge status={selectedWorker.status} /><span className="muted">{computeReadiness(selectedWorker)}</span></div>
          <KeyValueList items={[
            { label: t('infra.pool'), value: selectedWorker.pool_name },
            { label: t('infra.configuredSlots'), value: configured(selectedWorker) },
            { label: t('infra.allocated'), value: capacity?.allocated_slots ?? t('common.unknown') },
            { label: t('infra.free'), value: capacity?.free_slots ?? t('common.unknown') },
            { label: t('infra.activeJobs'), value: capacity?.active_jobs ?? t('common.unknown') },
            { label: t('infra.lastHeartbeat'), value: selectedWorker.last_heartbeat_at ? new Date(selectedWorker.last_heartbeat_at).toLocaleString() : t('common.notReported') },
            { label: t('infra.egress'), value: pools.find(p => p.id === selectedWorker.pool)?.result_egress || t('common.notReported') },
            { label: t('infra.workerId'), value: <Identifier value={selectedWorker.id} label={t('infra.workerRecordId')} display="code" /> },
          ]} />
          {drainText && <p role="status">{drainText}</p>}
          {canAdmin && <div data-ui="actions">
            {capacity && <Button type="button" disabled={actionBusy} onClick={() => void drain('worker-inventory', selectedWorker.id, !capacity.drain_requested)}>{capacity.drain_requested ? t('infra.enableClaims') : t('infra.drainWorker')}</Button>}
            <Button type="button" disabled={actionBusy} onClick={() => void revoke(selectedWorker)}>{actionBusy ? t('infra.revoking') : t('infra.revoke')}</Button>
          </div>}
          <Disclosure summary={t('infra.capabilities')} variant="quiet"><DataInspector value={selectedWorker.capabilities} /></Disclosure>
          {capacity && <Disclosure summary={t('infra.observed')} variant="quiet"><DataInspector value={capacity} /></Disclosure>}
          <p className="ops-footnote">{t('infra.slotNote')}</p>
        </InspectorPanel>}
      </div>
    </Section>
    <Disclosure summary={t('infra.external')} variant="card" open={externalOpen} onToggle={event => setExternalOpen(event.currentTarget.open)}>{externalOpen && <ExternalCompute key={token} token={token} refreshKey={refreshKey} onChange={() => setRetry(v => v + 1)} />}</Disclosure>
    <Disclosure summary={t('infra.pools')} variant="card">
      {!loading && !error && !pools.length && <p className="muted">{t('infra.noPools')}</p>}
      {!!pools.length && <div className="table-scroll" tabIndex={0}><RecordTable>
        <thead><tr><th>{t('infra.pool')}</th><th>{t('common.state')}</th><th>{t('infra.queue')}</th><th>{t('infra.egress')}</th>{canAdmin && <th>{t('common.actions')}</th>}</tr></thead>
        <tbody>{pools.map(p => <tr key={p.id}><td>{p.name}</td><td><StatusBadge status={p.status} /></td><td>{p.queue_name || t('infra.default')}</td><td>{statusLabel(p.result_egress)}</td>
          {canAdmin && <td><div data-ui="actions">
            <Button type="button" size="sm" disabled={actionBusy} onClick={() => void drain('worker-pools', p.id, p.status === 'active')}>{p.status === 'active' ? t('infra.drainPool') : t('infra.enablePool')}</Button>
            <Select aria-label={t('infra.resultPolicy', { name: p.name })} disabled={actionBusy} value={p.result_egress} onChange={e => void changeEgress(p, e.target.value)} options={[{ value: 'envelope', label: t('infra.envelope') }, { value: 'metadata_only', label: t('infra.metadataOnly') }]} />
          </div></td>}
        </tr>)}</tbody>
      </RecordTable></div>}
    </Disclosure>
    <Disclosure summary={t('infra.queued')} variant="card">
      {queueError && <p role="alert" className="error-text">{queueError}</p>}
      {queue.length ? <div className="ops-queue">{queue.map(job => <div key={job.job_id}><a href={`#runs/job/${job.job_id}`}>{job.name}</a><p>{t('infra.queuedFor', { n: String(job.queue_age_seconds), reason: job.reason })}</p><Disclosure summary={t('infra.requirements')} variant="quiet"><DataInspector value={job.requirements} /></Disclosure></div>)}</div>
        : !queueError && <p className="muted">{t('infra.noQueue')}</p>}
    </Disclosure>
    <Disclosure summary={t('infra.runners')} variant="card">
      {!loading && !error && !runners.length && <p className="muted">{t('infra.noRunners')}</p>}
      {runners.map(r => <Disclosure key={r.manifest_id} summary={`${r.name} · ${r.version} · ${r.enabled ? t('common.enabled') : t('common.disabled')}`} variant="quiet"><DataInspector value={r.compatibility} /></Disclosure>)}
    </Disclosure>
    <Disclosure summary={t('common.insights')} variant="card"><div className="ops-charts">
      <ChartPanel title={t('infra.byPool')} description={t('infra.byPoolHint')}><BarChart data={workerCounts} unit={t('infra.unitWorkers')} emptyMessage={t('infra.noPoolData')} /></ChartPanel>
      <ChartPanel title={t('infra.slotInventory')} description={t('infra.slotInventoryHint')}><BarChart data={slotInventory} unit={t('infra.unitSlots')} emptyMessage={t('infra.noPoolData')} /></ChartPanel>
    </div></Disclosure>
    <ComputeSetup token={token} open={setupOpen} onClose={() => setSetupOpen(false)} onPermission={setCanAdmin} onRegistered={() => setRetry(v => v + 1)} />
  </div>;
}
