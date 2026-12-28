import { Button, Disclosure, Field, KeyValueList, LinkButton, RecordTable, Section, Select, StatusBadge, TextControl, Toolbar, When } from '../components/ui';
import { EmptyState } from '../components/shared/Feedback';
import { Identifier } from '../components/shared/Identifier';
import { InspectorPanel } from '../components/shared/InspectorPanel';
import { useDraft } from '../components/shared/Draft';
import { auditResourceHash } from '../api/resource-routes';
import { DataInspector } from '../components/shared/DataInspector';
import { useEffect, useRef, useState } from 'react';
import { apiPage, apiRequest, errorMessage, nextPagePath } from '../api/client';
import { ResourceState } from '../components/shared/ResourceState';
import { statusLabel } from '../api/status';
import { describeActor, type AuditEvent } from '../api/audit';
import { ChartPanel, ChartEmpty, BarChart, SegmentBar, EventTimeline } from '../components/shared/Charts';
import { t } from '../i18n';
import './styles/operations.css';

type Event = AuditEvent;
const endpoint = '/api/v1/audit/';

function ActorCell({ event }: { event: Event }) {
  const { who, how } = describeActor(event.actor);
  return <span className="ops-actor"><bdi>{who}</bdi>{how && <small>{how}</small>}</span>;
}

export function AuditPage({ token, refreshKey }: { token: string; refreshKey: number }) {
  const [events, setEvents] = useState<Event[]>([]);
  const [next, setNext] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const filterDraft = useDraft('audit-filters', { query: '', resultFilter: 'all', actor: '', action: '', resourceType: '', resourceId: '', project: '', dateFrom: '', dateTo: '', scope: 'project', appliedQuery: '?scope=project', selectedId: '' });
  const [actor, setActor] = filterDraft.field('actor'), [action, setAction] = filterDraft.field('action');
  const [resourceType, setResourceType] = filterDraft.field('resourceType'), [resourceId, setResourceId] = filterDraft.field('resourceId');
  const [project, setProject] = filterDraft.field('project'), [dateFrom, setDateFrom] = filterDraft.field('dateFrom'), [dateTo, setDateTo] = filterDraft.field('dateTo');
  const [scope, setScope] = filterDraft.field('scope'), [appliedQuery, setAppliedQuery] = filterDraft.field('appliedQuery');
  const [selectedId, setSelectedId] = filterDraft.field('selectedId');
  const [resourceState, setResourceState] = useState<{ state: string; reason: string } | null>(null);
  const [exportBusy, setExportBusy] = useState(false), [exportNotice, setExportNotice] = useState('');
  const exportRequest = useRef<AbortController | null>(null);
  const [query, setQuery] = filterDraft.field('query');
  const [selected, setSelected] = useState<Event | null>(null);
  const [retry, setRetry] = useState(0);
  const [resultFilter, setResultFilter] = filterDraft.field('resultFilter');
  useEffect(() => {
    const c = new AbortController(); setLoading(true); setError(null); setEvents([]); setNext(null); setSelected(null);
    apiPage<Event>(endpoint + appliedQuery, token, c.signal).then(p => { if (!c.signal.aborted) { setEvents(p.results); setNext(p.next || null); } }).catch(e => { if (!c.signal.aborted) setError(errorMessage(e)); }).finally(() => { if (!c.signal.aborted) setLoading(false); });
    return () => { c.abort(); exportRequest.current?.abort(); };
  }, [token, refreshKey, retry, appliedQuery]);
  async function more() {
    if (!next) return; setLoading(true); setError(null);
    try { const p = await apiPage<Event>(nextPagePath(next, endpoint + appliedQuery), token); setEvents(current => [...current, ...p.results.filter(e => !current.some(x => x.event_id === e.event_id))]); setNext(p.next || null); }
    catch(e) { setError(errorMessage(e)); } finally { setLoading(false); }
  }
  const days = events.reduce<Record<string, number>>((counts, e) => {
    if (Number.isFinite(Date.parse(e.created_at))) {
      const day = new Date(e.created_at).toISOString().slice(0, 10);
      counts[day] = (counts[day] || 0) + 1;
    }
    return counts;
  }, {});
  const outcomes = [...new Set(events.map(e => e.result))].map(label => ({ label: label || t('common.notReported'), value: events.filter(e => e.result === label).length }));
  const related = selected ? events.filter(e => e.resource_type === selected.resource_type && e.resource_id === selected.resource_id).sort((a, b) => Date.parse(a.created_at) - Date.parse(b.created_at)) : [];
  useEffect(() => {
    const c = new AbortController(); setResourceState(null);
    if (selectedId) Promise.all([apiRequest<Event>(`${endpoint}${selectedId}/${appliedQuery}`, token, { signal: c.signal }), apiRequest<{ state: string; reason: string }>(`${endpoint}${selectedId}/resource-state/${appliedQuery}`, token, { signal: c.signal })])
      .then(([event, state]) => { if (!c.signal.aborted) { setSelected(event); setResourceState(state); } }).catch(e => { if (!c.signal.aborted) setError(errorMessage(e)); });
    return () => c.abort();
  }, [selectedId, appliedQuery, token, refreshKey, retry]);
  function applyFilters(event: React.FormEvent) {
    event.preventDefault(); const params = new URLSearchParams({ scope });
    for (const [key, value] of [['q', query], ['actor', actor], ['action', action], ['resource_type', resourceType], ['resource', resourceId], ['project', project], ['date_from', dateFrom], ['date_to', dateTo]]) if (value) params.set(key, value);
    if (resultFilter !== 'all') params.set('outcome', resultFilter);
    setSelectedId(''); setSelected(null); setAppliedQuery('?' + params.toString());
    window.history.replaceState(null, '', '#audit?' + params.toString());
  }
  async function exportEvents() {
    const c = new AbortController(); exportRequest.current = c; setExportBusy(true); setExportNotice('');
    const rows: Event[] = []; let cursor: string | null = null, metadata: Record<string, unknown> = {};
    try {
      do {
        const response: { results: Event[]; next_cursor: string | null; metadata: Record<string, unknown> } = await apiRequest(`${endpoint}export/${cursor ? '?cursor='+encodeURIComponent(cursor) : appliedQuery}`, token, { signal: c.signal });
        if (c.signal.aborted) return;
        rows.push(...response.results); metadata = response.metadata; cursor = response.next_cursor;
        setExportNotice(t('audit.exporting', { done: String(rows.length), total: String(metadata.total_count) }));
      } while (cursor);
      const url = URL.createObjectURL(new Blob([JSON.stringify({ metadata, events: rows }, null, 2)], { type: 'application/json' }));
      const link = document.createElement('a'); link.href = url; link.download = `modelanvil-audit-${metadata.complete ? 'complete' : 'PARTIAL'}.json`; link.click(); setTimeout(() => URL.revokeObjectURL(url), 1000);
      setExportNotice(t('audit.exported', { kind: metadata.complete ? t('ledger.complete') : t('ledger.partial'), n: String(rows.length) }));
    } catch (e) { if (!c.signal.aborted) setError(errorMessage(e)); } finally { setExportBusy(false); }
  }
  const resourceHref = selected ? auditResourceHash(selected.resource_type, selected.resource_id || '') : null;

  return <div className="ops-page">
    <Section title={t('audit.events')} description={t('audit.eventsHint')} actions={<Button type="button" disabled={loading || exportBusy || !!error} onClick={() => void exportEvents()}>{t('audit.export')}</Button>}>
      <form onSubmit={applyFilters} data-ui="form">
        <Toolbar label={t('audit.filters')} actions={<Button type="submit" disabled={exportBusy}>{t('audit.apply')}</Button>}>
          <Field aria-label={t('audit.search')} placeholder={t('audit.searchPlaceholder')} value={query} onChange={e => setQuery(e.target.value)} />
          <Select aria-label={t('audit.filterOutcome')} value={resultFilter} onChange={e => setResultFilter(e.target.value)}>
            <option value="all">{t('audit.allOutcomes')}</option>{['ok', 'denied', 'error'].map(r => <option key={r} value={r}>{statusLabel(r)}</option>)}
          </Select>
        </Toolbar>
        <Disclosure summary={t('audit.moreFilters')} variant="quiet">
          <div data-ui="field-grid">
            <Select label={t('audit.scope')} value={scope} onChange={e => setScope(e.target.value)} options={[{ value: 'project', label: t('audit.scopeProject') }, { value: 'tenant', label: t('budget.scopeTenant') }]} />
            <TextControl label={t('ledger.actorId')} value={actor} onChange={e => setActor(e.target.value)} />
            <TextControl label={t('audit.exactAction')} value={action} onChange={e => setAction(e.target.value)} />
            <TextControl label={t('audit.resourceType')} value={resourceType} onChange={e => setResourceType(e.target.value)} />
            <TextControl label={t('audit.exactResource')} value={resourceId} onChange={e => setResourceId(e.target.value)} />
            <TextControl label={t('ledger.projectId')} value={project} onChange={e => setProject(e.target.value)} />
            <TextControl label={t('budget.from')} type="date" value={dateFrom} onChange={e => setDateFrom(e.target.value)} />
            <TextControl label={t('budget.through')} type="date" value={dateTo} onChange={e => setDateTo(e.target.value)} />
          </div>
        </Disclosure>
      </form>
      {exportNotice && <p role="status">{exportNotice}</p>}
      <ResourceState loading={loading && !events.length} error={error} onRetry={() => setRetry(v => v + 1)} />
      <div data-ui="split" data-open={selected ? '' : undefined}>
        <div className="ops-main">
          {!loading && !error && <p className="ops-count">{t('audit.loaded', { n: String(events.length) })}{next ? t('audit.moreAvailable') : ''}</p>}
          {!loading && !error && !events.length && <EmptyState kind="audit" title={t('audit.empty')} description={t('audit.emptyHint')} />}
          {!!events.length && <div className="table-scroll" tabIndex={0}><RecordTable density="compact">
            <thead><tr><th>{t('audit.col.time')}</th><th>{t('audit.col.action')}</th><th>{t('audit.col.resource')}</th><th>{t('audit.col.actor')}</th><th>{t('audit.col.outcome')}</th></tr></thead>
            <tbody>{events.map(e => <tr key={e.event_id} aria-selected={selected?.event_id === e.event_id || undefined}>
              <td><When value={e.created_at} /></td>
              <td><Button type="button" variant="quiet" size="sm" onClick={() => { setSelected(e); setSelectedId(e.event_id); }}>{e.action}</Button></td>
              <td>{e.resource_type}</td>
              <td><ActorCell event={e} /></td>
              <td><StatusBadge status={e.result} label={e.result ? statusLabel(e.result) : t('common.notReported')} /></td>
            </tr>)}</tbody>
          </RecordTable></div>}
          {next && <Button type="button" disabled={loading} onClick={() => void more()}>{t('audit.loadMore')}</Button>}
        </div>
        {selected && <InspectorPanel key={selected.event_id} eyebrow={t('audit.event')} title={selected.action} closeLabel={t('audit.closeEvent')} onClose={() => { setSelected(null); setSelectedId(''); }}>
          <div data-ui="actions"><StatusBadge status={selected.result} label={selected.result ? statusLabel(selected.result) : t('common.notReported')} /></div>
          <KeyValueList items={[
            { label: t('audit.col.time'), value: new Date(selected.created_at).toLocaleString() },
            { label: t('audit.col.actor'), value: <><ActorCell event={selected} />{selected.actor_id && <Identifier value={selected.actor_id} label={t('ledger.actorId')} display="code" />}</> },
            ...(selected.actor?.person?.email ? [{ label: t('audit.actor.email'), value: <bdi>{selected.actor.person.email}</bdi> }] : []),
            { label: t('audit.col.resource'), value: <>{selected.resource_type}{selected.resource_id && <> <Identifier value={selected.resource_id} label={t('audit.resourceId')} display="code" /></>}</> },
            { label: t('audit.eventId'), value: <Identifier value={selected.event_id} label={t('audit.auditEventId')} display="code" /> },
          ]} />
          {resourceHref ? <div data-ui="actions"><LinkButton href={resourceHref}>{t('audit.openResource')}</LinkButton></div> : <p className="muted">{t('audit.noDetail')}</p>}
          {resourceState && <p role="status">{statusLabel(resourceState.state)}: {resourceState.reason}</p>}
          <h3>{t('audit.activity')}</h3>
          <EventTimeline events={related.map(e => ({ label: e.action, detail: `${new Date(e.created_at).toLocaleString()} · ${describeActor(e.actor).who}`, status: e.result }))} />
          <Disclosure summary={t('audit.inputSnapshot')} variant="quiet" open><DataInspector value={selected.input_snapshot} /></Disclosure>
          <Disclosure summary={t('audit.exactRecord')} variant="quiet"><DataInspector value={selected} /></Disclosure>
        </InspectorPanel>}
      </div>
    </Section>
    <Disclosure summary={t('audit.overview')} variant="card"><div className="ops-charts">
      <ChartPanel title={t('audit.volume')} description={t('audit.volumeHint', { n: String(events.length) })}><BarChart data={Object.entries(days).sort(([a], [b]) => a.localeCompare(b)).map(([label, value]) => ({ label, value, color: 0 }))} unit={t('audit.unitLoaded')} emptyMessage={t('audit.volumeEmpty')} /></ChartPanel>
      <ChartPanel title={t('audit.outcomes')} description={t('audit.outcomesHint')}>{events.length ? <SegmentBar data={outcomes} unit={t('audit.unitEvents')} /> : <ChartEmpty message={t('audit.outcomesEmpty')} />}</ChartPanel>
    </div></Disclosure>
  </div>;
}
