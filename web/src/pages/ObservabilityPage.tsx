import { shownModel } from '../api/model-names';
import { useEffect, useMemo, useRef, useState } from 'react';
import { Download, Pause, Play, Trash2 } from 'lucide-react';
import { Badge, Button, RecordTable, SegmentedControl, Select, Stat, StatRow, StatusBadge, Tab, TabList, TextControl, Toolbar } from '../components/ui';
import { ChartPanel, LineChart } from '../components/shared/Charts';
import { EmptyState } from '../components/shared/Feedback';
import { ResourceState } from '../components/shared/ResourceState';
import { apiRequest, errorMessage } from '../api/client';
import {
  LOG_LEVELS, SOURCE_LABELS, WINDOWS, bucketLabel, clockTime, fieldPairs, formatNumber, formatPercent, formatRate, formatSeconds,
  levelCounts, levelTone, logsAsJson, logsPath, mergeLogs, queueWait, seriesPoints, spanDuration, spanGeometry, statusTone, windowTicks,
  type InferenceMetrics, type LogEntry, type LogPage, type MetricsWindow, type Timeline,
} from '../api/observability';
import { t, tp } from '../i18n';
import { tabKeyTarget } from '../components/primitives/keyboard';
import './styles/observability.css';
import { useFunTitle } from '../components/delight/useFun';

type ObservabilityTab = 'logs' | 'inference' | 'timeline';
const tabs: { value: ObservabilityTab; label: string }[] = [
  { value: 'logs', get label() { return t('obs.tab.logs'); } }, { value: 'inference', get label() { return t('obs.tab.inference'); } }, { value: 'timeline', get label() { return t('obs.tab.timeline'); } },
];

function initialTab(): ObservabilityTab {
  const tab = new URLSearchParams(window.location.hash.split('?')[1] ?? '').get('tab');
  return tabs.some(item => item.value === tab) ? tab as ObservabilityTab : 'logs';
}

/** Run `effect` now and every `ms` while the page is visible. */
function usePolling(effect: (signal: AbortSignal) => Promise<void>, ms: number, deps: unknown[], enabled = true) {
  useEffect(() => {
    if (!enabled) return;
    const controller = new AbortController();
    let timer: number | undefined;
    const tick = async () => {
      if (document.visibilityState === 'visible') await effect(controller.signal).catch(() => undefined);
      if (!controller.signal.aborted) timer = window.setTimeout(tick, ms);
    };
    void tick();
    return () => { controller.abort(); window.clearTimeout(timer); };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [...deps, enabled, ms]);
}

export function ObservabilityPage({ token, refreshKey }: { token: string; refreshKey: number }) {
  const [tab, setTab] = useState<ObservabilityTab>(initialTab);
  const tabRefs = useRef<(HTMLButtonElement | null)[]>([]);
  function navigate(next: ObservabilityTab) {
    setTab(next);
    window.history.replaceState(null, '', `#observability?tab=${next}`);
  }
  return <div className="obs-page">
    <TabList label={t('obs.views')}>
      {tabs.map((item, index) => <Tab key={item.value} ref={element => { tabRefs.current[index] = element; }}
        id={`obs-tab-${item.value}`} aria-controls={`obs-panel-${item.value}`} aria-selected={tab === item.value}
        tabIndex={tab === item.value ? 0 : -1} onClick={() => navigate(item.value)}
        onKeyDown={event => {
          const next = tabKeyTarget(event.key, index, tabs.length, getComputedStyle(event.currentTarget).direction === 'rtl');
          if (next !== null) { event.preventDefault(); navigate(tabs[next].value); tabRefs.current[next]?.focus(); }
        }}>{item.label}</Tab>)}
    </TabList>
    <div id={`obs-panel-${tab}`} role="tabpanel" aria-labelledby={`obs-tab-${tab}`}>
      {tab === 'logs' && <LogsPanel token={token} refreshKey={refreshKey} />}
      {tab === 'inference' && <InferencePanel token={token} refreshKey={refreshKey} />}
      {tab === 'timeline' && <TimelinePanel token={token} refreshKey={refreshKey} />}
    </div>
  </div>;
}

function LogsPanel({ token, refreshKey }: { token: string; refreshKey: number }) {
  const funTitle = useFunTitle();
  const [entries, setEntries] = useState<LogEntry[]>([]);
  const [live, setLive] = useState(true);
  const [level, setLevel] = useState('');
  const [source, setSource] = useState('all');
  const [query, setQuery] = useState('');
  const [appliedQuery, setAppliedQuery] = useState('');
  const [error, setError] = useState<string | null>(null);
  const [loaded, setLoaded] = useState(false);
  const [meta, setMeta] = useState<{ capacity: number; includesSystem: boolean }>({ capacity: 0, includesSystem: false });
  const [expanded, setExpanded] = useState<number | null>(null);
  const cursor = useRef(0);
  const list = useRef<HTMLDivElement>(null);
  const pinned = useRef(true);
  const filters = { level, source: source === 'all' ? '' : source, query: appliedQuery };

  useEffect(() => { cursor.current = 0; setEntries([]); setLoaded(false); setExpanded(null); }, [level, source, appliedQuery, token, refreshKey]);
  useEffect(() => { const timer = window.setTimeout(() => setAppliedQuery(query), 300); return () => window.clearTimeout(timer); }, [query]);

  usePolling(async signal => {
    try {
      const page = await apiRequest<LogPage>(logsPath(cursor.current, filters), token, { signal });
      if (signal.aborted) return;
      cursor.current = Math.max(cursor.current, page.latest_seq);
      setEntries(current => mergeLogs(current, page.results));
      setMeta({ capacity: page.capacity, includesSystem: page.includes_system });
      setError(null); setLoaded(true);
    } catch (e) { if (!signal.aborted) { setError(errorMessage(e)); setLoaded(true); } }
  }, 2000, [token, refreshKey, level, source, appliedQuery], live);

  useEffect(() => {
    const element = list.current;
    if (element && pinned.current) element.scrollTop = element.scrollHeight;
  }, [entries]);

  const counts = useMemo(() => levelCounts(entries), [entries]);
  function download() {
    const url = URL.createObjectURL(new Blob([logsAsJson(entries)], { type: 'application/json' }));
    const link = document.createElement('a'); link.href = url; link.download = 'modelanvil-logs.json'; link.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  return <section className="obs-section" aria-labelledby="obs-logs-title">
    <div className="obs-section-head">
      <div><h2 id="obs-logs-title">{t('obs.tab.logs')}</h2><p>{t('obs.logsLead')}</p></div>
      <span className={live ? 'obs-live' : 'obs-live obs-live-paused'} role="status">{live ? t('obs.live') : t('obs.paused')}</span>
    </div>
    <Toolbar label={t('obs.filters')} actions={<>
      <Button type="button" variant="secondary" onClick={() => setLive(value => !value)}>{live ? <Pause size={16} aria-hidden="true" /> : <Play size={16} aria-hidden="true" />}{live ? t('obs.pause') : t('obs.resume')}</Button>
      <Button type="button" variant="quiet" onClick={() => { setEntries([]); setExpanded(null); }} disabled={!entries.length}><Trash2 size={16} aria-hidden="true" />{t('obs.clear')}</Button>
      <Button type="button" variant="quiet" onClick={download} disabled={!entries.length}><Download size={16} aria-hidden="true" />{t('obs.download')}</Button>
    </>}>
      <TextControl className="obs-search" type="search" aria-label={t('obs.search')} placeholder={t('obs.searchPlaceholder')} value={query} onChange={event => setQuery(event.target.value)} />
      <Select aria-label={t('obs.level')} value={level} onChange={event => setLevel(event.target.value)} options={LOG_LEVELS} />
    </Toolbar>
    <SegmentedControl className="obs-sources" label={t('obs.source')} value={source} onChange={setSource}
      options={[{ value: 'all', label: t('obs.allSources') }, ...Object.entries(SOURCE_LABELS).filter(([key]) => key !== 'system' || meta.includesSystem).map(([value, label]) => ({ value, label }))]} />
    <p className="obs-count">{t('obs.shown', { n: entries.length.toLocaleString('en-US') })}{counts.errors ? tp('obs.errors', counts.errors) : ''}{counts.warnings ? tp('obs.warnings', counts.warnings) : ''}{meta.capacity ? t('obs.keeps', { n: meta.capacity.toLocaleString('en-US') }) : ''}</p>
    {error && <ResourceState loading={false} error={error} onRetry={() => { cursor.current = 0; setEntries([]); setLive(true); }} />}
    {!loaded && !error && <p role="status" className="obs-count">{t('obs.connecting')}</p>}
    {loaded && !entries.length && !error ? <EmptyState kind={appliedQuery || level || source !== 'all' ? 'search' : 'logs'} title={appliedQuery || level || source !== 'all' ? t('obs.noMatch') : funTitle(t('obs.nothing'), 'fun.empty.logs')}
      description={t('obs.nothingHint')} /> : null}
    {entries.length > 0 && <div className="obs-log" ref={list} tabIndex={0} role="log" aria-label={t('obs.entries')} aria-live="off"
      onScroll={event => { const el = event.currentTarget; pinned.current = el.scrollHeight - el.scrollTop - el.clientHeight < 24; }}>
      {entries.map(entry => {
        const tone = levelTone(entry.level);
        const open = expanded === entry.seq;
        return <div key={entry.seq} className={`obs-log-row obs-tone-${tone}`} data-open={open || undefined}>
          <button type="button" className="obs-log-line" aria-expanded={open} onClick={() => setExpanded(open ? null : entry.seq)}>
            <time dateTime={entry.timestamp}>{clockTime(entry.timestamp)}</time>
            <span className="obs-level">{entry.level}</span>
            <span className="obs-source">{SOURCE_LABELS[entry.source] ?? entry.source}</span>
            <span className="obs-message" dir="auto">{entry.message}</span>
            <span className="obs-fields">{fieldPairs(entry.fields).slice(0, 5).map(([key, value]) => <span key={key}><i>{key}</i>={value}</span>)}</span>
          </button>
          {open && <dl className="obs-log-detail">
            {fieldPairs(entry.fields).map(([key, value]) => <div key={key}><dt>{key}</dt><dd>{value}</dd></div>)}
            <div><dt>logger</dt><dd>{entry.logger}</dd></div>
            {entry.request_id && <div><dt>{t('obs.requestId')}</dt><dd>{entry.request_id}</dd></div>}
            {entry.exception_type && <div><dt>{t('obs.exception')}</dt><dd>{entry.exception_type}</dd></div>}
            <div><dt>{t('obs.recorded')}</dt><dd>{new Date(entry.timestamp).toLocaleString()}</dd></div>
          </dl>}
        </div>;
      })}
    </div>}
  </section>;
}

function WindowPicker({ value, onChange }: { value: MetricsWindow; onChange(value: MetricsWindow): void }) {
  return <SegmentedControl label={t('obs.window')} value={value} onChange={onChange} options={WINDOWS} />;
}

function InferencePanel({ token, refreshKey }: { token: string; refreshKey: number }) {
  const [window_, setWindow] = useState<MetricsWindow>('24h');
  const [data, setData] = useState<InferenceMetrics | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [retry, setRetry] = useState(0);
  usePolling(async signal => {
    try {
      const next = await apiRequest<InferenceMetrics>(`/api/v1/observability/inference/?window=${window_}`, token, { signal });
      if (!signal.aborted) { setData(next); setError(null); }
    } catch (e) { if (!signal.aborted) setError(errorMessage(e)); }
  }, 15000, [token, refreshKey, window_, retry]);
  const current = data?.window === window_ ? data : null;
  const s = current?.summary;
  const formatX = (value: number) => bucketLabel(value, window_);
  return <section className="obs-section" aria-labelledby="obs-inference-title">
    <div className="obs-section-head">
      <div><h2 id="obs-inference-title">{t('obs.tab.inference')}</h2><p>{t('obs.inferenceLead')}</p></div>
      <WindowPicker value={window_} onChange={setWindow} />
    </div>
    <ResourceState loading={!current && !error} error={error} onRetry={() => setRetry(value => value + 1)} />
    {s && <>
      <StatRow className="obs-stats">
        <Stat label={t('obs.requests')} value={formatNumber(s.requests)} hint={s.running ? t('obs.runningNow', { n: String(s.running) }) : t('obs.finished', { n: formatNumber(s.finished) })} />
        <Stat label={t('obs.errorRate')} value={formatPercent(s.error_rate)} hint={t('obs.failedStopped', { failed: String(s.failed), stopped: String(s.cancelled) })} tone={s.error_rate && s.error_rate >= 0.05 ? 'error' : s.failed ? 'caution' : undefined} />
        <Stat label={t('obs.latencyP50')} value={formatSeconds(s.latency_p50_s)} hint={`p95 ${formatSeconds(s.latency_p95_s)}`} />
        <Stat label={t('obs.throughput')} value={formatRate(s.tokens_per_second_avg)} hint={t('obs.median', { value: formatRate(s.tokens_per_second_p50) })} />
        <Stat label={t('obs.tokensGenerated')} value={formatNumber(s.completion_tokens)} hint={t('obs.promptTokens', { n: formatNumber(s.prompt_tokens) })} />
      </StatRow>
      {current.truncated && <p className="obs-count">{t('obs.truncated')}</p>}
      <div className="obs-charts">
        <ChartPanel title={t('obs.latency')} description={t('obs.latencyHint')} bordered>
          <LineChart xLabel={t('obs.time')} yLabel={t('obs.seconds')} formatX={formatX} emptyMessage={t('obs.noCompleted')}
            series={[{ name: 'p50', points: seriesPoints(current.series, 'latency_p50_s') }, { name: 'p95', points: seriesPoints(current.series, 'latency_p95_s') }]} />
        </ChartPanel>
        <ChartPanel title={t('obs.throughput')} description={t('obs.throughputHint')} bordered>
          <LineChart xLabel={t('obs.time')} yLabel={t('obs.tps')} formatX={formatX} emptyMessage={t('obs.noCompleted')}
            series={[{ name: t('obs.tps'), points: seriesPoints(current.series, 'tokens_per_second_avg') }]} />
        </ChartPanel>
        <ChartPanel title={t('obs.reqErrors')} description={t('obs.perBucket', { size: formatSeconds(current.bucket_seconds) })} bordered>
          <LineChart xLabel={t('obs.time')} yLabel={t('obs.requests')} formatX={formatX} emptyMessage={t('obs.noRequests')}
            series={s.requests ? [{ name: t('obs.requests'), points: seriesPoints(current.series, 'requests') }, { name: t('obs.failed'), points: seriesPoints(current.series, 'failed') }] : []} />
        </ChartPanel>
      </div>
      <h3 className="obs-subhead">{t('obs.byModel')}</h3>
      {current.by_model.length ? <div className="table-scroll" tabIndex={0}><RecordTable>
        <thead><tr><th>{t('obs.model')}</th><th>{t('obs.runtime')}</th><th>{t('obs.requests')}</th><th>{t('obs.errorRate')}</th><th>{t('obs.latencyP50')}</th><th>{t('obs.latencyP95')}</th><th>{t('obs.throughput')}</th><th>{t('obs.tokens')}</th></tr></thead>
        <tbody>{current.by_model.map(row => <tr key={`${row.model_version}-${row.runtime}`}>
          <td>{row.built_version ? shownModel(row) : row.label}</td><td><Badge tone={row.runtime === 'local' ? 'info' : 'neutral'}>{row.runtime === 'local' ? t('obs.local') : t('obs.external')}</Badge></td>
          <td>{formatNumber(row.requests)}</td><td>{formatPercent(row.error_rate)}</td><td>{formatSeconds(row.latency_p50_s)}</td>
          <td>{formatSeconds(row.latency_p95_s)}</td><td>{formatRate(row.tokens_per_second_avg)}</td><td>{formatNumber(row.completion_tokens)}</td>
        </tr>)}</tbody>
      </RecordTable></div> : <EmptyState kind="chat" title={t('obs.noChat')} description={t('obs.noChatHint')} />}
    </>}
  </section>;
}

function TimelinePanel({ token, refreshKey }: { token: string; refreshKey: number }) {
  const [window_, setWindow] = useState<MetricsWindow>('24h');
  const [data, setData] = useState<Timeline | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [retry, setRetry] = useState(0);
  const [now, setNow] = useState(Date.now());
  usePolling(async signal => {
    try {
      const next = await apiRequest<Timeline>(`/api/v1/observability/timeline/?window=${window_}`, token, { signal });
      if (!signal.aborted) { setData(next); setError(null); setNow(Date.now()); }
    } catch (e) { if (!signal.aborted) setError(errorMessage(e)); }
  }, 10000, [token, refreshKey, window_, retry]);
  const current = data?.window === window_ ? data : null;
  const ticks = current ? windowTicks(current.start, current.end) : [];
  const running = current?.results.filter(item => item.status === 'running').length ?? 0;
  const failed = current?.results.filter(item => statusTone(item.status) === 'error').length ?? 0;
  return <section className="obs-section" aria-labelledby="obs-timeline-title">
    <div className="obs-section-head">
      <div><h2 id="obs-timeline-title">{t('obs.tab.timeline')}</h2><p>{t('obs.timelineLead')}</p></div>
      <WindowPicker value={window_} onChange={setWindow} />
    </div>
    <ResourceState loading={!current && !error} error={error} onRetry={() => setRetry(value => value + 1)} />
    {current && (current.results.length ? <>
      <p className="obs-count">{t('obs.timelineCount', { total: String(current.results.length), running: String(running), failed: String(failed) })}</p>
      <div className="obs-gantt" role="table" aria-label={t('obs.overTime')}>
        <div className="obs-gantt-row obs-gantt-axis" role="row">
          <span role="columnheader">{t('obs.jobOrRun')}</span>
          <div className="obs-gantt-track" role="columnheader" aria-label={t('obs.time')}>{ticks.map((tick, index) => <span key={tick} style={{ left: `${index / (ticks.length - 1) * 100}%` }}>{bucketLabel(tick, window_)}</span>)}</div>
          <span role="columnheader">{t('obs.duration')}</span>
        </div>
        {current.results.map(item => {
          const geometry = spanGeometry(item, current.start, current.end, now);
          const tone = statusTone(item.status);
          const wait = queueWait(item);
          return <div className="obs-gantt-row" role="row" key={`${item.kind}-${item.id}`}>
            <div className="obs-gantt-label" role="cell">
              {item.href ? <a href={item.href}>{item.label}</a> : <span>{item.label}</span>}
              <StatusBadge status={item.status} />
            </div>
            <div className="obs-gantt-track" role="cell" aria-label={`${item.label}: ${item.status}, ${spanDuration(item, now)}${wait ? `, ${t('obs.waited', { time: wait })}` : ''}`}>
              {geometry.queuedLeft < geometry.left && <span className="obs-gantt-wait" style={{ left: `${geometry.queuedLeft}%`, width: `${geometry.left - geometry.queuedLeft}%` }} />}
              <span className={`obs-gantt-bar obs-bar-${tone}`} data-open={geometry.open || undefined} style={{ left: `${geometry.left}%`, width: `${geometry.width}%` }}
                title={`${item.label} · ${item.status} · ${spanDuration(item, now)}`}>
                {item.progress !== null && item.status === 'running' && <i style={{ left: `${Math.round(item.progress * 100)}%` }} />}
              </span>
            </div>
            <div className="obs-gantt-duration" role="cell">{spanDuration(item, now)}{wait && <small>{t('obs.waited', { time: wait })}</small>}{item.progress !== null && item.status === 'running' && <small>{t('obs.pctDone', { n: String(Math.round(item.progress * 100)) })}</small>}</div>
          </div>;
        })}
      </div>
    </> : <EmptyState kind="jobs" title={t('obs.noJobs')} description={t('obs.noJobsHint')} />)}
  </section>;
}
