/** Observability: live logs, inference metrics and the run timeline. Pure helpers, no React. */
import { t } from '../i18n/index.ts';

export type LogLevel = 'DEBUG' | 'INFO' | 'WARNING' | 'ERROR' | 'CRITICAL';
export type LogSource = 'http' | 'inference' | 'training' | 'evaluation' | 'jobs' | 'system';

export interface LogEntry {
  seq: number; timestamp: string; level: LogLevel | string; logger: string; source: LogSource | string;
  message: string; fields: Record<string, string | number | boolean | null>; project: string | null;
  request_id: string | null; exception_type?: string;
}
export interface LogPage { results: LogEntry[]; latest_seq: number; capacity: number; sources: string[]; includes_system: boolean }

export interface InferenceStats {
  requests: number; finished: number; running: number; failed: number; cancelled: number; error_rate: number | null;
  latency_p50_s: number | null; latency_p95_s: number | null; tokens_per_second_avg: number | null;
  tokens_per_second_p50: number | null; completion_tokens: number; prompt_tokens: number;
}
export interface InferenceBucket {
  start: string; requests: number; failed: number; latency_p50_s: number | null; latency_p95_s: number | null;
  tokens_per_second_avg: number | null; completion_tokens: number;
}
export interface InferenceModelRow extends InferenceStats { model_version: string | null; label: string; built_version?: import('./model-names.ts').BuiltVersionName | null; runtime: 'local' | 'external' }
export interface InferenceMetrics {
  window: MetricsWindow; bucket_seconds: number; start: string; end: string; summary: InferenceStats;
  series: InferenceBucket[]; by_model: InferenceModelRow[]; truncated: boolean;
}

export interface TimelineItem {
  kind: 'job' | 'training' | 'evaluation' | 'alignment'; id: string; label: string; status: string;
  queued_at: string; started_at: string | null; ended_at: string | null; progress: number | null;
  attempts?: number; href: string | null;
}
export interface Timeline { window: MetricsWindow; start: string; end: string; results: TimelineItem[] }

export type MetricsWindow = '1h' | '24h' | '7d';
export const WINDOWS: { value: MetricsWindow; label: string }[] = [
  { value: '1h', get label() { return t('obs.win.1h'); } }, { value: '24h', get label() { return t('obs.win.24h'); } }, { value: '7d', get label() { return t('obs.win.7d'); } },
];

export const LOG_LEVELS: { value: string; label: string }[] = [
  { value: '', get label() { return t('obs.lvl.all'); } }, { value: 'WARNING,ERROR,CRITICAL', get label() { return t('obs.lvl.warn'); } }, { value: 'ERROR,CRITICAL', get label() { return t('obs.lvl.error'); } },
];
export const SOURCE_LABELS: Record<string, string> = {
  get http() { return t('obs.src.http'); }, get inference() { return t('obs.src.inference'); }, get training() { return t('obs.src.training'); },
  get evaluation() { return t('obs.src.evaluation'); }, get jobs() { return t('obs.src.jobs'); }, get system() { return t('obs.src.system'); },
};

/** How many entries the live view keeps in memory. */
export const LOG_VIEW_LIMIT = 1000;

export function logsPath(after: number, filters: { level?: string; source?: string; query?: string } = {}): string {
  const params = new URLSearchParams({ after: String(Math.max(0, Math.floor(after))) });
  if (filters.level) params.set('level', filters.level);
  if (filters.source) params.set('source', filters.source);
  if (filters.query?.trim()) params.set('q', filters.query.trim());
  return `/api/v1/observability/logs/?${params}`;
}

/** Append new entries after the ones already shown, without duplicates, keeping the newest `limit`. */
export function mergeLogs(current: LogEntry[], incoming: LogEntry[], limit = LOG_VIEW_LIMIT): LogEntry[] {
  const last = current.length ? current[current.length - 1].seq : 0;
  const fresh = incoming.filter(entry => entry.seq > last).sort((a, b) => a.seq - b.seq);
  if (!fresh.length) return current;
  return [...current, ...fresh].slice(-limit);
}

export function levelTone(level: string): 'neutral' | 'caution' | 'error' | 'info' {
  const upper = level.toUpperCase();
  if (upper === 'ERROR' || upper === 'CRITICAL') return 'error';
  if (upper === 'WARNING') return 'caution';
  if (upper === 'DEBUG') return 'neutral';
  return 'info';
}

export function levelCounts(entries: LogEntry[]): { errors: number; warnings: number } {
  let errors = 0, warnings = 0;
  for (const entry of entries) {
    const tone = levelTone(entry.level);
    if (tone === 'error') errors += 1; else if (tone === 'caution') warnings += 1;
  }
  return { errors, warnings };
}

/** `key=value` pairs for display, in the order the server sent them. */
export function fieldPairs(fields: LogEntry['fields']): [string, string][] {
  return Object.entries(fields ?? {}).filter(([, value]) => value !== null && value !== undefined && value !== '')
    .map(([key, value]) => [key, typeof value === 'number' ? formatNumber(value) : String(value)]);
}

export function clockTime(iso: string): string {
  const time = Date.parse(iso);
  if (!Number.isFinite(time)) return '—';
  const date = new Date(time);
  return `${String(date.getHours()).padStart(2, '0')}:${String(date.getMinutes()).padStart(2, '0')}:${String(date.getSeconds()).padStart(2, '0')}`;
}

export function formatNumber(value: number): string {
  if (!Number.isFinite(value)) return '—';
  if (Number.isInteger(value)) return value.toLocaleString('en-US');
  return Math.abs(value) >= 100 ? value.toFixed(0) : Math.abs(value) >= 10 ? value.toFixed(1) : value.toFixed(2);
}

export function formatSeconds(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return '—';
  if (value < 1) return `${Math.round(value * 1000)} ms`;
  if (value < 60) return `${value.toFixed(value < 10 ? 2 : 1)} s`;
  const minutes = Math.floor(value / 60), seconds = Math.round(value % 60);
  if (minutes < 60) return `${minutes}m ${String(seconds).padStart(2, '0')}s`;
  return `${Math.floor(minutes / 60)}h ${String(minutes % 60).padStart(2, '0')}m`;
}

export function formatRate(value: number | null | undefined): string {
  return value === null || value === undefined || !Number.isFinite(value) ? '—' : `${formatNumber(value)} tok/s`;
}

export function formatPercent(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return '—';
  const percent = value * 100;
  return `${percent === 0 || percent >= 10 ? percent.toFixed(0) : percent.toFixed(1)}%`;
}

/** X-axis label for a bucket start: time of day for short windows, day and hour for a week. */
export function bucketLabel(epochMs: number, window: MetricsWindow): string {
  const date = new Date(epochMs);
  const time = `${String(date.getHours()).padStart(2, '0')}:${String(date.getMinutes()).padStart(2, '0')}`;
  if (window !== '7d') return time;
  return `${date.toLocaleDateString('en-US', { weekday: 'short' })} ${time}`;
}

/** Chart points for one numeric bucket field; empty buckets are left out rather than drawn as zero. */
export function seriesPoints(series: InferenceBucket[], key: 'latency_p50_s' | 'latency_p95_s' | 'tokens_per_second_avg' | 'requests' | 'failed'): { x: number; y: number }[] {
  return series.flatMap(bucket => {
    const value = bucket[key];
    const x = Date.parse(bucket.start);
    if (!Number.isFinite(x) || value === null || !Number.isFinite(value)) return [];
    if ((key === 'requests' || key === 'failed') ? false : bucket.requests === 0) return [];
    return [{ x, y: value }];
  });
}

/** Position of a span inside the window as left/width percentages, clamped to the window. */
export function spanGeometry(item: TimelineItem, windowStart: string, windowEnd: string, now = Date.now()): { left: number; width: number; queuedLeft: number; open: boolean } {
  const start = Date.parse(windowStart), end = Date.parse(windowEnd);
  const total = Math.max(1, end - start);
  const queued = Date.parse(item.queued_at);
  const began = item.started_at ? Date.parse(item.started_at) : NaN;
  const finished = item.ended_at ? Date.parse(item.ended_at) : NaN;
  const open = !Number.isFinite(finished);
  const from = Number.isFinite(began) ? began : queued;
  const to = open ? Math.min(now, end) : finished;
  const clamp = (value: number) => Math.min(100, Math.max(0, (value - start) / total * 100));
  const left = clamp(from);
  return { left, width: Math.max(0.6, clamp(Math.max(from, to)) - left), queuedLeft: clamp(Number.isFinite(queued) ? queued : from), open };
}

export function spanDuration(item: TimelineItem, now = Date.now()): string {
  const began = Date.parse(item.started_at ?? '');
  if (!Number.isFinite(began)) return t('obs.waitingStart');
  const finished = item.ended_at ? Date.parse(item.ended_at) : now;
  return formatSeconds(Math.max(0, (finished - began) / 1000));
}

export function queueWait(item: TimelineItem): string | null {
  const queued = Date.parse(item.queued_at), began = Date.parse(item.started_at ?? '');
  if (!Number.isFinite(queued) || !Number.isFinite(began) || began < queued) return null;
  return formatSeconds((began - queued) / 1000);
}

/** Axis ticks (epoch ms) at even fractions of the window. */
export function windowTicks(windowStart: string, windowEnd: string, count = 5): number[] {
  const start = Date.parse(windowStart), end = Date.parse(windowEnd);
  if (!Number.isFinite(start) || !Number.isFinite(end)) return [];
  return Array.from({ length: count }, (_, index) => start + (end - start) * index / (count - 1));
}

export function statusTone(status: string): 'running' | 'success' | 'error' | 'caution' | 'neutral' {
  if (status === 'running') return 'running';
  if (status === 'succeeded' || status === 'completed') return 'success';
  if (status === 'failed' || status === 'interrupted') return 'error';
  if (status === 'cancelled') return 'caution';
  return 'neutral';
}

export function logsAsJson(entries: LogEntry[]): string {
  return JSON.stringify(entries.map(({ seq, timestamp, level, source, logger, message, fields, request_id, exception_type }) =>
    ({ seq, timestamp, level, source, logger, message, fields, request_id, ...(exception_type ? { exception_type } : {}) })), null, 2);
}
