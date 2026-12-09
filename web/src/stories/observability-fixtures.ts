/** Observability data recorded from a real install by scripts/capture_story_fixtures.py: the in-app log buffer, measured
 * inference metrics from five real chat completions, and the run timeline. Times are shifted so the recording ends just
 * before now; the gaps between entries are the real ones. */
import type { InferenceMetrics, LogEntry, Timeline } from '../api/observability';
import { recorded } from './recorded-data.ts';

const catalog = recorded.catalog as Record<string, any>;
const recordedLogs = catalog['/api/v1/observability/logs/'] as { results: LogEntry[]; latest_seq: number; capacity: number; sources: string[]; includes_system: boolean };
const recordedInference = catalog['/api/v1/observability/inference/'] as InferenceMetrics;
const recordedTimeline = catalog['/api/v1/observability/timeline/'] as Timeline;

const minute = 60_000;
const windowMs = (window: string) => window === '1h' ? 60 * minute : window === '7d' ? 7 * 24 * 60 * minute : 24 * 60 * minute;
const recordingEnd = Math.max(...recordedLogs.results.map(entry => Date.parse(entry.timestamp)));
// The recording ends two minutes ago.
const shift = (value: string | null) => value === null ? null : new Date(Date.parse(value) - recordingEnd + Date.now() - 2 * minute).toISOString();
// The trained model's auto-generated name is shown with the name the model list uses.
const displayLabel = (label: string) => label.replace(/^cpu-sft-[0-9a-f-]+ r(\d+)$/, 'Library helper r$1');
const relabel = (fields: LogEntry['fields']) => fields && typeof fields.model === 'string' ? { ...fields, model: displayLabel(fields.model) } : fields;

/** The log buffer keeps every training step; keep every 24th step so the list shows the other sources too. */
const isStep = (entry: LogEntry) => entry.source === 'training' && /^Training step \d+\/\d+$/.test(entry.message);
const keptLogs = recordedLogs.results.filter(entry => !isStep(entry) || Number(entry.fields?.step) % 24 === 0);

export function observabilityLogs(): { results: LogEntry[]; latest_seq: number; capacity: number; sources: string[]; includes_system: boolean } {
  const results = keptLogs.map(entry => ({ ...entry, timestamp: shift(entry.timestamp)!, fields: relabel(entry.fields) }));
  return { ...recordedLogs, results };
}

export function observabilityInference(window: string): InferenceMetrics {
  const span = windowMs(window);
  const buckets = recordedInference.series.length || 24, bucketMs = span / buckets;
  const measured = recordedInference.series.filter(bucket => bucket.requests > 0);
  // Every recorded request falls in the most recent bucket of whichever window is shown.
  const series = Array.from({ length: buckets }, (_, index) => {
    const start = new Date(Date.now() - span + index * bucketMs).toISOString();
    const empty = { start, requests: 0, failed: 0, latency_p50_s: null, latency_p95_s: null, tokens_per_second_avg: null, completion_tokens: 0 };
    return index === buckets - 1 && measured[0] ? { ...measured[0], start } : empty;
  });
  return {
    ...recordedInference, window: window as InferenceMetrics['window'], bucket_seconds: bucketMs / 1000,
    start: new Date(Date.now() - span).toISOString(), end: new Date().toISOString(), series,
    by_model: recordedInference.by_model.map(row => ({ ...row, label: displayLabel(row.label) })),
  };
}

export function observabilityTimeline(window: string): Timeline {
  const span = windowMs(window);
  return {
    window: window as Timeline['window'], start: new Date(Date.now() - span).toISOString(), end: new Date().toISOString(),
    results: recordedTimeline.results.map(item => ({ ...item, queued_at: shift(item.queued_at)!, started_at: shift(item.started_at), ended_at: shift(item.ended_at) })),
  };
}
