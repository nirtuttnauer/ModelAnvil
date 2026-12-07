/** Synthetic observability data for the Storybook demo workspace. Times are relative to now so charts and the timeline stay populated. */
import type { InferenceMetrics, LogEntry, Timeline, TimelineItem } from '../api/observability';

const minute = 60_000;
const iso = (offsetMs: number) => new Date(Date.now() - offsetMs).toISOString();

const logSeed: [number, LogEntry['level'], LogEntry['source'], string, string, LogEntry['fields']][] = [
  [42, 'INFO', 'http', 'modelanvil.http', 'Request finished', { method: 'GET', path: '/api/v1/models/', status: 200, duration_ms: 18 }],
  [40, 'INFO', 'inference', 'modelanvil.inference', 'Chat completion started', { model: 'Anvil Assistant r8', runtime: 'local', max_tokens: 512 }],
  [39, 'INFO', 'inference', 'modelanvil.inference', 'Chat completion finished', { model: 'Anvil Assistant r8', tokens: 214, tokens_per_second: 38.6, latency_s: 5.5 }],
  [35, 'INFO', 'training', 'modelanvil.training', 'Training run queued', { run: 'support-sft-04', steps: 600, device: 'cuda:0' }],
  [33, 'INFO', 'jobs', 'modelanvil.jobs', 'Worker claimed job', { job: 'train-support-sft-04', worker: 'gpu-box-1', attempt: 1 }],
  [31, 'INFO', 'training', 'modelanvil.training', 'Checkpoint saved', { run: 'support-sft-04', step: 200, train_loss: 1.284, val_loss: 1.402 }],
  [27, 'WARNING', 'training', 'modelanvil.training', 'Gradient norm clipped', { run: 'support-sft-04', step: 260, grad_norm: 4.91, max_norm: 1.0 }],
  [24, 'INFO', 'evaluation', 'modelanvil.evaluation', 'Evaluation started', { run: 'heldout-eval-12', cases: 240, metric: 'exact_match' }],
  [21, 'INFO', 'http', 'modelanvil.http', 'Request finished', { method: 'POST', path: '/api/v1/chat/completions/', status: 200, duration_ms: 4120 }],
  [18, 'ERROR', 'inference', 'modelanvil.inference', 'External provider timed out', { model: 'gpt-proxy', runtime: 'external', timeout_s: 30 }],
  [15, 'INFO', 'training', 'modelanvil.training', 'Checkpoint saved', { run: 'support-sft-04', step: 400, train_loss: 0.962, val_loss: 1.117 }],
  [11, 'INFO', 'evaluation', 'modelanvil.evaluation', 'Evaluation finished', { run: 'heldout-eval-12', exact_match: 0.81, baseline: 0.74 }],
  [8, 'WARNING', 'http', 'modelanvil.http', 'Slow request', { method: 'GET', path: '/api/v1/dataset-revisions/', status: 200, duration_ms: 1840 }],
  [5, 'INFO', 'inference', 'modelanvil.inference', 'Chat completion finished', { model: 'Anvil Verifier r2', tokens: 96, tokens_per_second: 52.1, latency_s: 1.8 }],
  [2, 'INFO', 'jobs', 'modelanvil.jobs', 'Job heartbeat', { job: 'train-support-sft-04', progress: 0.72 }],
];

export function observabilityLogs(): { results: LogEntry[]; latest_seq: number; capacity: number; sources: string[]; includes_system: boolean } {
  const results = logSeed.map(([ago, level, source, logger, message, fields], index) => ({
    seq: index + 1, timestamp: iso(ago * minute), level, source, logger, message, fields, project: '1', request_id: source === 'http' ? `req-${4100 + index}` : null,
    ...(level === 'ERROR' ? { exception_type: 'TimeoutError' } : {}),
  }));
  return { results, latest_seq: results.length, capacity: 2000, sources: ['http', 'inference', 'training', 'evaluation', 'jobs', 'system'], includes_system: true };
}

const wave = (index: number, base: number, swing: number) => +(base + Math.sin(index / 2.3) * swing + ((index * 7) % 5) * swing / 10).toFixed(2);

export function observabilityInference(window: string): InferenceMetrics {
  const span = window === '1h' ? 60 * minute : window === '7d' ? 7 * 24 * 60 * minute : 24 * 60 * minute;
  const buckets = 24, bucketMs = span / buckets;
  const series = Array.from({ length: buckets }, (_, index) => {
    const requests = Math.max(0, Math.round(wave(index, 14, 8)));
    return { start: iso(span - index * bucketMs), requests, failed: index % 7 === 3 ? 2 : index % 5 === 1 ? 1 : 0,
      latency_p50_s: requests ? wave(index, 2.4, 0.6) : null, latency_p95_s: requests ? wave(index, 5.8, 1.4) : null,
      tokens_per_second_avg: requests ? wave(index, 41, 6) : null, completion_tokens: requests * 180 };
  });
  const requests = series.reduce((sum, item) => sum + item.requests, 0);
  const failed = series.reduce((sum, item) => sum + item.failed, 0);
  const stats = (share: number, tps: number, p50: number, p95: number) => ({
    requests: Math.round(requests * share), finished: Math.round((requests - failed) * share), running: 0, failed: Math.round(failed * share), cancelled: 0,
    error_rate: failed / requests, latency_p50_s: p50, latency_p95_s: p95, tokens_per_second_avg: tps, tokens_per_second_p50: tps - 2,
    completion_tokens: Math.round(requests * share * 180), prompt_tokens: Math.round(requests * share * 420),
  });
  return {
    window: window as InferenceMetrics['window'], bucket_seconds: bucketMs / 1000, start: iso(span), end: iso(0), truncated: false, series,
    summary: { ...stats(1, 41.8, 2.4, 6.1), running: 1, cancelled: 2 },
    by_model: [
      { ...stats(0.62, 38.6, 2.9, 6.4), model_version: 'mv-1', label: 'Anvil Assistant r8', runtime: 'local' },
      { ...stats(0.26, 52.1, 1.6, 3.2), model_version: 'mv-2', label: 'Anvil Verifier r2', runtime: 'local' },
      { ...stats(0.12, 61.0, 3.8, 9.7), model_version: null, label: 'gpt-proxy', runtime: 'external' },
    ],
  };
}

export function observabilityTimeline(window: string): Timeline {
  const span = window === '1h' ? 60 * minute : window === '7d' ? 7 * 24 * 60 * minute : 24 * 60 * minute;
  const at = (fraction: number | null) => fraction === null ? null : iso(span * (1 - fraction));
  const item = (kind: TimelineItem['kind'], id: string, label: string, status: string, queued: number, started: number | null, ended: number | null, progress: number | null = null): TimelineItem =>
    ({ kind, id, label, status, queued_at: at(queued)!, started_at: at(started), ended_at: at(ended), progress, href: null });
  return {
    window: window as Timeline['window'], start: iso(span), end: iso(0), results: [
      item('training', 't1', 'support-sft-03', 'completed', 0.04, 0.07, 0.29),
      item('evaluation', 'e1', 'heldout-eval-11', 'completed', 0.3, 0.31, 0.38),
      item('job', 'j1', 'Prepare dataset · Support FAQ v3', 'completed', 0.41, 0.42, 0.45),
      item('training', 't2', 'tiny-dpo-01', 'failed', 0.47, 0.52, 0.6),
      item('evaluation', 'e2', 'heldout-eval-12', 'completed', 0.63, 0.64, 0.74),
      item('training', 't3', 'support-sft-04', 'running', 0.7, 0.76, null, 0.72),
      item('job', 'j2', 'Export GGUF · Anvil Assistant r8', 'queued', 0.93, null, null),
    ],
  };
}
