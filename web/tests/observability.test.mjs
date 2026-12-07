import test from 'node:test';
import assert from 'node:assert/strict';
import {
  fieldPairs, formatPercent, formatRate, formatSeconds, levelCounts, levelTone, logsAsJson, logsPath, mergeLogs,
  queueWait, seriesPoints, spanDuration, spanGeometry, statusTone, windowTicks,
} from '../src/api/observability.ts';

const entry = (seq, extra = {}) => ({ seq, timestamp: '2026-12-07T10:00:00Z', level: 'INFO', logger: 'modelanvil.events.jobs', source: 'jobs', message: `event ${seq}`, fields: {}, project: null, request_id: null, ...extra });

test('logs path carries the cursor and only the filters that are set', () => {
  assert.equal(logsPath(0), '/api/v1/observability/logs/?after=0');
  assert.equal(logsPath(41.7, { level: 'ERROR,CRITICAL', source: 'training', query: '  loss ' }),
    '/api/v1/observability/logs/?after=41&level=ERROR%2CCRITICAL&source=training&q=loss');
});

test('merging appends only newer entries, in order, and keeps the newest within the limit', () => {
  const current = [entry(1), entry(2)];
  assert.equal(mergeLogs(current, [entry(2), entry(1)]), current, 'nothing new keeps the same array');
  assert.deepEqual(mergeLogs(current, [entry(4), entry(3), entry(2)]).map(e => e.seq), [1, 2, 3, 4]);
  assert.deepEqual(mergeLogs(current, [entry(3), entry(4), entry(5)], 3).map(e => e.seq), [3, 4, 5]);
});

test('levels map to tones and are counted', () => {
  assert.equal(levelTone('ERROR'), 'error');
  assert.equal(levelTone('critical'), 'error');
  assert.equal(levelTone('WARNING'), 'caution');
  assert.equal(levelTone('INFO'), 'info');
  assert.deepEqual(levelCounts([entry(1, { level: 'ERROR' }), entry(2, { level: 'WARNING' }), entry(3)]), { errors: 1, warnings: 1 });
});

test('fields drop empty values and format numbers', () => {
  assert.deepEqual(fieldPairs({ step: 1200, loss: 1.23456, note: '', device: null, ok: true }), [['step', '1,200'], ['loss', '1.23'], ['ok', 'true']]);
});

test('durations, rates and percentages read naturally and show a dash when missing', () => {
  assert.equal(formatSeconds(0.0421), '42 ms');
  assert.equal(formatSeconds(3.456), '3.46 s');
  assert.equal(formatSeconds(75), '1m 15s');
  assert.equal(formatSeconds(3 * 3600 + 120), '3h 02m');
  assert.equal(formatSeconds(null), '—');
  assert.equal(formatRate(41.26), '41.3 tok/s');
  assert.equal(formatRate(null), '—');
  assert.equal(formatPercent(0.2), '20%');
  assert.equal(formatPercent(0.0123), '1.2%');
  assert.equal(formatPercent(0), '0%');
  assert.equal(formatPercent(null), '—');
});

test('chart points skip empty buckets instead of drawing them as zero', () => {
  const series = [
    { start: '2026-12-07T10:00:00Z', requests: 0, failed: 0, latency_p50_s: null, latency_p95_s: null, tokens_per_second_avg: null, completion_tokens: 0 },
    { start: '2026-12-07T11:00:00Z', requests: 2, failed: 1, latency_p50_s: 1.5, latency_p95_s: 3, tokens_per_second_avg: 20, completion_tokens: 40 },
  ];
  assert.deepEqual(seriesPoints(series, 'latency_p50_s'), [{ x: Date.parse('2026-12-07T11:00:00Z'), y: 1.5 }]);
  assert.equal(seriesPoints(series, 'requests').length, 2, 'request counts are real zeros');
});

test('timeline spans sit inside the window, show queue wait and stay open while running', () => {
  const start = '2026-12-07T00:00:00Z', end = '2026-12-07T10:00:00Z';
  const done = { kind: 'job', id: 'a', label: 'export', status: 'succeeded', queued_at: '2026-12-07T01:00:00Z', started_at: '2026-12-07T02:00:00Z', ended_at: '2026-12-07T04:00:00Z', progress: 1, href: null };
  const geometry = spanGeometry(done, start, end);
  assert.deepEqual({ ...geometry, left: Math.round(geometry.left), width: Math.round(geometry.width) }, { left: 20, width: 20, queuedLeft: 10, open: false });
  assert.equal(queueWait(done), '1h 00m');
  assert.equal(spanDuration(done), '2h 00m');
  const running = { ...done, status: 'running', ended_at: null, started_at: '2026-12-06T20:00:00Z', queued_at: '2026-12-06T19:00:00Z' };
  const open = spanGeometry(running, start, end, Date.parse('2026-12-07T05:00:00Z'));
  assert.equal(open.open, true);
  assert.equal(open.left, 0, 'clamped to the window start');
  assert.equal(Math.round(open.width), 50);
  const waiting = { ...done, status: 'queued', started_at: null, ended_at: null };
  assert.equal(spanDuration(waiting), 'Waiting to start');
  assert.equal(queueWait(waiting), null);
  assert.deepEqual(windowTicks(start, end, 3), [Date.parse(start), Date.parse('2026-12-07T05:00:00Z'), Date.parse(end)]);
});

test('status tones and exported logs', () => {
  assert.equal(statusTone('running'), 'running');
  assert.equal(statusTone('completed'), 'success');
  assert.equal(statusTone('interrupted'), 'error');
  assert.equal(statusTone('queued'), 'neutral');
  const exported = JSON.parse(logsAsJson([entry(7, { fields: { step: 3 }, project: 'p' })]));
  assert.deepEqual(Object.keys(exported[0]), ['seq', 'timestamp', 'level', 'source', 'logger', 'message', 'fields', 'request_id']);
});
