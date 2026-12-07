import test from 'node:test';
import assert from 'node:assert/strict';
import { busiestGpu, formatBytes, formatPercent, loadSystemSample, pressure } from '../src/api/system-monitor.ts';

const sample = { schema_version: 1, sampled_at: 1, cpu: { percent: 12, logical_cores: 8, load_average: [1, 1, 1] },
  memory: { total_bytes: 16, available_bytes: 8, used_bytes: 8, percent: 50 }, disk: { label: 'Artifact storage', total_bytes: 10, used_bytes: 5, free_bytes: 5, percent: 50 }, gpus: [] };

async function withFetch(handler, run) {
  const original = globalThis.fetch; globalThis.fetch = handler;
  try { return await run(); } finally { globalThis.fetch = original; }
}

test('the monitor reads the host sample without a project header', async () => {
  let headers;
  const value = await withFetch(async (input, init) => { headers = init.headers; assert.equal(String(input), '/api/v1/system/resources/'); return Response.json(sample); },
    () => loadSystemSample('test-key'));
  assert.equal(value.cpu.percent, 12);
  assert.equal(headers.get('X-Project-ID'), null);
});

test('accounts or installations without the monitor hide it instead of erroring', async () => {
  for (const status of [403, 404]) {
    assert.equal(await withFetch(async () => Response.json({ detail: 'no' }, { status }), () => loadSystemSample('test-key')), null);
  }
  await assert.rejects(withFetch(async () => Response.json({ detail: 'down' }, { status: 500 }), () => loadSystemSample('test-key')));
  await assert.rejects(withFetch(async () => Response.json({ schema_version: 2 }), () => loadSystemSample('test-key')), /Unsupported/);
});

test('readings format unknown values honestly and flag memory pressure', () => {
  assert.equal(formatBytes(null), 'unknown');
  assert.equal(formatBytes(1536), '1.5 KB');
  assert.equal(formatBytes(24 * 1024 ** 3), '24 GB');
  assert.equal(formatPercent(null), '–');
  assert.equal(formatPercent(49.6), '50%');
  assert.deepEqual([null, 10, 85, 95].map(pressure), ['unknown', 'normal', 'high', 'critical']);
  const gpus = [{ id: 'cuda:0', memory_percent: 10 }, { id: 'cuda:1', memory_percent: 90 }, { id: 'cuda:2', memory_percent: null }];
  assert.equal(busiestGpu(gpus).id, 'cuda:1');
  assert.equal(busiestGpu([]), null);
});
