import test from 'node:test';
import assert from 'node:assert/strict';
import { blockingCheck, editExamples, mergedLabels, saveExamples, savedExamples } from '../src/api/build-examples.ts';
import { healthFix } from '../src/api/training-dataset.ts';

const uuid = n => `00000000-0000-4000-8000-${String(n).padStart(12, '0')}`;

async function withFetch(reply, run) {
  const original = globalThis.fetch, calls = [];
  globalThis.fetch = async (input, init) => {
    const body = typeof init?.body === 'string' ? JSON.parse(init.body) : null;
    calls.push({ url: String(input), method: init?.method, body });
    return reply(String(input), body, calls);
  };
  try { return [await run(), calls]; } finally { globalThis.fetch = original; }
}

test('joined labels keep their place and appear once', () => {
  assert.deepEqual(mergedLabels(['Billing', 'bugs', 'billing'], { labels: ['Billing'], into: 'billing' }), ['billing', 'bugs']);
  assert.deepEqual(mergedLabels(['bugs'], { labels: ['Billing'], into: 'billing' }), ['bugs']);
});

test('only a blocking problem stops the start', () => {
  assert.equal(blockingCheck(null), null);
  assert.equal(blockingCheck({ checks: [{ code: 'copy', severity: 'warning' }] }), null);
  assert.equal(blockingCheck({ checks: [{ code: 'too_few_rows', severity: 'blocking' }] }).code, 'too_few_rows');
});

test('saved datasets are read page by page, and unfinished ones are left out', async () => {
  const [found, calls] = await withFetch(url => Response.json(url.includes('page=2')
    ? { results: [{ name: 'c', current_revision: 9 }], next: null }
    : { results: [{ name: 'a', current_revision: 7 }, { name: 'b', current_revision: null }], next: 'http://other/api/v1/datasets/?page=2' }), () => savedExamples('key'));
  assert.deepEqual(found, [{ id: 7, name: 'a' }, { id: 9, name: 'c' }]);
  assert.match(calls[1].url, /\/api\/v1\/datasets\/\?page=2$/);
});

test('an edit names the version it starts from', async () => {
  const [, calls] = await withFetch(() => Response.json({}), () => editExamples('key', 'r1', { exclude: [3] }));
  assert.deepEqual(calls[0].body, { dataset_revision: 'r1', exclude: [3] });
});

test('a file with a taken name is saved under a dated name, with every row kept for the build to split', async () => {
  const file = new File(['message,label\nhi,a\n'], 'tickets.csv');
  let artifact;
  const reply = (url, body) => {
    if (url.endsWith('/artifacts/')) { artifact = { ...body, artifact_id: uuid(1), state: 'staging' }; return Response.json(artifact, { status: 201 }); }
    if (url.includes('/artifacts/')) { artifact = { ...artifact, state: 'committed' }; return Response.json(artifact); }
    if (url.endsWith('/datasets/')) return body.name === 'tickets' ? Response.json({ name: ['taken'] }, { status: 400 })
      : Response.json({ dataset_id: uuid(2), name: body.name, description: null, current_revision: null, metadata: {}, created_at: '2026-12-27T00:00:00Z', updated_at: '2026-12-27T00:00:00Z' }, { status: 201 });
    return Response.json({ id: 5, revision_id: uuid(3), dataset: 1, revision_no: 1, schema_version: '1.0', manifest_digest: 'a'.repeat(64), manifest_artifact: 4, recipe_digest: 'b'.repeat(64),
      source_snapshots: [], row_count: 1, state: 'published', published_at: '2026-12-27T00:00:00Z', metadata: {}, created_at: '2026-12-27T00:00:00Z' }, { status: 201 });
  };
  const [id, calls] = await withFetch(reply, () => saveExamples('key', file, { mode: 'prompt_response', prompt_field: 'message', response_field: 'label' }, new Date('2026-12-27T10:20:30Z')));
  assert.equal(id, uuid(3));
  assert.deepEqual(calls.filter(call => call.url.endsWith('/datasets/')).map(call => call.body.name), ['tickets', 'tickets 2026-12-27 10:20:30']);
  assert.equal(calls.filter(call => call.url.endsWith('/upload/')).length, 1);
  const prepare = calls.at(-1).body;
  assert.deepEqual([prepare.validation_percent, prepare.test_percent, prepare.dedup], [0, 0, undefined]);
});

test('rows without a value have a one-click fix', () => {
  assert.equal(healthFix({ fixable: { missing_values: [2, 5] } }, 'missing_values').label, 'Remove 2 rows without a value');
});
