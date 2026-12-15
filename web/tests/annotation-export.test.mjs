import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { setActiveProjectId } from '../src/api/client.ts';
import { downloadAnnotationSnapshot } from '../src/api/resources.ts';

async function fixture(response, run) {
  const original = {
    window: globalThis.window,
    document: globalThis.document,
    fetch: globalThis.fetch,
    create: URL.createObjectURL,
    revoke: URL.revokeObjectURL,
  };
  const calls = [], blobs = [], downloads = [];
  globalThis.window = { location: { origin: 'https://workspace.example' } };
  globalThis.document = { createElement: tag => {
    assert.equal(tag, 'a');
    return { click() { downloads.push(this.download); } };
  } };
  globalThis.fetch = async (path, init) => { calls.push({ path, init }); return response; };
  URL.createObjectURL = blob => { blobs.push(blob); return 'blob:snapshot-export'; };
  URL.revokeObjectURL = () => {};
  try { await run({ calls, blobs, downloads }); }
  finally {
    globalThis.window = original.window;
    globalThis.document = original.document;
    globalThis.fetch = original.fetch;
    URL.createObjectURL = original.create;
    URL.revokeObjectURL = original.revoke;
    setActiveProjectId(null);
  }
}

test('annotation HF datasets action downloads raw HF JSONL bytes', async () => {
  const raw = '{"cycle_approved":1,"id":"p-1","prompt":"Explain — LoRA","chosen":"A","rejected":"B"}\n';
  await fixture(new Response(raw, { headers: { 'Content-Type': 'application/x-ndjson; charset=utf-8' } }), async f => {
    setActiveProjectId('project-1');
    await downloadAnnotationSnapshot({ snapshot_id: 'snapshot-1', cycle_no: 2 }, 'secret', 'hf_jsonl');
    assert.equal(f.calls.length, 1);
    assert.equal(f.calls[0].path, '/api/v1/annotation-snapshots/snapshot-1/export/?export_format=hf_jsonl');
    assert.equal(f.calls[0].init.headers.get('Authorization'), 'Bearer secret');
    assert.equal(f.calls[0].init.headers.get('X-Project-ID'), 'project-1');
    assert.equal(f.calls[0].init.redirect, 'error');
    assert.deepEqual(f.downloads, ['labels-cycle-2-hf_datasets.jsonl']);
    assert.equal(f.blobs.length, 1);
    assert.equal(await f.blobs[0].text(), raw);
  });
});

test('annotation HF export rejects a JSON wrapper instead of saving it as JSONL', async () => {
  const wrapper = JSON.stringify({ format: 'hf_datasets', rows: [], jsonl: '' });
  await fixture(new Response(wrapper, { headers: { 'Content-Type': 'application/json' } }), async f => {
    await assert.rejects(downloadAnnotationSnapshot({ snapshot_id: 'snapshot-1', cycle_no: 2 }, 'secret', 'hf_jsonl'), /JSONL file/);
    assert.equal(f.blobs.length, 0);
    assert.equal(f.downloads.length, 0);
  });
});

test('annotation JSON exports retain their existing endpoints and filenames', async () => {
  for (const format of ['modelanvil', 'label_studio']) {
    await fixture(new Response(JSON.stringify({ format }), { headers: { 'Content-Type': 'application/json' } }), async f => {
      await downloadAnnotationSnapshot({ snapshot_id: 'snapshot-1', cycle_no: 2 }, 'secret', format);
      const query = format === 'modelanvil' ? '' : '?export_format=label_studio';
      assert.equal(f.calls[0].path, `/api/v1/annotation-snapshots/snapshot-1/export/${query}`);
      assert.deepEqual(f.downloads, [`labels-cycle-2${format === 'modelanvil' ? '' : '-label_studio'}.json`]);
      assert.deepEqual(JSON.parse(await f.blobs[0].text()), { format });
    });
  }
});

test('annotation page wires the HF datasets action to the raw JSONL exporter', () => {
  const source = readFileSync(new URL('../src/pages/AnnotationPage.tsx', import.meta.url), 'utf8');
  assert.match(source, /downloadAnnotationSnapshot/);
  assert.match(source, /exportSnapshot\(s, 'hf_jsonl'\)/);
  assert.doesNotMatch(source, /exportSnapshot\(s, 'hf_datasets'\)/);
});
