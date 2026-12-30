import test from 'node:test';
import assert from 'node:assert/strict';
import { apiRequest, onFault } from '../src/api/client.ts';
import { askOnce, streamCompletion } from '../src/api/inference.ts';
import { formatDiskBytes } from '../src/api/system-monitor.ts';
import { setLocale, t } from '../src/i18n/index.ts';
import { modelFilesNotice, nextFilesPoll } from '../src/components/shell/modelFilesStatus.ts';

const quiet = { connected: true, can_move: true, ready: null, operation: null, outcome: null };

test('a missing drive is said first, then how a move ended, then a copy that waits', () => {
  const everything = { ...quiet, connected: false, ready: { folder: '/x', bytes: 1 }, outcome: { result: 'failed', reason: 'x' } };
  assert.equal(modelFilesNotice(null), 'none');
  assert.equal(modelFilesNotice(quiet), 'none');
  assert.equal(modelFilesNotice(everything), 'away');
  assert.equal(modelFilesNotice({ ...everything, connected: true }), 'failed');
  assert.equal(modelFilesNotice({ ...everything, connected: true, outcome: null }), 'ready');
  assert.equal(modelFilesNotice({ ...everything, connected: true, outcome: null, can_move: false }), 'none');
  // A checkout moves with a command, and still says that the copy waits for a restart.
  assert.equal(modelFilesNotice({ ...everything, connected: true, outcome: null, can_move: false, command: 'python manage.py move_files /path' }), 'ready');
  assert.equal(modelFilesNotice({ ...everything, connected: true, operation: { state: 'running' } }), 'none');
});

test('a running copy and a missing drive are looked at more often', () => {
  assert.ok(nextFilesPoll({ ...quiet, operation: { state: 'running' } }, false) < nextFilesPoll({ ...quiet, connected: false }, false));
  assert.ok(nextFilesPoll({ ...quiet, connected: false }, false) < nextFilesPoll(quiet, false));
});

test('files are counted like the command counts them', () => {
  assert.deepEqual([3_440_000_000, 21_600_000_000, 999, 54_300].map(formatDiskBytes), ['3.4 GB', '22 GB', '999 B', '54 KB']);
});

test('a missing drive is named in the language of the person, whatever they asked for', async () => {
  const error = { code: 'conflict', message: 'English.', details: [{ path: '(root)', code: 'files_away', message: 'English.' }] };
  const refused = async () => new Response(JSON.stringify({ error }), { status: 503 });
  const cutOff = async () => new Response(`data: ${JSON.stringify({ error: { code: 'files_away', message: 'English.' } })}\n\n`, { headers: { 'Content-Type': 'text/event-stream' } });
  const real = globalThis.fetch;
  setLocale('he'); globalThis.fetch = refused;
  try {
    await assert.rejects(apiRequest('/api/v1/models/', 'key'), { message: 'English.' }); // not "Request failed (HTTP 503)"
    onFault(code => code === 'files_away' ? t('files.awayError') : null);
    const said = { message: 'הכונן שבו נמצאים קובצי המודלים לא מחובר. חברו אותו ונסו שוב.' };
    const signal = new AbortController().signal, nothing = () => {};
    await assert.rejects(apiRequest('/api/v1/models/', 'key'), said);
    await assert.rejects(askOnce('key', { model: 'm', message: 'x', max_tokens: 1, temperature: 0 }, signal, refused), said);
    await assert.rejects(streamCompletion('key', {}, signal, nothing, nothing, refused), said);
    await assert.rejects(streamCompletion('key', {}, signal, nothing, nothing, cutOff), said);
  } finally { globalThis.fetch = real; setLocale('en'); onFault(() => null); }
});
