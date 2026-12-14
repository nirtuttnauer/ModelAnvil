import test from 'node:test';
import assert from 'node:assert/strict';
import { dismissedVersions, downloadPercent, nextPollDelay, rememberDismissed, shouldReloadAfterChunkError, updateBannerView } from '../src/components/shell/update-banner.ts';

const base = { current: '0.2.1', latest: '0.2.1', update_available: false, checked: true, releases_url: 'https://example.invalid/releases' };
const desktop = (values) => ({ ...base, desktop: { state: 'idle', version: null, notes: null, downloaded: null, total: null, error: null, available: true, ...values } });
const memory = () => { const values = new Map(); return { getItem: key => values.get(key) ?? null, setItem: (key, value) => values.set(key, value) }; };

test('nothing to say when the page, server and app are all current', () => {
  assert.deepEqual(updateBannerView(null, '0.2.1'), { kind: 'none' });
  assert.deepEqual(updateBannerView(base, '0.2.1'), { kind: 'none' });
  assert.deepEqual(updateBannerView(desktop({ state: 'checking' }), '0.2.1'), { kind: 'none' });
});

test('a page older than its server asks for a reload before anything else', () => {
  assert.deepEqual(updateBannerView({ ...base, current: '0.3.0', update_available: true, latest: '0.4.0' }, '0.2.1'), { kind: 'reload', version: '0.3.0' });
  assert.equal(updateBannerView({ ...base, current: '0.0.0+unknown' }, '0.2.1').kind, 'none');
});

test('the desktop app shows download progress, then a restart prompt that mentions running jobs', () => {
  assert.deepEqual(updateBannerView(desktop({ state: 'downloading', version: '0.3.0', downloaded: 25, total: 100 }), '0.2.1'), { kind: 'downloading', version: '0.3.0', percent: 25 });
  assert.deepEqual(updateBannerView(desktop({ state: 'ready', version: '0.3.0', notes: 'Faster', running_jobs: 2 }), '0.2.1'),
    { kind: 'ready', version: '0.3.0', notes: 'Faster', runningJobs: 2 });
  assert.equal(updateBannerView(desktop({ state: 'ready', version: '0.3.0' }), '0.2.1', ['0.3.0']).kind, 'none');
  assert.equal(updateBannerView(desktop({ state: 'ready', version: '0.3.0', requested: 'install' }), '0.2.1').kind, 'installing');
});

test('the result of the last update is shown, a rollback first', () => {
  const outcome = (values) => desktop({ state: 'ready', version: '0.3.1', outcome: { version: '0.2.1', failed_version: null, reason: null, notes: null, ...values } });
  assert.deepEqual(updateBannerView(outcome({ result: 'rolled_back', failed_version: '0.3.0', reason: 'did not start' }), '0.2.1'),
    { kind: 'rolled-back', version: '0.2.1', failed: '0.3.0', reason: 'did not start' });
  assert.equal(updateBannerView(outcome({ result: 'rollback_failed', failed_version: '0.3.0' }), '0.2.1').kind, 'rollback-failed');
  assert.deepEqual(updateBannerView(outcome({ result: 'updated', notes: 'New' }), '0.2.1'), { kind: 'updated', version: '0.2.1', notes: 'New' });
});

test('a server install hears about a newer release until it is dismissed', () => {
  const status = { ...base, latest: '0.3.0', update_available: true, release_url: 'https://example.invalid/v0.3.0', notes: '- Faster' };
  assert.deepEqual(updateBannerView(status, '0.2.1'), { kind: 'available', version: '0.3.0', notes: '- Faster', url: 'https://example.invalid/v0.3.0' });
  const storage = memory();
  rememberDismissed('0.3.0', storage); rememberDismissed('0.3.0', storage);
  assert.deepEqual(dismissedVersions(storage), ['0.3.0']);
  assert.equal(updateBannerView(status, '0.2.1', dismissedVersions(storage)).kind, 'none');
  assert.deepEqual(dismissedVersions({ getItem: () => 'not json' }), []);
});

test('progress and polling helpers', () => {
  assert.equal(downloadPercent({ downloaded: 5, total: null }), null);
  assert.equal(downloadPercent({ downloaded: 150, total: 100 }), 100);
  assert.equal(nextPollDelay({ kind: 'downloading', version: '1', percent: 1 }), 3000);
  assert.equal(nextPollDelay({ kind: 'none' }), 600000);
  assert.equal(nextPollDelay({ kind: 'none' }, true), 60000);
});

test('a missing code chunk after a deploy reloads the page at most once a minute', () => {
  const storage = memory();
  assert.equal(shouldReloadAfterChunkError(storage, 100_000), true);
  assert.equal(shouldReloadAfterChunkError(storage, 120_000), false);
  assert.equal(shouldReloadAfterChunkError(storage, 200_000), true);
});
