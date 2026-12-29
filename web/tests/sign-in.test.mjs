import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { authHeaders } from '../src/api/client.ts';
import { otherSignIn, rememberProject, rememberedProject, rememberSignIn, rememberedSignIn, resumeSignIn } from '../src/api/sign-in.ts';

/** A browser with some storage, and a server that answers by path. */
const storage = store => ({ getItem: key => store.get(key) ?? null, setItem: (key, value) => store.set(key, value), removeItem: key => store.delete(key) });
const openTab = () => { globalThis.sessionStorage = storage(new Map()); return globalThis.sessionStorage; };
async function browser(stored, answers, run) {
  const store = new Map(Object.entries(stored)); const calls = []; const { fetch } = globalThis;
  globalThis.localStorage = storage(store); openTab();
  globalThis.fetch = async (path, options = {}) => {
    calls.push([path, new Headers(options.headers).get('Authorization')]);
    const [status, body] = answers[path]; return new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } });
  };
  try { return await run(store, calls); } finally { delete globalThis.localStorage; delete globalThis.sessionStorage; globalThis.fetch = fetch; }
}
const KEY = '/api/v1/accounts/key/', STATUS = '/api/v1/accounts/status/';

test('a key from an earlier version is handed over and forgotten', () => browser({ modelanvil_token: 'mkv_old', modelanvil_desktop_token: 'mkv_old' },
  { [KEY]: [200, { token: 'key:one' }] }, async (store, calls) => {
    assert.equal(rememberedSignIn(), '');
    assert.equal(await resumeSignIn(), 'key:one');
    assert.deepEqual(calls, [[KEY, 'Bearer mkv_old']]);
    assert.deepEqual([...store], [['modelanvil_token', 'key:one']]);
  }));

test('a key that the server refuses is forgotten too', () => browser({ modelanvil_token: 'mkv_ended' },
  { [KEY]: [401, { error: { message: 'no' } }], [STATUS]: [200, { token: null }] }, async store => {
    assert.equal(await resumeSignIn(), '');
    assert.equal(store.size, 0);
  }));

test('a key stays while the server does not answer, so the next visit can hand it over', () => browser({ modelanvil_token: 'mkv_old' },
  { [KEY]: [503, {}] }, async store => {
    await assert.rejects(resumeSignIn());
    assert.equal(store.get('modelanvil_token'), 'mkv_old');
  }));

test('a window that the desktop app opened learns its sign-in from the server', () => browser({}, { [STATUS]: [200, { token: 'key:one' }] }, async store => {
  assert.equal(await resumeSignIn(), 'key:one');
  assert.equal(store.get('modelanvil_token'), 'key:one');
}));

test('a key cannot be stored in the browser', () => browser({}, {}, async store => {
  assert.throws(() => rememberSignIn('mkv_secret'));
  assert.equal(store.size, 0);
  rememberSignIn('session'); assert.equal(rememberedSignIn(), 'session');
  rememberSignIn(''); assert.equal(store.size, 0);
}));

test('a browser sign-in names its workspace and sends no key', () => {
  const headers = authHeaders('key:one');
  assert.equal(headers.get('X-Workspace'), 'one'); assert.equal(headers.get('Authorization'), null);
  assert.equal(authHeaders('session').get('X-Workspace'), 'account');
  assert.equal(authHeaders('mkv_app').get('Authorization'), 'Bearer mkv_app');
});

test('HTML that somebody else wrote is only shown in the isolated page', () => {
  const read = path => readFileSync(new URL(`../src/components/${path}`, import.meta.url), 'utf8');
  assert.match(read('shared/IsolatedFrame.tsx'), /sandbox="allow-scripts"/);
  for (const path of ['shared/MarkdownResponse.tsx', 'plugins/PluginPanels.tsx']) { assert.match(read(path), /<IsolatedFrame/); assert.doesNotMatch(read(path), /<iframe|srcDoc/); }
});

test('each tab keeps its own workspace and project', () => browser({}, {}, async () => {
  const first = globalThis.sessionStorage;
  rememberSignIn('key:one'); rememberProject('p1');
  const second = openTab();
  assert.equal(rememberedSignIn(), 'key:one', 'a new tab starts with the latest choice');
  rememberSignIn('key:two'); rememberProject('p2');
  globalThis.sessionStorage = first;
  assert.equal(rememberedSignIn(), 'key:one'); assert.equal(rememberedProject(), 'p1');
  globalThis.sessionStorage = second;
  assert.equal(rememberedSignIn(), 'key:two'); assert.equal(rememberedProject(), 'p2');
  // A tab that only opened keeps what it opened with.
  const third = openTab(); rememberedSignIn(); rememberedProject();
  openTab(); rememberSignIn('key:one'); rememberProject('p1');
  globalThis.sessionStorage = third;
  assert.equal(rememberedSignIn(), 'key:two'); assert.equal(rememberedProject(), 'p2');
}));

test('signing out in one tab signs the others out, and a disconnected workspace gives way to a connected one', () => browser({}, {}, async () => {
  const first = globalThis.sessionStorage; rememberSignIn('key:one');
  openTab(); rememberSignIn('');
  globalThis.sessionStorage = first; assert.equal(rememberedSignIn(), '');
  openTab(); rememberSignIn('key:two');
  globalThis.sessionStorage = first;
  assert.equal(rememberedSignIn(), 'key:one'); assert.equal(otherSignIn('key:one'), 'key:two');
  assert.equal(rememberedSignIn(), 'key:two'); assert.equal(otherSignIn('key:two'), '', 'nothing else to try');
}));
