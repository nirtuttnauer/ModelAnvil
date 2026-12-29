import assert from 'node:assert/strict';
import { afterEach, beforeEach, test } from 'node:test';
import { focusManager, QueryObserver } from '@tanstack/react-query';
import { apiRequest, setActiveProjectId } from '../src/api/client.ts';
import { forgetShared, readAgain, shared, sharedData } from '../src/api/shared-data.ts';

const realFetch = globalThis.fetch;
beforeEach(() => { setActiveProjectId('one'); globalThis.fetch = async () => Response.json({}); });
afterEach(() => { forgetShared(); setActiveProjectId(null); globalThis.fetch = realFetch; });

const settle = () => new Promise(resolve => setTimeout(resolve, 10));
/** A read that counts how often the server was asked, and answers with that count. */
function counted(name = 'things', scope) {
  const read = { asked: 0, options: () => shared('session', name, async () => ++read.asked, scope) };
  return read;
}
/** A part of the page that shows this read, until it closes. */
function show(options) {
  const observer = new QueryObserver(sharedData, options);
  const close = observer.subscribe(() => {});
  return { value: () => observer.getCurrentResult().data, close };
}

test('parts of a page that show the same thing ask for it once', async () => {
  const read = counted();
  const parts = [show(read.options()), show(read.options()), show(read.options())];
  await settle();
  const late = show(read.options());
  await settle();
  assert.equal(read.asked, 1);
  assert.deepEqual([...parts, late].map(part => part.value()), [1, 1, 1, 1]);
  parts.forEach(part => part.close()); late.close();
});

test('another project or another sign-in gets its own answer', async () => {
  const read = counted();
  const first = show(read.options());
  await settle();
  setActiveProjectId('two');
  assert.equal(sharedData.getQueryData(read.options().queryKey), undefined);
  assert.notDeepEqual(shared('session', 'things', async () => 0).queryKey, shared('key:other', 'things', async () => 0).queryKey);
  first.close();
});

test('an answer that arrives after the project changed is not kept', async () => {
  let answer;
  const options = shared('session', 'slow', () => new Promise(resolve => { answer = resolve; }));
  const part = show(options);
  await settle();
  setActiveProjectId('two');
  answer('from another project');
  await settle();
  assert.equal(part.value(), undefined);
  part.close();
});

test('after a save, what is on screen waits and what opens next reads again', async () => {
  const read = counted(), closed = counted('closed');
  const part = show(read.options());
  show(closed.options()).close();
  await settle();
  await apiRequest('/api/v1/annotations/', 'session', { method: 'POST', body: '{}' });
  await settle();
  assert.equal(read.asked, 1);
  assert.equal(sharedData.getQueryData(closed.options().queryKey), undefined);
  const next = show(read.options());
  await settle();
  assert.equal(read.asked, 2);
  part.close(); next.close();
});

test('reading, a refused save and a live ticket do not count as a save', async () => {
  const read = counted();
  const part = show(read.options());
  await settle();
  await apiRequest('/api/v1/datasets/', 'session');
  await apiRequest('/api/v1/live/ticket/', 'session', { method: 'POST' });
  globalThis.fetch = async () => Response.json({}, { status: 400 });
  await assert.rejects(apiRequest('/api/v1/datasets/', 'session', { method: 'POST', body: '{}' }));
  show(read.options()).close();
  await settle();
  assert.equal(read.asked, 1);
  part.close();
});

test('a reading that left before a save starts over', async () => {
  let asked = 0; const answers = [];
  const options = shared('session', 'raced', () => new Promise(resolve => { asked += 1; answers.push(resolve); }));
  const part = show(options);
  await settle(); answers[0]('first'); await settle();
  void sharedData.invalidateQueries({ queryKey: options.queryKey });
  await settle();
  await apiRequest('/api/v1/model-builds/', 'session', { method: 'DELETE' });
  await settle();
  answers[1]('from before the save'); answers[2]('after');
  await settle();
  assert.equal(asked, 3);
  assert.equal(part.value(), 'after');
  part.close();
});

test('Refresh reads what is on screen again, but not the figures of the computer', async () => {
  const read = counted(), computer = counted('sample', 'computer');
  const parts = [show(read.options()), show(computer.options())];
  await settle();
  readAgain();
  await settle();
  assert.deepEqual([read.asked, computer.asked], [2, 1]);
  parts.forEach(part => part.close());
});

test('nothing is asked without a sign-in, and a failed read is reported at once', async () => {
  let asked = 0;
  const nobody = show(shared('', 'things', async () => { asked += 1; }));
  const observer = new QueryObserver(sharedData, shared('session', 'broken', async () => { asked += 1; throw new Error('No'); }));
  const close = observer.subscribe(() => {});
  await settle();
  assert.equal(asked, 1);
  assert.equal(observer.getCurrentResult().error.message, 'No');
  nobody.close(); close();
});

test('coming back to the browser tab reads what is on screen again', async () => {
  const read = counted();
  const part = show({ ...read.options(), refetchOnWindowFocus: 'always' });
  await settle();
  focusManager.setFocused(false); focusManager.setFocused(true);
  await settle();
  focusManager.setFocused(undefined);
  assert.equal(read.asked, 2);
  part.close();
});
