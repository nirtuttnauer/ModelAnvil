import test from 'node:test';
import assert from 'node:assert/strict';
import { canWrite, chatModels, deviceLabel, dismissGuide, formatDuration, guideBuild, guideDismissed, guideState, hasWriter, memoryLabel, offersTraining, parameterLabel, resultReadyAt } from '../src/api/first-run.ts';

const build = (status, day = 1) => ({ status, created_at: `2026-12-0${day}T10:00:00Z` });
const at = (found = {}) => guideState({ computerReady: true, canWrite: true, builds: [], ...found }).state;

test('the guide opens at the first thing that is missing', () => {
  assert.equal(at({ computerReady: false, canWrite: false }), 'no_runtime');
  assert.equal(at({ computerReady: false }), 'no_runtime');
  assert.equal(at({ canWrite: false }), 'no_model');
  assert.equal(at(), 'no_build');
  assert.deepEqual(guideState({ computerReady: true, canWrite: true, builds: [build('waiting')] }), { step: 'build', state: 'waiting' });
});

test('any build that started ends the guide, even while the computer is off', () => {
  const off = { computerReady: false, canWrite: false };
  for (const [status, state] of [['queued', 'running'], ['running', 'running'], ['waiting', 'waiting'], ['completed', 'finished'], ['failed', 'stopped']])
    assert.equal(at({ ...off, builds: [build(status)] }), state);
  assert.equal(at({ builds: [build('cancelled')] }), 'no_build');
  assert.equal(at({ builds: [build('completed')], again: true }), 'no_build');
});

test('the guide follows the build that needs someone, then the newest that goes on', () => {
  assert.equal(guideBuild([build('completed', 4), build('running', 3), build('waiting', 1)]).status, 'waiting');
  assert.equal(guideBuild([build('failed', 4), build('completed', 1)]).status, 'failed', 'one that just stopped is not hidden by an older result');
  assert.equal(guideBuild([build('failed', 1), build('completed', 4)]).status, 'completed');
  assert.equal(guideBuild([build('running', 2), build('running', 3)]).created_at, build('', 3).created_at);
  assert.equal(guideBuild([build('cancelled')]), null);
});

test('the time to come back adds the writing and the training of the plan', () => {
  const start = Date.parse('2026-12-01T10:00:00Z'), plan = { writing: { minutes: [10, 30] }, advice: { minutes: [5, 20] } };
  const made = { created_at: '2026-12-01T10:00:00Z', plan };
  assert.equal(resultReadyAt(made, start), start + 50 * 60_000);
  assert.equal(resultReadyAt(made, start + 51 * 60_000), null);
  assert.equal(resultReadyAt({ ...made, plan: { ...plan, advice: null } }, start), null);
  assert.equal(resultReadyAt({ created_at: made.created_at }, start), null);
});

test('hiding the guide is the only thing kept on the device', () => {
  const data = new Map(), storage = { getItem: k => data.get(k) ?? null, setItem: (k, v) => data.set(k, v), removeItem: k => data.delete(k) };
  assert.equal(guideDismissed('p1', storage), false);
  dismissGuide('p1', true, storage);
  assert.equal(guideDismissed('p1', storage), true);
  assert.equal(guideDismissed('p2', storage), false);
  dismissGuide('p1', false, storage);
  assert.equal(data.size, 0);
  // Records of the earlier guide: a first reply no longer counts as finished, a hidden guide stays hidden.
  storage.setItem('modelanvil_first_run_p1', '{"startedAt":10,"replyAt":20}');
  assert.equal(guideDismissed('p1', storage), false);
  storage.setItem('modelanvil_first_run_p1', '{"startedAt":10,"dismissed":true}');
  assert.equal(guideDismissed('p1', storage), true);
  storage.setItem('modelanvil_first_run_p1', '{bad');
  assert.equal(guideDismissed('p1', storage), false);
});

test('durations read naturally', () => {
  const nb = text => text.replaceAll('\u00a0', ' ');
  assert.equal(nb(formatDuration(48_400)), '48 s');
  assert.equal(nb(formatDuration(161_000)), '2 min 41 s');
  assert.equal(nb(formatDuration(120_000)), '2 min');
  assert.equal(nb(formatDuration(3_900_000)), '1 h 5 min');
});

test('hardware and model labels', () => {
  assert.equal(deviceLabel('cuda:0'), 'NVIDIA GPU');
  assert.equal(deviceLabel('mps:0'), 'Apple Silicon GPU');
  assert.equal(deviceLabel('cpu'), 'CPU only');
  assert.equal(deviceLabel(null), 'Not detected yet');
  assert.equal(memoryLabel(32 * 1024 ** 3), '32 GB');
  assert.equal(memoryLabel(8.5 * 1024 ** 3), '8.5 GB');
  assert.equal(memoryLabel(null), 'Not reported');
  assert.equal(parameterLabel(135_000_000), '135M parameters');
  assert.equal(parameterLabel(1_700_000_000), '1.7B parameters');
});

test('training is offered only where it is ready', () => {
  const runtime = { support: 'ready', supported: true, untested: false, state: 'missing', detail: '', error: null, restart_required: false };
  assert.equal(offersTraining(runtime), true);
  assert.equal(offersTraining({ ...runtime, state: 'failed' }), true);
  assert.equal(offersTraining({ ...runtime, untested: true }), true);
  assert.equal(offersTraining({ ...runtime, state: 'installed' }), false);
  assert.equal(offersTraining({ ...runtime, support: 'being_tested', supported: false }), false);
  assert.equal(offersTraining({ ...runtime, support: 'not_supported', supported: false }), false);
  assert.equal(offersTraining(undefined), false);
});

test('a chat model here or a connected one can write examples', () => {
  const models = [{ id: 'a', devices: [], name: 'A' }, { id: 'b', devices: ['cpu', 'mps:0'], name: 'B' }, { id: 'c', devices: ['cpu'], modalities: ['image'], name: 'C' }];
  assert.deepEqual(chatModels(models).map(m => m.id), ['b']);
  assert.equal(hasWriter(models), true);
  assert.equal(hasWriter([models[0], models[2]]), false);
  assert.equal(hasWriter([{ id: 'far', name: 'Far', owned_by: 'external-provider' }]), true);
  // A small model that was built or trained here learned one job, so it writes no examples and suggests no labels.
  const sorter = { ...models[1], built_version: { name: 'ticket-sorter', version: 1, made_at: null } }, trained = { ...models[1], training_run_id: 'run' };
  assert.deepEqual([sorter, trained, { ...models[1], deployment: { name: 'app' } }, { ...models[1], made_here: true }, models[1]].map(canWrite), [false, false, false, false, true]);
  assert.equal(hasWriter([sorter, trained]), false);
});
