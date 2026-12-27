import test from 'node:test';
import assert from 'node:assert/strict';
import { chatModels, currentStep, deviceLabel, firstRunKey, formatClock, formatDuration, markFirstRun, memoryLabel, offersTraining, parameterLabel, preferredDevice, readFirstRun } from '../src/api/first-run.ts';

test('first-run record survives reloads and rejects damaged values', () => {
  assert.deepEqual(readFirstRun(null, 100), { startedAt: 100 });
  assert.deepEqual(readFirstRun('{bad', 100), { startedAt: 100 });
  assert.deepEqual(readFirstRun('{"startedAt":-4}', 100), { startedAt: 100 });
  assert.deepEqual(readFirstRun('{"startedAt":50,"computerAt":60,"modelAt":10,"replyAt":"x","dismissed":true}', 100),
    { startedAt: 50, computerAt: 60, dismissed: true });
  assert.equal(firstRunKey('p1'), 'modelanvil_first_run_p1');
  assert.equal(firstRunKey(null), 'modelanvil_first_run_workspace');
});

test('a milestone keeps the first time it was reached', () => {
  const start = { startedAt: 1000 };
  const once = markFirstRun(start, 'replyAt', 5000);
  assert.equal(once.replyAt, 5000);
  assert.equal(markFirstRun(once, 'replyAt', 9000), once);
  assert.equal(markFirstRun(start, 'modelAt', 10).modelAt, 1000);
});

test('the open step is the first missing prerequisite', () => {
  assert.equal(currentStep({ computerReady: false, hasModel: false, replied: false }), 'computer');
  assert.equal(currentStep({ computerReady: true, hasModel: false, replied: false }), 'model');
  // A model someone already set up is usable even while the training service is offline.
  assert.equal(currentStep({ computerReady: false, hasModel: true, replied: false }), 'chat');
  assert.equal(currentStep({ computerReady: true, hasModel: true, replied: true }), 'tune');
});

test('durations and clocks read naturally', () => {
  const nb = text => text.replaceAll('\u00a0', ' ');
  assert.equal(nb(formatDuration(48_400)), '48 s');
  assert.equal(nb(formatDuration(161_000)), '2 min 41 s');
  assert.equal(nb(formatDuration(120_000)), '2 min');
  assert.equal(nb(formatDuration(3_900_000)), '1 h 5 min');
  assert.equal(formatClock(42_000), '0:42');
  assert.equal(formatClock(725_000), '12:05');
  assert.equal(formatClock(3_729_000), '1:02:09');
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

test('chat models and device choice', () => {
  const models = [
    { id: 'a', devices: [], name: 'A' },
    { id: 'b', devices: ['cpu', 'mps:0'], load_tested_devices: ['cpu'], name: 'B' },
    { id: 'c', devices: ['cpu'], modalities: ['image'], name: 'C' },
  ];
  assert.deepEqual(chatModels(models).map(m => m.id), ['b']);
  assert.equal(preferredDevice(models[1]), 'cpu');
  assert.equal(preferredDevice({ ...models[1], load_tested_devices: [] }), 'mps:0');
  assert.equal(preferredDevice({ id: 'x', name: 'x' }), 'cpu');
});
