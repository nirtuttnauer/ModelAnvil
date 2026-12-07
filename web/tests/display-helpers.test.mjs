import test from 'node:test';
import assert from 'node:assert/strict';
import { normalizeStatus, statusLabel, statusTone } from '../src/api/status.ts';
import { FINE_TUNE_STAGES, stageFor, stageIndex } from '../src/api/journey.ts';
import { formatParameters, parseTasks, taskLabel, versionsOf } from '../src/api/models.ts';
import { trainingMethodLabel, trainingRunLabel } from '../src/api/training.ts';
import { linkId } from '../src/api/run-detail.ts';

test('status values normalize case, whitespace and hyphens to one key', () => {
  assert.equal(normalizeStatus('  In Progress '), 'in_progress');
  assert.equal(normalizeStatus('cancellation-requested'), 'cancellation_requested');
  assert.equal(normalizeStatus('a - b'), 'a_b');
  assert.equal(normalizeStatus(null), '');
  assert.equal(normalizeStatus(undefined), '');
});

test('every lifecycle family maps onto one tone, and unknown values stay neutral', () => {
  for (const [status, tone] of [
    ['running', 'running'], ['IN PROGRESS', 'running'], ['downloading', 'running'],
    ['succeeded', 'success'], ['Completed', 'success'], ['accepted-without-edit', 'success'],
    ['interrupted', 'caution'], ['opt in required', 'caution'], ['cancellation_requested', 'caution'],
    ['failed', 'error'], ['Rejected', 'error'], ['incompatible', 'error'],
    ['queued', 'neutral'], ['', 'neutral'], [null, 'neutral'], [undefined, 'neutral'],
  ]) assert.equal(statusTone(status), tone, String(status));
});

test('status labels use the curated vocabulary, then a sentence-cased fallback', () => {
  assert.equal(statusLabel('accepted_without_edit'), 'Accepted as drafted');
  assert.equal(statusLabel('Integrated Execution'), 'Measured on worker');
  assert.equal(statusLabel('fixture'), 'Demo fixture');
  assert.equal(statusLabel('waiting_for-worker'), 'Waiting for worker');
  assert.equal(statusLabel('  '), 'None');
  assert.equal(statusLabel(null), 'None');
});

test('recorded stage names map onto the shared fine-tuning journey', () => {
  assert.deepEqual([...FINE_TUNE_STAGES], ['Prepare', 'Train', 'Compare', 'Decide', 'Export']);
  for (const stage of FINE_TUNE_STAGES) assert.equal(stageFor(stage), stage);
  assert.equal(stageFor('Improve'), 'Prepare');
  assert.equal(stageFor('train'), 'Prepare', 'stage names are case sensitive');
  assert.equal(stageFor(null), 'Prepare');
  assert.equal(stageIndex('Export'), 4);
  assert.equal(stageIndex('Improve'), 0);
  assert.equal(stageIndex('nonsense'), 0);
});

test('model versions match by id when both sides have one, otherwise by name, newest first', () => {
  const versions = [
    { id: 1, model_version_id: 'a', model: 7, model_name: 'Other name', revision_no: 1, state: 'ready' },
    { id: 2, model_version_id: 'b', model: 7, model_name: 'Tiny', revision_no: 3, state: 'ready' },
    { id: 3, model_version_id: 'c', model: 8, model_name: 'Tiny', revision_no: 9, state: 'ready' },
    { id: 4, model_version_id: 'd', model_name: 'Tiny', revision_no: 2, state: 'ready' },
  ];
  const byId = versionsOf({ id: 7, model_id: 'm', name: 'Tiny', description: '', intended_tasks: [] }, versions);
  assert.deepEqual(byId.map(version => version.model_version_id), ['b', 'd', 'a'],
    'a version without a model id falls back to its name');
  const byName = versionsOf({ model_id: 'm', name: 'Tiny', description: '', intended_tasks: [] }, versions);
  assert.deepEqual(byName.map(version => version.model_version_id), ['c', 'b', 'd']);
  assert.equal(versions[0].model_version_id, 'a', 'the input list is not reordered');
});

test('task labels and comma-separated task input are cleaned up', () => {
  assert.equal(taskLabel('text_generation'), 'Text generation');
  assert.equal(taskLabel('question-answering'), 'Question answering');
  assert.equal(taskLabel('___'), '___', 'an empty label keeps the raw identifier');
  assert.deepEqual(parseTasks(' chat, ,summarize,chat ,  '), ['chat', 'summarize']);
  assert.deepEqual(parseTasks(''), []);
});

test('parameter counts read as whole or one-decimal millions and billions', () => {
  assert.equal(formatParameters(null), 'Not reported');
  assert.equal(formatParameters(undefined), 'Not reported');
  assert.equal(formatParameters(0), '0 parameters');
  assert.equal(formatParameters(135e6), '135M parameters');
  assert.equal(formatParameters(134_515_008), '134.5M parameters');
  assert.equal(formatParameters(7e9), '7B parameters');
  assert.equal(formatParameters(1.5e9), '1.5B parameters');
  assert.match(formatParameters(12_345), /^12.345 parameters$/);
});

test('training methods use their human labels and runs get stable ordinals', () => {
  assert.equal(trainingMethodLabel('lora_adapter'), 'LoRA adapter');
  assert.equal(trainingMethodLabel('qlora_adapter'), 'QLoRA adapter (4-bit)');
  assert.equal(trainingMethodLabel('reward_model_training'), 'reward model training');
  assert.equal(trainingMethodLabel(null), 'Unknown method');
  assert.equal(trainingMethodLabel(''), 'Unknown method');
  const runs = [{ run_id: 'x' }, { run_id: 'y' }];
  assert.equal(trainingRunLabel(runs, 'x'), 'Training run 1');
  assert.equal(trainingRunLabel(runs, 'y'), 'Training run 2');
});

test('run links resolve a single id from a value, a list or nothing', () => {
  assert.equal(linkId('abc'), 'abc');
  assert.equal(linkId(['first', 'second']), 'first');
  assert.equal(linkId([]), '');
  assert.equal(linkId(null), '');
  assert.equal(linkId(undefined), '');
});
