import test from 'node:test';
import assert from 'node:assert/strict';
import { distillationBlocker, distillationHyperparameters, distillationSummary, runDistillation, teacherModels } from '../src/api/distillation.ts';
import { trainingDefaults, trainingLaunchPayload } from '../src/api/training-workspace.ts';

const student = { id: 1, model_name: 'SmolLM2 135M Instruct', revision_no: 1, capabilities: { distillation: 'student' } };
const teacher = { id: 2, model_name: 'SmolLM2 1.7B Instruct', revision_no: 1, capabilities: { distillation: 'teacher' } };
const other = { id: 3, model_name: 'Tiny', revision_no: 1, capabilities: {} };

test('only pinned teacher models are offered and blockers explain why', () => {
  assert.deepEqual(teacherModels([student, teacher, other]).map(m => m.id), [2]);
  assert.equal(distillationBlocker(student, [teacher], 'full_sft'), null);
  assert.equal(distillationBlocker(student, [teacher], 'lora_adapter'), null);
  assert.match(distillationBlocker(teacher, [teacher], 'lora_adapter'), /135M/);
  assert.match(distillationBlocker(student, [teacher], 'continued_pretraining'), /full or LoRA/);
  assert.match(distillationBlocker(student, [], 'full_sft'), /Import SmolLM2 1.7B/);
});

test('the run request carries distillation only when it applies', () => {
  const settings = { teacher: '2', temperature: '4', alpha: '0.8', recipe: 'full_sft', mode: 'worker' };
  assert.deepEqual(distillationHyperparameters(settings), { distillation: { teacher_model_version: 2, temperature: 4, alpha: 0.8 } });
  assert.equal(distillationHyperparameters({ ...settings, teacher: '' }), null);
  assert.equal(distillationHyperparameters({ ...settings, mode: 'simulation' }), null);
  assert.equal(distillationHyperparameters({ ...settings, recipe: 'continued_pretraining' }), null);
  const config = { ...trainingDefaults, base: '1', tokenizer: '1', teacher: '2' };
  assert.deepEqual(trainingLaunchPayload(config, 10, false).hyperparameters, { distillation: { teacher_model_version: 2, temperature: 2, alpha: 0.5 } });
  assert.equal(trainingLaunchPayload({ ...config, teacher: '' }, 10, false).hyperparameters, undefined);
  assert.equal(trainingLaunchPayload(config, 10, true).hyperparameters.distillation, undefined);
});

test('summary and run pins read in plain language', () => {
  assert.match(distillationSummary('2', '0.3'), /30% matching the teacher.*70% learning your examples.*temperature 2/);
  assert.equal(runDistillation({ pins: {} }), null);
  assert.deepEqual(runDistillation({ pins: { distillation: { temperature: 2, alpha: 0.5, teacher_source: { repo_id: 'HuggingFaceTB/SmolLM2-1.7B-Instruct' } } } }),
    { temperature: 2, alpha: 0.5, teacher: 'SmolLM2-1.7B-Instruct' });
});
