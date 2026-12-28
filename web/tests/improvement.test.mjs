import test from 'node:test';
import assert from 'node:assert/strict';
import { evaluationHash, evaluationSelection, nextExperimentAction } from '../src/api/improvement.ts';

const id = '11111111-1111-4111-8111-111111111111';
const training = { run_id: id, status: 'completed', created_at: '2026-10-28T12:00:00Z', output_model_version: 3, base_model_version: 1, guided_evaluation: { eligible: true, reason: '' } };
const evaluation = { run_id: id, candidate_model_version: 3, baseline_model_version: 1, status: 'completed' };

test('experiment resumes from persisted training and paired evaluation states', () => {
  assert.equal(nextExperimentAction([], []).stage, 'Prepare');
  assert.equal(nextExperimentAction([{ ...training, status: 'running' }], []).stage, 'Train');
  assert.match(nextExperimentAction([{ ...training, status: 'failed' }], []).label, /recovery/);
  assert.equal(nextExperimentAction([training], []).href, evaluationHash(id));
  assert.equal(nextExperimentAction([training], [evaluation]).stage, 'Decide');
  assert.equal(nextExperimentAction([training], [{ ...evaluation, improvement_decision: { outcome: 'accept' } }]).stage, 'Export');
  assert.equal(nextExperimentAction([training], [{ ...evaluation, improvement_decision: { outcome: 'reject' } }]).stage, 'Improve');
});

test('unrelated evaluations and lower training loss cannot complete the improvement journey', () => {
  assert.equal(nextExperimentAction([training], [{ ...evaluation, baseline_model_version: 2 }]).stage, 'Compare');
  assert.equal(nextExperimentAction([{ ...training, output_model_version: null }], [evaluation]).stage, 'Train');
  assert.equal(nextExperimentAction([{ ...training, created_at: '2026-10-27' }, { ...training, run_id: 'new', status: 'running' }], [evaluation]).stage, 'Train');
  assert.match(nextExperimentAction([training], [{ ...evaluation, status: 'pending', job: 'job' }]).href, /runs\/evaluation/);
  assert.equal(nextExperimentAction([{ ...training, guided_evaluation: { eligible: false, reason: 'Unsupported adapter' } }], []).href, '#evaluation');
});

test('evaluation routes retain exact identities and refuse malformed handoffs', () => {
  assert.deepEqual(evaluationSelection(evaluationHash(id)), { trainingRun: id, evaluationRun: '', suiteVersion: '' });
  assert.equal(evaluationSelection(`#evaluation?run=${id}`).evaluationRun, id);
  assert.equal(evaluationSelection(`#evaluation?training_run=${id}&suite_version=${id}`).suiteVersion, id);
  assert.deepEqual(evaluationSelection('#evaluation?training_run=../../secrets&run=invalid'), { trainingRun: '', evaluationRun: '', suiteVersion: '' });
});

test('a build leads to its own page, never to an Advanced one', () => {
  const build = { build_id: 'b1', name: 'Sorter', status: 'completed', created_at: '2026-10-28T11:00:00Z', training_run: id };
  const next = (status, runs = [training]) => nextExperimentAction(runs, [], [{ ...build, status }]);
  for (const [status, label] of [['waiting', 'Check the test'], ['running', 'Follow the build'], ['queued', 'Follow the build'], ['failed', 'See what happened'], ['completed', 'See the result']]) {
    assert.equal(next(status).label, label);
    assert.match(next(status).href, /build=b1/);
    assert.match(next(status).title, /Sorter/);
  }
  assert.equal(next('cancelled').build, undefined);
  // A run of the person's own that is newer than the build keeps its own next step.
  assert.equal(next('completed', [{ ...training, run_id: 'own' }]).href, evaluationHash('own'));
  assert.equal(next('completed', [{ ...training, run_id: 'own', created_at: '2026-10-01T00:00:00Z' }]).build, 'b1');
});
