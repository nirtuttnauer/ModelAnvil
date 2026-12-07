import test from 'node:test';
import assert from 'node:assert/strict';
import { percent, signedPoints, deltaTone, reportTiles, confusionGrid, caseChange } from '../src/api/task-report.ts';

const report = {
  scorer_type: 'label', cases: 4, headline: 'balanced_accuracy', delta: 0.3333,
  candidate: { mean_score: 0.75, pass_rate: 0.75, balanced_accuracy: 0.8333, macro_f1: 0.7333 },
  baseline: { mean_score: 0.75, pass_rate: 0.75, balanced_accuracy: 0.5, macro_f1: 0.4286 },
  changes: { improved: 1, regressed: 1, unchanged: 2, improved_cases: ['4'], regressed_cases: ['3'] },
};

test('formats percentages and signed point changes', () => {
  assert.equal(percent(0.8333), '83.3%');
  assert.equal(percent(null), '—');
  assert.equal(signedPoints(0.3333), '+33.3 points');
  assert.equal(signedPoints(-0.05), '−5 points');
  assert.equal(signedPoints(0), 'No change');
  assert.equal(signedPoints(null), 'No base model result');
  assert.equal(deltaTone(0.2), 'success');
  assert.equal(deltaTone(-0.2), 'error');
  assert.equal(deltaTone(0.001), 'neutral');
});

test('tiles lead with the headline metric and add the supporting ones for the task', () => {
  assert.deepEqual(reportTiles(report).map(t => [t.label, t.before, t.after]),
    [['Balanced accuracy', 0.5, 0.8333], ['Macro F1', 0.4286, 0.7333], ['Accuracy', 0.75, 0.75]]);
  assert.deepEqual(reportTiles({ ...report, scorer_type: 'token_f1', headline: 'mean_score', baseline: null, candidate: { mean_score: 0.6, pass_rate: 0.5 } }).map(t => [t.label, t.before]),
    [['Average score', null], ['Pass rate', null]]);
});

test('confusion grid adds an Other column only when an answer matched no label', () => {
  assert.deepEqual(confusionGrid({ a: { a: 2, b: 0, Other: 0 }, b: { a: 1, b: 3, Other: 0 } }), { rows: ['a', 'b'], columns: ['a', 'b'], max: 3 });
  assert.deepEqual(confusionGrid({ a: { a: 2, b: 0, Other: 1 }, b: { a: 0, b: 1, Other: 0 } }).columns, ['a', 'b', 'Other']);
});

test('marks each case as better, worse or the same', () => {
  assert.equal(caseChange(report, '4'), 'improved');
  assert.equal(caseChange(report, '3'), 'regressed');
  assert.equal(caseChange(report, '1'), 'unchanged');
  assert.equal(caseChange(undefined, '1'), 'unchanged');
});
