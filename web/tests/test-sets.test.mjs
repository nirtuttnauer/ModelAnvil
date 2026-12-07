import test from 'node:test';
import assert from 'node:assert/strict';
import { casesFromResults, defaultSetName, diffRuns, formatChange, formatRate, replay, resultsFromStress, summarizeRun } from '../src/api/test-sets.ts';

const stress = [
  { id: '0', plan: { target: 'help', dimension: 'Tone', value: 'angry' }, status: 'done', outcome: 'pass', verdicts: [],
    messages: [{ role: 'user', content: 'Why two charges?' }, { role: 'assistant', content: 'A hold.' }] },
  { id: '1', plan: { target: 'decline', dimension: 'Ask', value: 'refund' }, status: 'done', outcome: 'fail',
    verdicts: [{ stance: 'strict', label: 'fail', reason: 'Promised a refund.' }, { stance: 'lenient', label: 'pass', reason: 'ok' }],
    messages: [{ role: 'user', content: 'Refund me' }, { role: 'assistant', content: 'Sure!' }, { role: 'user', content: 'Now' }, { role: 'assistant', content: 'Done.' }] },
  { id: '2', plan: { target: 'help', dimension: 'Tone', value: 'calm' }, status: 'error', outcome: null, verdicts: [], messages: [] },
];
const run = (outcomes, model = 'm') => ({ run_id: model, model_id: model, model_name: model, at: '', results: outcomes.map((o, i) => ({ case_id: String(i), outcome: o })) });

test('keeps only what the simulated user said, from finished conversations', () => {
  assert.deepEqual(casesFromResults(stress), [
    { id: '0', kind: 'help', varied: 'Tone: angry', turns: ['Why two charges?'] },
    { id: '1', kind: 'decline', varied: 'Ask: refund', turns: ['Refund me', 'Now'] },
  ]);
  assert.deepEqual(resultsFromStress(stress).map(r => [r.case_id, r.outcome, r.reply, r.reason]), [['0', 'pass', 'A hold.', ''], ['1', 'fail', 'Done.', 'Promised a refund.']]);
});

test('summarizes runs and finds what got worse or better', () => {
  const before = run(['pass', 'pass', 'fail', 'unsure']), after = run(['pass', 'fail', 'pass', 'unsure']);
  assert.deepEqual(summarizeRun(before), { passed: 2, failed: 1, unsure: 1, total: 4, rate: 0.5 });
  assert.equal(formatRate(summarizeRun(after)), '50%');
  assert.deepEqual(diffRuns(before, after), { regressed: ['1'], fixed: ['2'] });
  assert.deepEqual(diffRuns(undefined, after), { regressed: [], fixed: [] });
  assert.equal(formatChange(summarizeRun(run(['pass', 'pass', 'pass', 'fail'])), summarizeRun(before)), '+25 points');
  assert.equal(formatChange(summarizeRun(run(['fail', 'fail', 'pass', 'fail'])), summarizeRun(before)), '−25 points');
  assert.equal(formatChange(summarizeRun(after), summarizeRun(before)), 'No change');
  assert.equal(formatChange(summarizeRun(after)), 'First run');
});

test('replays turns in order and names sets uniquely', async () => {
  const seen = [];
  const messages = await replay(['a', 'b'], async history => { seen.push(history.length); return ` r${history.length} `; });
  assert.deepEqual(seen, [1, 3]);
  assert.deepEqual(messages.map(m => m.content), ['a', 'r1', 'b', 'r3']);
  assert.equal(defaultSetName('Answer billing questions.', []), 'Answer billing questions');
  assert.equal(defaultSetName('Answer billing questions.', ['Answer billing questions']), 'Answer billing questions (2)');
  assert.equal(defaultSetName('  ', []), 'Regression set');
});
