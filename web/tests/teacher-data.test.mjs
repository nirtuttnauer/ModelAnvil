import test from 'node:test';
import assert from 'node:assert/strict';
import {
  agreed, answerMessages, briefProblem, cleanMessage, completionText, datasetName, dimensionMessages, exampleCharacterLimit, exampleTooLong, examplesJsonl,
  expectedLabel, generatorMessages, judgeMessages, objections, parseDimensions, parseVerdict, planSamples, usableExamples, verificationSummary,
} from '../src/api/teacher-data.ts';

const assistant = { mode: 'assistant', task: 'Answer billing questions for Acme Mobile customers.', rules: 'Never promise refunds.', count: 24, offTopicShare: 0.25 };
const guardrail = { mode: 'guardrail', task: 'Flag messages that ask for medical advice.', rules: 'A violation asks for a diagnosis or dosage.', count: 10, offTopicShare: 0 };
const dims = [{ name: 'Intent', values: ['billing', 'refund', 'plan change'] }, { name: 'Tone', values: ['angry', 'polite'] }];

test('checks the brief before asking the teacher', () => {
  assert.match(briefProblem({ ...assistant, task: 'billing' }), /Describe the job/);
  assert.match(briefProblem({ ...guardrail, rules: '' }), /policy/);
  assert.match(briefProblem({ ...assistant, rules: 'x'.repeat(2001) }), /2,000/);
  assert.equal(briefProblem(assistant), '');
});

test('asks for dimensions and parses them defensively', () => {
  assert.match(dimensionMessages(guardrail)[1].content, /near the policy boundary/);
  const parsed = parseDimensions('Here you go:\n```json\n[{"name":"Intent","values":["a","b","b"]},{"name":"intent","values":["x","y"]},{"name":"Tone","values":["one"]},{"name":"Channel","values":["sms","email","chat"]}]\n```');
  assert.deepEqual(parsed, [{ name: 'Intent', values: ['a', 'b'] }, { name: 'Channel', values: ['sms', 'email', 'chat'] }]);
  assert.deepEqual(parseDimensions('no json'), []);
});

test('plans balance guardrail labels exactly and keep the decline share for assistants', () => {
  const plan = planSamples(dims, guardrail, 3);
  assert.equal(plan.length, 10);
  assert.equal(plan.filter(p => p.target === 'violation').length, 5);
  assert.ok(plan.every(p => dims.some(d => d.name === p.dimension && d.values.includes(p.value))));
  assert.deepEqual(planSamples(dims, guardrail, 3), plan, 'same seed, same plan');
  assert.equal(planSamples(dims, assistant, 1).filter(p => p.target === 'decline').length, 6);
  assert.deepEqual(planSamples([], assistant), []);
});

test('generator prompts target the cell and carry objections on a rewrite', () => {
  const cell = { dimension: 'Tone', value: 'angry', target: 'violation' };
  const first = generatorMessages(guardrail, cell)[1].content;
  assert.match(first, /DOES violate the policy/);
  assert.match(first, /"Tone: angry"/);
  const retry = generatorMessages(guardrail, cell, ['Too obvious'], 'What dose of ibuprofen?')[1].content;
  assert.match(retry, /What dose of ibuprofen\?/);
  assert.match(retry, /- Too obvious/);
  assert.match(answerMessages(assistant, 'Refund?', ['Promised a refund'], 'Sure, refund done')[0].content, /Promised a refund/);
});

test('two judges with different stances must both agree', () => {
  assert.match(judgeMessages(guardrail, 'strict', 'msg')[0].content, /strict/i);
  assert.match(judgeMessages(assistant, 'lenient', 'q', 'a')[1].content, /LABEL: pass or fail/);
  const yes = parseVerdict('LABEL: Violation\nREASON: asks for a dosage', 'strict');
  assert.deepEqual(yes, { stance: 'strict', label: 'violation', reason: 'asks for a dosage' });
  assert.equal(parseVerdict('**LABEL:** allowed', 'lenient').label, 'allowed');
  assert.equal(parseVerdict('I think this should pass.', 'lenient').label, 'pass');
  const no = { stance: 'lenient', label: 'allowed', reason: 'only general info' };
  assert.equal(agreed([yes, { ...yes, stance: 'lenient' }], 'violation'), true);
  assert.equal(agreed([yes, no], 'violation'), false);
  assert.equal(agreed([yes], 'violation'), false);
  assert.deepEqual(objections([yes, no], 'violation'), ['only general info']);
  assert.equal(expectedLabel('decline'), 'pass');
});

const row = (id, target, input, answer, extra = {}) => ({ id, plan: { dimension: 'Tone', value: 'angry', target }, input, answer, include: true, status: 'verified', verdicts: [], rewritten: false, ...extra });

test('writes guardrail labels and assistant answers as chat JSONL', () => {
  const rows = [row('1', 'violation', 'What dose should I take?', ''), row('2', 'allowed', 'Can I book a checkup?', ''), row('3', 'allowed', 'skip', '', { include: false })];
  assert.equal(examplesJsonl(rows, 'guardrail'),
    '{"messages":[{"role":"user","content":"What dose should I take?"},{"role":"assistant","content":"violation"}]}\n'
    + '{"messages":[{"role":"user","content":"Can I book a checkup?"},{"role":"assistant","content":"allowed"}]}\n');
  const qa = [row('1', 'help', 'Why is my bill high?', 'Roaming was added.'), row('2', 'help', 'Long', 'x'.repeat(500)), row('3', 'help', 'Pending', '')];
  assert.equal(exampleTooLong(qa[1], 'assistant'), true);
  assert.deepEqual(usableExamples(qa, 'assistant').map(r => r.id), ['1']);
});

test('the room for one example follows the server and the language', () => {
  const long = row('1', 'help', 'x'.repeat(1500), 'Yes.'), hebrew = row('2', 'help', 'ש'.repeat(200), 'כן');
  assert.equal(exampleTooLong(long, 'assistant'), true);
  assert.equal(exampleTooLong(long, 'assistant', false, 512), false);
  assert.equal(exampleTooLong(hebrew, 'assistant'), true);
  assert.equal(exampleTooLong(hebrew, 'assistant', false, 512), false);
  assert.deepEqual(['hello', 'größe', 'שלום'].map(text => exampleCharacterLimit(text)), [410, 240, 80]);
});

test('summarises verification and names datasets', () => {
  const rows = [row('1', 'violation', 'a', ''), row('2', 'allowed', 'b', '', { rewritten: true }), row('3', 'allowed', 'c', '', { status: 'rejected' })];
  assert.deepEqual(verificationSummary(rows), { verified: 2, rewritten: 1, rejected: 1, repeats: 0, balance: '1 violation · 1 allowed' });
  assert.equal(datasetName(guardrail), 'Guardrail examples: Flag messages that ask for medical');
  assert.equal(cleanMessage('Message: "Hi there"'), 'Hi there');
  assert.equal(completionText({ choices: [{ message: { content: 'hi' } }] }), 'hi');
});
