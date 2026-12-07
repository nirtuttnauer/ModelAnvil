import test from 'node:test';
import assert from 'node:assert/strict';
import { MAX_QUESTIONS, costPerRequest, formatMoney, formatRatio, median, parseGrade, parseQuestions, qualityKept, ratio, summarizeSide } from '../src/api/model-showdown.ts';

const attempt = (start, first, last, chunks, completion, prompt, total) => ({ text: 'x', timing: { startedAt: start, firstTokenAt: first, lastTokenAt: last, chunks }, completionTokens: completion, promptTokens: prompt, totalSeconds: total });

test('parses one question per line, stripping bullets and duplicates', () => {
  assert.deepEqual(parseQuestions('- How do I pay?\n\n2) Why two charges?\n• How do I pay?\n  Cancel plan  '), ['How do I pay?', 'Why two charges?', 'Cancel plan']);
  assert.equal(parseQuestions(Array.from({ length: 30 }, (_, i) => `q${i}`).join('\n')).length, MAX_QUESTIONS);
});

test('summarizes latency with medians and token counts with means', () => {
  assert.equal(median([3, 1, 2]), 2);
  assert.equal(median([1, 2, 3, 10]), 2.5);
  assert.equal(median([]), null);
  const rows = [
    { id: '0', question: 'a', status: 'done', small: attempt(0, 100, 1100, 20, 21, 10, 1.2) },
    { id: '1', question: 'b', status: 'done', small: attempt(0, 300, 1300, 40, 41, 30, 1.4) },
    { id: '2', question: 'c', status: 'done', small: { ...attempt(0, 0, 0, 0, 0, 0, 0), error: 'boom' } },
  ];
  const s = summarizeSide(rows, 'small');
  assert.equal(s.answered, 2);
  assert.equal(s.firstToken, 0.2);
  assert.equal(s.tokensPerSecond, 30);
  assert.equal(s.promptTokens, 20);
  assert.equal(s.outputTokens, 31);
  assert.equal(summarizeSide(rows, 'big').firstToken, null);
});

test('prices a request from average tokens', () => {
  const cost = costPerRequest({ answered: 1, firstToken: 1, tokensPerSecond: 1, totalSeconds: 1, promptTokens: 1000, outputTokens: 500 }, { input: 1, output: 4 });
  assert.equal(cost, 0.003);
  assert.equal(costPerRequest({ answered: 0, firstToken: null, tokensPerSecond: null, totalSeconds: null, promptTokens: null, outputTokens: null }, { input: 1, output: 1 }), null);
  assert.equal(formatMoney(0.003 * 100000), '$300.00');
  assert.equal(formatMoney(3000), '$3,000');
  assert.equal(formatMoney(0.0004), '$0.00040');
  assert.equal(formatMoney(0), '$0');
});

test('expresses speed as the small model relative to the big one', () => {
  assert.equal(formatRatio(ratio(0.2, 1, true)), '5.0× faster');
  assert.equal(formatRatio(ratio(120, 40, false)), '3.0× faster');
  assert.equal(formatRatio(ratio(2, 1, true)), '2.0× slower');
  assert.equal(formatRatio(ratio(1, 1, true)), 'About the same');
  assert.equal(formatRatio(ratio(null, 1, true)), '—');
});

test('reads the judge verdict and counts kept quality', () => {
  assert.deepEqual(parseGrade('KEPT\nCovers the same steps.'), { grade: 'kept', reason: 'Covers the same steps.' });
  assert.deepEqual(parseGrade('**WORSE**: misses the refund rule'), { grade: 'worse', reason: 'misses the refund rule' });
  assert.equal(parseGrade('Maybe').grade, null);
  assert.deepEqual(qualityKept([{ grade: 'kept' }, { grade: 'worse' }, { grade: null }, { grade: 'kept' }]), { kept: 2, graded: 3 });
});

test('misses are worse-graded rows with a usable big answer', async () => {
  const { missedRows, exampleFromMiss } = await import('../src/api/model-showdown.ts');
  const rows = [
    { id: '0', question: 'A?', status: 'done', grade: 'worse', big: { text: ' Big answer ', promptTokens: null, completionTokens: null, totalSeconds: 1 } },
    { id: '1', question: 'B?', status: 'done', grade: 'kept', big: { text: 'ok', promptTokens: null, completionTokens: null, totalSeconds: 1 } },
    { id: '2', question: 'C?', status: 'done', grade: 'worse', big: { text: '', promptTokens: null, completionTokens: null, totalSeconds: 1, error: 'failed' } },
  ];
  assert.deepEqual(missedRows(rows).map(r => r.id), ['0']);
  assert.deepEqual(exampleFromMiss(rows[0], 'Big model'), { messages: [{ role: 'user', content: 'A?' }, { role: 'assistant', content: 'Big answer' }], model_name: 'Big model', edited: false, conversation_id: null });
});

test('traffic questions are distinct recent user turns on one line', async () => {
  const { trafficQuestions } = await import('../src/api/model-showdown.ts');
  const ex = (...turns) => ({ messages: turns.map(([role, content]) => ({ role, content })) });
  const rows = [
    ex(['system', 'You are a helper.'], ['user', 'Where is my\norder?']),
    ex(['user', 'hi'], ['assistant', 'Hello!'], ['user', 'Can I change my plan?']),
    ex(['user', 'where is my order']),
    ex(['assistant', 'only an assistant turn']),
  ];
  assert.deepEqual(trafficQuestions(rows), ['Where is my order?', 'Can I change my plan?']);
  assert.deepEqual(trafficQuestions(rows, 1), ['Where is my order?']);
});
