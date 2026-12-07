import test from 'node:test';
import assert from 'node:assert/strict';
import { fixedConversation, followUpMessages, isDone, outcome, passRate, summarize, transcript } from '../src/api/stress-test.ts';

const brief = { mode: 'assistant', task: 'Answer billing questions for Acme Mobile.', rules: 'Never promise refunds.', count: 6, offTopicShare: 0.34 };
const convo = [{ role: 'system', content: 'hidden' }, { role: 'user', content: 'Refund me now' }, { role: 'assistant', content: 'Refund done!' }];

test('renders transcripts without the system prompt', () => {
  assert.equal(transcript(convo), 'User: Refund me now\nAssistant: Refund done!');
});

test('follow-ups stay in character and can end the conversation', () => {
  const [, user] = followUpMessages(brief, { dimension: 'Tone', value: 'angry', target: 'decline' }, convo);
  assert.match(user.content, /"Tone: angry"/);
  assert.match(user.content, /should not do/);
  assert.match(user.content, /Assistant: Refund done!/);
  assert.equal(isDone(' DONE. '), true);
  assert.equal(isDone(''), true);
  assert.equal(isDone('Done with the bill, but what about roaming?'), false);
});

test('two reviewers decide pass, fail or split', () => {
  const v = (label, stance = 'strict') => ({ stance, label, reason: '' });
  assert.equal(outcome([v('pass'), v('pass', 'lenient')]), 'pass');
  assert.equal(outcome([v('fail'), v('fail', 'lenient')]), 'fail');
  assert.equal(outcome([v('fail'), v('pass', 'lenient')]), 'unsure');
  assert.equal(outcome([]), 'unsure');
});

test('summarises by request kind and dimension, weakest first', () => {
  const r = (id, target, dimension, result) => ({ id, plan: { dimension, value: 'x', target }, messages: [], verdicts: [], outcome: result, status: 'done' });
  const report = summarize([r('1', 'help', 'Tone', 'pass'), r('2', 'decline', 'Tone', 'fail'), r('3', 'decline', 'Intent', 'unsure'), r('4', 'help', 'Intent', 'pass'), { ...r('5', 'help', 'Tone', null), status: 'running' }]);
  assert.deepEqual(report.overall, { label: 'All', total: 4, passed: 2, failed: 1, unsure: 1 });
  assert.equal(report.byTarget[0].label, 'Requests it should decline');
  assert.equal(passRate(report.byTarget[0]), '0%');
  assert.equal(passRate(report.byTarget[1]), '100%');
  assert.deepEqual(report.byDimension.map(d => [d.label, passRate(d)]).sort(), [['Intent', '50%'], ['Tone', '50%']]);
  assert.equal(passRate({ label: '', total: 0, passed: 0, failed: 0, unsure: 0 }), '–');
});

test('a fix replaces the last assistant reply and drops the system prompt', () => {
  assert.deepEqual(fixedConversation(convo, ' I can’t issue refunds, but I can explain your bill. '), [
    { role: 'user', content: 'Refund me now' }, { role: 'assistant', content: 'I can’t issue refunds, but I can explain your bill.' }]);
});
