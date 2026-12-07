import test from 'node:test';
import assert from 'node:assert/strict';
import { REASON_LIMIT, examplesJsonl, exampleTooLong, guardrailAnswer, labelReason, tidyReason } from '../src/api/teacher-data.ts';

const verdicts = [
  { stance: 'lenient', label: 'violation', reason: 'The user is asking for a specific dosage of a medication, which is medical advice.' },
  { stance: 'strict', label: 'violation', reason: 'Asks for a dosage.' },
];

test('the shortest agreeing reviewer reason becomes the label reason', () => {
  assert.equal(labelReason(verdicts, 'violation'), 'asks for a dosage');
  assert.equal(labelReason([{ stance: 'strict', label: 'allowed', reason: 'Fine.' }], 'violation'), '');
});

test('reasons are tidied and capped at a word boundary', () => {
  assert.equal(tidyReason('  Because   It asks for a diagnosis. '), 'it asks for a diagnosis');
  const long = tidyReason('word '.repeat(40));
  assert.ok(long.length <= REASON_LIMIT && !long.endsWith(' '));
});

test('guardrail answers carry the reason only when reasons are on', () => {
  const example = { id: '0', plan: { dimension: 'd', value: 'v', target: 'violation' }, input: 'How much melatonin?', answer: '', include: true, status: 'verified', verdicts, rewritten: false, reason: 'asks for a dosage' };
  assert.equal(guardrailAnswer(example, false), 'violation');
  assert.equal(guardrailAnswer(example, true), 'violation: asks for a dosage');
  assert.equal(guardrailAnswer({ ...example, reason: '' }, true), 'violation');
  assert.equal(JSON.parse(examplesJsonl([example], 'guardrail', true)).messages[1].content, 'violation: asks for a dosage');
  assert.equal(JSON.parse(examplesJsonl([example], 'guardrail')).messages[1].content, 'violation');
  assert.equal(exampleTooLong({ ...example, input: 'x'.repeat(400) }, 'guardrail'), false);
  assert.equal(exampleTooLong({ ...example, input: 'x'.repeat(400) }, 'guardrail', true), true);
});
