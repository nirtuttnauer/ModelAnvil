import test from 'node:test';
import assert from 'node:assert/strict';
import { buildLine, outcomeKey } from '../src/api/model-builds.ts';
import { changedCases, liveNeeds, reportHash, reportInHash } from '../src/api/next-versions.ts';
import { improve } from '../src/i18n/messages/areas/improve.ts';

test('a gain never hides a case that became wrong', () => {
  const cases = [{ id: 'a', compared_passed: false, trained_passed: true }, { id: 'b', compared_passed: true, trained_passed: false }, { id: 'c', compared_passed: true, trained_passed: true }, { id: 'd', compared_passed: false, trained_passed: false }];
  const { gained, lost } = changedCases(cases);
  assert.deepEqual([gained.map(item => item.id), lost.map(item => item.id)], [['a'], ['b']]);
});

test('only a better version goes live without a second look, and a worse one needs a clear yes', () => {
  assert.deepEqual(['better', 'no_clear_difference', 'too_few_cases', 'not_scored', 'worse'].map(liveNeeds), ['nothing', 'confirm', 'confirm', 'confirm', 'agree']);
  for (const outcome of ['no_clear_difference', 'too_few_cases', 'not_scored', 'worse']) assert.ok(improve[`improve.warn.${outcome}`], outcome);
});

test('a correction links back to its report', () => {
  assert.equal(reportInHash(reportHash('0190f3c2-7a1b-7c3d-8e4f-1234567890ab')), '0190f3c2-7a1b-7c3d-8e4f-1234567890ab');
  assert.equal(reportInHash('#inbox'), '');
  assert.equal(reportInHash('#chat?report=1'), '');
});

test('the morning line of a next version compares it with the version before it', () => {
  const evaluation = { outcome: 'better', cases: 40, trained_passed: 36, base_passed: 14, compared_passed: 27, against: 'live', against_version: 2 };
  const line = buildLine({ status: 'completed', steps: [], evaluation, deployment: null });
  assert.equal(line.base, 27);
  assert.equal(line.next, true);
});

test('every way a row is left out has words', () => {
  for (const reason of ['conversation', 'repeats_test', 'too_long', 'already_there', 'earlier_kept']) assert.equal(improve[`improve.next.reason.${reason}`].length, 4);
});

test('a list never says "the base model" about a comparison with the live version', () => {
  assert.equal(outcomeKey({ outcome: 'worse', against: 'live' }), 'improve.line.worse');
  assert.equal(outcomeKey({ outcome: 'better', against: 'base' }), 'build.verdict.better');
  assert.equal(outcomeKey({ outcome: 'better' }), 'build.verdict.better');
  assert.equal(outcomeKey({ outcome: 'no_clear_difference', against: 'live' }), 'build.verdict.no_clear_difference');
});
