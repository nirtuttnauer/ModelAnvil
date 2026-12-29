import test from 'node:test';
import assert from 'node:assert/strict';
import { timelineText, whoText } from '../src/api/model-timeline.ts';
import { setLocale } from '../src/i18n/index.ts';

const dana = { kind: 'person', name: 'Dana', agent: '' }, at = '2026-12-28T10:00:00Z';
const made = { at, kind: 'made', version: 2, examples: 130, examples_added: 30, corrections: 2, test: { name: 'Mail', version: 1 }, score: { passed: 34, cases: 40 }, compared: null, test_changed: null };
const live = { at, kind: 'live', how: 'deploy', version: 2, name: null, who: dana, from: { version: 1, name: null }, why: { code: 'chosen' } };
const all = entry => { const { title, lines, gap } = timelineText(entry); return [title, ...lines, gap ?? ''].join('\n'); };

test('every live change says who, from which version and why', () => {
  assert.deepEqual(timelineText(live), { title: 'Version 2 went live', lines: ['By Dana. Before that, apps got: Version 1.', 'Why: chosen by hand. No other reason was recorded.'], gap: null });
  const codes = [['passed'], ['unproven', 'too_few_cases'], ['compared', 'better'], ['compared', 'worse'], ['compared', 'no_clear_difference'], ['rollback'], ['trial'], ['improved'], ['start']];
  for (const how of ['deploy', 'rollback', 'canary', 'start']) for (const [code, outcome] of codes) for (const who of [dana, null]) for (const from of [null, live.from, { version: null, name: null }]) {
    const text = timelineText({ ...live, how, who, from, why: { code, outcome, against: 1 } });
    assert.equal(text.lines.length, 2);
    assert.match(text.lines[0], /^By \S/);
    assert.match(text.lines[1], /^Why: /);
    assert.doesNotMatch(all({ ...live, how, who, from, why: { code, outcome, against: 1 } }), /undefined|null|\{|timeline\./);
  }
  assert.match(timelineText({ ...live, why: { code: 'compared', outcome: 'worse', against: 1 } }).lines[1], /although it did worse than version 1/);
});

test('scores are set side by side only on the same test, and a new test is a break without a figure from before', () => {
  assert.match(all({ ...made, compared: { version: 1, passed: 30 } }), /34 of 40 right\. On the same questions, version 1 got 30 right\./);
  for (const test_changed of ['yes', 'unknown']) {
    const text = timelineText({ ...made, test_changed });
    assert.match(text.gap, /cannot be compared/);
    assert.doesNotMatch(text.lines.join(' '), /same questions|version 1 got|better/);
  }
  assert.equal(timelineText(made).gap, null);
});

test('a version without a score, and one whose text was removed, promise no improvement', () => {
  assert.deepEqual(timelineText({ ...made, examples: null, examples_added: 0, corrections: 0, test: null, score: null }).lines, ['It has no test result.']);
  const improved = { ...live, version: null, name: 'sorter-b', why: { code: 'improved' }, learned: { examples: 90, corrections: 3, scores: null } };
  assert.deepEqual(timelineText(improved).lines.slice(2), ['Learned from 90 examples. 3 corrections were used.']);
  assert.match(all({ ...improved, learned: { ...improved.learned, scores: { after: 0.9, base: 0.6, cases: 40 } } }), /90% right\. The model it started from got 60% on the same questions\./);
});

test('a deleted version is not called another model', () => {
  const gone = { version: null, name: null, deleted: true };
  assert.equal(timelineText({ ...live, ...gone }).title, 'A version that was deleted went live');
  assert.equal(timelineText({ ...live, from: gone }).lines[0], 'By Dana. Before that, apps got: A version that was deleted.');
});

test('a model without history has one clear entry', () => {
  assert.deepEqual(timelineText({ at, kind: 'created', who: dana }), { title: 'This model was started', lines: ['By Dana.'], gap: null });
  assert.deepEqual(timelineText({ at, kind: 'created', who: null }).lines, []);
});

test('who is a person, their agent, a key or ModelAnvil', () => {
  assert.deepEqual([{ ...dana, agent: 'Claude' }, { ...dana, name: '' }, { kind: 'key', name: 'nightly', agent: '' }, { kind: 'automatic', name: '', agent: '' }].map(whoText),
    ['Dana through Claude', 'a person without a name in their profile', 'the key "nightly"', 'ModelAnvil itself']);
});

test('the sentences are complete in every language', () => {
  for (const locale of ['he', 'es', 'de']) {
    setLocale(locale);
    for (const entry of [live, { ...made, compared: { version: 1, passed: 30 }, test_changed: 'yes' }, { at, kind: 'created', who: null }]) assert.doesNotMatch(all(entry), /\{|undefined|timeline\.|By |Why/);
  }
  setLocale('en');
});
