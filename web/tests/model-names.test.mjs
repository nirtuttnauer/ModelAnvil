import test from 'node:test';
import assert from 'node:assert/strict';
import { readdirSync, readFileSync } from 'node:fs';
import { join, relative } from 'node:path';
import { pickedModel, shownBuild, shownModel, shownRevision } from '../src/api/model-names.ts';
import { deployIntent, historyLabel } from '../src/api/deployments.ts';

const TECHNICAL = 'smollm2-gpu-sft-a83fc687-c592-44bf-a7ff-dc114baa4773';
const built = { name: 'support-sorter', version: 2, made_at: null };

test('a built model is shown by its own name and version', () => {
  assert.equal(shownModel({ name: TECHNICAL, built_version: built }), 'support-sorter, version 2');
  assert.equal(shownRevision({ model_name: TECHNICAL, revision_no: 1, built_version: built }), 'support-sorter, version 2');
  assert.deepEqual(pickedModel({ model_name: TECHNICAL, revision_no: 1, built_version: built }), { name: 'support-sorter, version 2', revision: undefined });
  assert.equal(historyLabel({ action: 'rollback', model_name: TECHNICAL, revision_no: 1, built_version: built }), 'Rolled back to support-sorter, version 2');
  assert.equal(deployIntent({ name: 'live', model_version_id: 'x', model_name: TECHNICAL, revision_no: 1, built_version: built }, 'y').label, 'Replace version 2');
});

test('two models with one name also say when each was made, not an ID', () => {
  const twin = shownModel({ name: TECHNICAL, built_version: { ...built, made_at: '2026-12-28T10:00:00Z' } });
  assert.match(twin, /^support-sorter, version 2, made .*2026/);
  assert.doesNotMatch(twin, /a83fc687/);
});

test('a plain training run keeps its readable name', () => {
  assert.equal(shownModel({ name: TECHNICAL }), 'SmolLM2 fine-tune · a83fc687');
  assert.equal(shownRevision({ model_name: 'my-run', revision_no: 3 }), 'my-run · r3');
  assert.equal(shownModel({}), '');
});

// Every place that shows a model goes through api/model-names.ts. These lines use the technical name for something else.
const ALLOWED = [
  /^api\/model-names\.ts: /, /^api\/chat-input\.ts: /,
  /setup-readiness\.ts: /,                     // a registered starting model during setup
  /models\.ts: .*version\.model_name === model\.name/, // matching, not showing
  /failure-inbox\.ts: /,                        // the default name of a new test set follows the name apps call
  /built_version/,                              // the technical name beside, or as a fallback for, the shown one
];
test('no screen shows a model by its technical name directly', () => {
  const root = new URL('../src', import.meta.url).pathname, found = [];
  const walk = dir => readdirSync(dir, { withFileTypes: true }).forEach(entry => {
    const path = join(dir, entry.name);
    if (entry.isDirectory()) { if (!['stories', 'i18n'].includes(entry.name)) walk(path); return; }
    if (!/\.tsx?$/.test(entry.name)) return;
    readFileSync(path, 'utf8').split('\n').forEach(line => {
      if (/^\s*(\/\/|\*|\/\*\*)/.test(line)) return;
      if (/\.(model_name|candidate_label|candidate_name|baseline_name)\b|modelDisplayName\(/.test(line)) found.push(`${relative(root, path)}: ${line.trim()}`);
    });
  });
  assert.deepEqual(found.filter(line => !ALLOWED.some(rule => rule.test(line))).map(line => line.slice(0, 200)), []);
});

test('two models with one name say when each build started, and versions of one model do not', () => {
  const build = (id, version, name = 'refund-check') => ({ name: 'x', created_at: '2026-12-27T10:00:00Z', model: { id, name, version } });
  const one = build('a', 1), next = build('a', 2), other = build('b', 1, 'Refund-Check');
  assert.equal(shownBuild(one, [one, next]), 'refund-check, version 1');
  assert.match(shownBuild(one, [one, next, other]), /^refund-check, version 1, made .*2026/);
});
