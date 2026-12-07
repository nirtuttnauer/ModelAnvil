import test from 'node:test';
import assert from 'node:assert/strict';
import { SIGN_OFF, STARTER_DATASETS, voiceStarter, voiceStarterCsv } from '../src/api/starter-datasets.ts';

test('voice starter has 30 distinct, short examples that all end with the sign-off', () => {
  assert.equal(voiceStarter.length, 30);
  assert.equal(new Set(voiceStarter.map(row => row.prompt)).size, 30);
  assert.equal(new Set(voiceStarter.map(row => row.group_id)).size, 30);
  for (const row of voiceStarter) {
    assert.ok(row.response.endsWith(` ${SIGN_OFF}`));
    // The guided runtime refuses examples over 128 tokens; stay far below with a character budget.
    assert.ok(row.prompt.length + row.response.length < 160, row.prompt);
  }
});

test('voice starter CSV has a header and one quoted row per example', () => {
  const lines = voiceStarterCsv().trim().split('\n');
  assert.equal(lines[0], 'prompt,response,group_id');
  assert.equal(lines.length, 31);
  assert.ok(lines.slice(1).every(line => /^".*","[^"]*Happy forging!","voice-\d+"$/.test(line)));
});

test('every starter dataset produces a CSV with a prompt/response header', () => {
  assert.deepEqual(STARTER_DATASETS.map(s => s.id), ['voice', 'classification']);
  for (const starter of STARTER_DATASETS) {
    assert.ok(starter.csv().startsWith('prompt,response,group_id\n'));
    assert.ok(starter.filename.endsWith('.csv'));
  }
});
