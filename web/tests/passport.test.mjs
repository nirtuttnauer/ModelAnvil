import test from 'node:test';
import assert from 'node:assert/strict';
import { headlineScore, lineageChain, passportFileName, passportPath, publicCardUrl, verdictTone } from '../src/api/passport.ts';

test('file names match the API and never carry path characters', () => {
  assert.equal(passportFileName({ model: { name: 'triage', version: 2 } }, 'json'), 'triage-r2.passport.json');
  assert.equal(passportFileName({ model: { name: '../a b/c', version: 1 } }, 'md'), 'a-b-c-r1.passport.md');
});

test('the headline score is the overall metric with the matching baseline value', () => {
  const evaluation = { metrics: [{ key: 'f1', slice: 'hard', value: 0.4 }, { key: 'accuracy', slice: 'all', value: 0.9 }],
    baseline_metrics: [{ key: 'accuracy', slice: 'all', value: 0.5 }] };
  assert.deepEqual(headlineScore(evaluation), { key: 'accuracy', value: 0.9, baseline: 0.5 });
  assert.deepEqual(headlineScore({ metrics: [{ key: 'f1', slice: 'hard', value: 0.4 }], baseline_metrics: [] }), { key: 'f1', value: 0.4, baseline: null });
  assert.equal(headlineScore({ metrics: [], baseline_metrics: [] }), null);
});

test('lineage reads oldest first without changing the passport', () => {
  const passport = { lineage: [{ model: 'triage r2' }, { model: 'triage r1' }, { model: 'SmolLM2 r1' }] };
  assert.deepEqual(lineageChain(passport).map(step => step.model), ['SmolLM2 r1', 'triage r1', 'triage r2']);
  assert.equal(passport.lineage[0].model, 'triage r2');
});

test('paths encode the run id and only add the options asked for', () => {
  assert.equal(passportPath('a/b'), '/api/v1/training-runs/a%2Fb/passport/');
  assert.equal(passportPath('r1', { as: 'markdown', download: '1' }), '/api/v1/training-runs/r1/passport/?as=markdown&download=1');
});

test('exchange listings put models to reuse first, then ones in use, then your own', async () => {
  const { orderListings } = await import('../src/api/passport.ts');
  const row = (id, mine, adopted_here, listed_at) => ({ id, mine, adopted_here, listed_at });
  const ordered = orderListings([row('own', true, false, '2026-12-03'), row('used', false, true, '2026-12-04'), row('old', false, false, '2026-12-01'), row('new', false, false, '2026-12-02')]);
  assert.deepEqual(ordered.map(item => item.id), ['new', 'old', 'used', 'own']);
});

test('only scores ModelAnvil reproduced itself read as good news', () => {
  assert.equal(verdictTone('checked'), 'success');
  assert.equal(verdictTone('differs'), 'error');
  assert.equal(verdictTone('checking'), 'info');
  assert.equal(verdictTone('partly_checked'), 'caution');
  assert.equal(verdictTone('unchecked'), 'neutral');
  assert.equal(verdictTone(null), 'neutral');
});

test('the public card link is the markdown view of the public listing', () => {
  assert.equal(publicCardUrl({ url: '/api/v1/public/models/abc/' }), '/api/v1/public/models/abc/?as=markdown');
  assert.equal(publicCardUrl({ url: null }), null);
});
