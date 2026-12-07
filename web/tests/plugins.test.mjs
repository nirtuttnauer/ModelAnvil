import test from 'node:test';
import assert from 'node:assert/strict';
import { contributionSummary, installBundled, panelDocument, panelResize, pluginMetricValue, sampleArguments, scorerLabel, scorerRequest, setPluginEnabled } from '../src/api/plugins.ts';
import { describeCall, ruleLabel } from '../src/api/tool-approvals.ts';

async function capture(run) {
  const original = globalThis.fetch, calls = [];
  globalThis.fetch = async (input, init = {}) => { calls.push({ url: String(input), method: init.method || 'GET', body: init.body }); return Response.json({}); };
  try { await run(); } finally { globalThis.fetch = original; }
  return calls;
}

test('panel documents put the content policy before any plugin markup', () => {
  const csp = "default-src 'none'; script-src 'unsafe-inline'";
  const html = panelDocument('<!doctype html><html><head><title>x</title><script>1</script></head><body></body></html>', csp);
  assert.ok(html.indexOf('Content-Security-Policy') < html.indexOf('<script>'));
  assert.match(html, /<head><meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'">/);
  const bare = panelDocument('<p>hello</p>', csp);
  assert.match(bare, /^<!doctype html><html><head><meta http-equiv="Content-Security-Policy"/);
  assert.match(panelDocument('<head lang="en"></head>', 'a"b'), /content="a&quot;b"/);
});

test('panels may only ask to resize, within bounds', () => {
  assert.equal(panelResize({ type: 'modelanvil:resize', height: 420.4 }), 420);
  assert.equal(panelResize({ type: 'modelanvil:resize', height: 5000 }), 800);
  assert.equal(panelResize({ type: 'modelanvil:resize', height: 1 }), 120);
  assert.equal(panelResize({ type: 'modelanvil:navigate', href: 'https://example.com' }), null);
  assert.equal(panelResize({ type: 'modelanvil:resize', height: 'tall' }), null);
  assert.equal(panelResize(null), null);
});

test('plugin metrics are requested by id and shown by their frozen name', () => {
  assert.deepEqual(scorerRequest(pluginMetricValue('qa-metrics', 'token_f1')), { scorer_type: 'plugin_metric', scorer_config: { plugin: 'qa-metrics', metric: 'token_f1' } });
  assert.deepEqual(scorerRequest('exact_match'), { scorer_type: 'exact_match' });
  assert.deepEqual(scorerRequest('plugin:../x/y'), { scorer_type: 'plugin:../x/y' });
  assert.equal(scorerLabel('plugin_metric', { plugin: 'qa-metrics', plugin_version: '1.0.0', metric: { name: 'Token F1' } }), 'Token F1 (qa-metrics 1.0.0)');
  assert.equal(scorerLabel('substring'), 'Expected text appears in output');
});

test('tool approvals name the plugin a call comes from', () => {
  assert.equal(describeCall({ id: 'c', name: 'count_words', arguments: {}, kind: 'plugin', target: 'text-toolkit' }), 'Run count_words from the text-toolkit plugin in the offline sandbox');
  assert.equal(ruleLabel({ id: 1, binding: 'plugin:text-toolkit', tool_name: 'count_words', created_at: '' }, {}), 'count_words · text-toolkit plugin');
});

test('summaries, sample arguments and install calls', async () => {
  assert.equal(contributionSummary({ tools: [{}, {}], recipes: [{}], metrics: [], panels: [], permissions: [] }), '2 tools · 1 recipe');
  assert.deepEqual(sampleArguments({ type: 'object', properties: { text: { type: 'string' }, ignore_case: { type: 'boolean' }, n: { type: 'integer' } }, required: ['text', 'n'] }),
    { text: 'ModelAnvil plugins run offline. Version 1 adds 3 examples.', n: 1 });
  const calls = await capture(async () => { await installBundled('token', 'qa-metrics'); await setPluginEnabled('token', 'qa-metrics', false); });
  assert.deepEqual(calls.map(c => [c.method, c.url.replace(/^.*\/api/, '/api'), c.body]), [
    ['POST', '/api/v1/plugins/install/', '{"bundled":"qa-metrics"}'],
    ['POST', '/api/v1/plugins/qa-metrics/disable/', undefined],
  ]);
});
