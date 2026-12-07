import test from 'node:test';
import assert from 'node:assert/strict';
import { contributionSummary, installAllBundled, installBundled, panelDocument, panelResize, pluginMetricValue, presetDraft, sampleArguments, scorerLabel, scorerRequest, setPluginEnabled } from '../src/api/plugins.ts';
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

test('training presets fill the Fine-tune draft and never pick a method the mode cannot run', async () => {
  const preset = { id: 'laptop-qlora', name: 'Laptop QLoRA', description: 'x', recipe: 'qlora_adapter', steps: 300, learning_rate: 0.0002, validation_interval: 25 };
  assert.deepEqual(presetDraft(preset, 'worker'), {
    fields: { preset: 'custom', steps: '300', recipe: 'qlora_adapter', learningRate: '0.0002', validationInterval: '25' }, unsupported: false });
  const synthetic = presetDraft(preset, 'simulation');
  assert.equal(synthetic.unsupported, true);
  assert.equal(synthetic.fields.recipe, undefined);
  assert.equal(presetDraft({ ...preset, recipe: 'full_sft', seed: 7, learning_rate: undefined }, 'simulation').fields.seed, '7');
  assert.equal(contributionSummary({ tools: [], recipes: [], metrics: [], panels: [{}], training_presets: [{}, {}], permissions: [] }), '2 training presets · 1 panel');
  const calls = await capture(() => installAllBundled('token'));
  assert.deepEqual(calls.map(c => [c.method, c.url]), [['POST', '/api/v1/plugins/install-all/']]);
});

test('pluginKind picks what a plugin mostly adds', async () => {
  const { pluginKind } = await import('../src/api/plugins.ts');
  const review = (over) => ({ tools: [], recipes: [], metrics: [], panels: [], training_presets: [], permissions: [], ...over });
  assert.equal(pluginKind(review({ metrics: [{}, {}] , panels: [{}] })), 'metrics');
  assert.equal(pluginKind(review({ tools: [{}, {}], recipes: [{}] })), 'tools');
  assert.equal(pluginKind(review({ training_presets: [{}] })), 'training');
  assert.equal(pluginKind(review({ panels: [{}, {}] })), 'recipes');
  assert.equal(pluginKind(review({ tools: [{}], metrics: [{}] })), 'tools');
});
