import test from 'node:test';
import assert from 'node:assert/strict';
import { deployIntent, deploymentSnippet, historyLabel, nameProblem, suggestedName } from '../src/api/deployments.ts';
import { versionModels } from '../src/api/inference.ts';
import { connectionSnippet, onlyThisComputer } from '../src/api/connect-apps.ts';
import { askOnce } from '../src/api/inference.ts';
import { chatModels } from '../src/api/first-run.ts';

const live = { name: 'support-bot', model_version_id: 'v1', model_name: 'Support tuned', revision_no: 3 };

test('names follow the server rule and suggestions are valid', () => {
  for (const good of ['support-bot', 'a', 'v2']) assert.equal(nameProblem(good), '');
  assert.match(nameProblem(''), /Name the deployment/);
  assert.match(nameProblem('Support Bot'), /lowercase/);
  assert.match(nameProblem('-x'), /lowercase/);
  assert.match(nameProblem('0190f3c2-7a1b-7c3d-8e4f-1234567890ab'), /not a model ID/);
  assert.equal(suggestedName('Support bot · v2!'), 'support-bot-v2');
  assert.equal(suggestedName(''), 'my-model');
  assert.equal(nameProblem(suggestedName('x'.repeat(80))), '');
});

test('the button says what deploy will do', () => {
  assert.equal(deployIntent(undefined, 'v2').label, 'Deploy');
  assert.equal(deployIntent(live, 'v1').label, 'Save settings');
  const replace = deployIntent(live, 'v2');
  assert.equal(replace.label, 'Replace v3');
  assert.match(replace.detail, /support-bot serves Support tuned v3 now.*roll back/);
});

test('snippets call the deployment name, and the Playground keeps version entries only', () => {
  const python = deploymentSnippet('python', 'https://anvil.test/api/v1/inference', live);
  assert.match(python, /model="support-bot"/);
  assert.match(python, /<your-modelanvil-api-key>/);
  assert.match(deploymentSnippet('curl', 'https://anvil.test/api/v1/inference', live, 'sk-1'), /"model":"support-bot".*\n?/s);
  const models = [{ id: 'support-bot', deployment: { name: 'support-bot' }, devices: ['cpu'] }, { id: 'v1', devices: ['cpu'] }];
  assert.deepEqual(versionModels(models).map(m => m.id), ['v1']);
  assert.deepEqual(chatModels(models).map(m => m.id), ['v1']);
  assert.equal(historyLabel({ action: 'rollback', model_name: 'Base', revision_no: 1 }), 'Rolled back to Base v1');
  assert.equal(historyLabel({ action: 'deploy', model_name: 'Bot', revision_no: 2, chosen_by: 'person', unproven: 'too_few_cases' }),
    'Deployed Bot v2, chosen by a person: the blind test had too few cases to tell');
});

test('a sample request asks the way the blind test did', () => {
  const request = { example: "It's \"broken\"", max_tokens: 96, temperature: 0 };
  const python = deploymentSnippet('python', 'http://127.0.0.1:1/api/v1/inference', live, 'k', request);
  assert.match(python, /"content": "It's \\"broken\\""/);
  assert.match(python, /max_tokens=96,\n {4}temperature=0,/);
  const body = JSON.parse(/ -d '(.*)'$/s.exec(deploymentSnippet('curl', 'http://127.0.0.1:1/api/v1/inference', live, 'k', request))[1].replaceAll("'\\''", "'"));
  assert.deepEqual(body, { model: 'support-bot', messages: [{ role: 'user', content: request.example }], max_tokens: 96, temperature: 0 });
  assert.doesNotMatch(connectionSnippet('python', { baseUrl: 'x', model: { id: 'a', name: 'a' } }), /temperature/);
});

test('an address on this computer is told apart from a server', () => {
  for (const here of ['http://localhost:5190', 'http://127.0.0.1:8000', 'http://[::1]:80']) assert.equal(onlyThisComputer(here), true, here);
  for (const server of ['https://anvil.example.com', 'http://192.168.1.4:8000', 'http://localhost.example.com']) assert.equal(onlyThisComputer(server), false, server);
});

test('one question gets one answer and the version that gave it', async () => {
  const version = '0190f3c2-7a1b-7c3d-8e4f-1234567890ab', calls = [];
  const reply = (headers = {}) => async (_, init) => { calls.push(JSON.parse(init.body)); return Response.json({ choices: [{ message: { content: 'billing' } }] }, { headers }); };
  const ask = { model: 'support-bot', message: 'hi', max_tokens: 64, temperature: 0 };
  assert.deepEqual(await askOnce('key', ask, undefined, reply({ 'X-ModelAnvil-Deployment': `support-bot; model=${version}` })), { text: 'billing', servedBy: version });
  assert.deepEqual(await askOnce('key', { ...ask, model: version }, undefined, reply()), { text: 'billing', servedBy: version });
  assert.deepEqual(calls[0], { model: 'support-bot', max_tokens: 64, temperature: 0, messages: [{ role: 'user', content: 'hi' }] });
  await assert.rejects(askOnce('key', ask, undefined, async () => Response.json({ error: { message: 'Busy.' } }, { status: 400 })), /Busy/);
});
