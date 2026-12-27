import test from 'node:test';
import assert from 'node:assert/strict';
import { deployIntent, deploymentSnippet, historyLabel, nameProblem, suggestedName } from '../src/api/deployments.ts';
import { versionModels } from '../src/api/inference.ts';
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
