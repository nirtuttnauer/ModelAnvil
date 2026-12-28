import test from 'node:test';
import assert from 'node:assert/strict';
import { hiddenMatches, matchScore, rankCommands } from '../src/components/shell/command-palette.ts';

const command = (group, label, extra = {}) => ({ id: `${group}:${label}`, group, label, run() {}, ...extra });

test('prefix beats word start beats substring beats subsequence', () => {
  const scores = ['fine', 'tune', 'ine-t', 'fntn'].map(q => matchScore(q, 'Fine-tune'));
  assert.ok(scores[0] > scores[1] && scores[1] > scores[2] && scores[2] > scores[3] && scores[3] > 0, scores.join(','));
  assert.equal(matchScore('zzz', 'Fine-tune'), 0);
});

test('empty query keeps Recent, then Actions, then Pages', () => {
  const ranked = rankCommands([command('Pages', 'Models'), command('Actions', 'Add a model'), command('Recent', 'Data Lab')], '');
  assert.deepEqual(ranked.map(item => item.group), ['Recent', 'Actions', 'Pages']);
});

test('typing hides Recent duplicates and ranks label matches over description matches', () => {
  const ranked = rankCommands([
    command('Recent', 'Logs & metrics'),
    command('Pages', 'Workflows', { description: 'Follow jobs and logs from queue to outcome.' }),
    command('Pages', 'Logs & metrics', { description: 'Live logs and latency.' }),
  ], 'logs');
  assert.deepEqual(ranked.map(item => item.label), ['Logs & metrics', 'Workflows']);
  assert.equal(ranked[0].group, 'Pages');
});

test('keywords find a page by its internal name', () => {
  const ranked = rankCommands([command('Pages', 'Fine-tune', { keywords: 'Training' }), command('Pages', 'Models')], 'training');
  assert.equal(ranked[0].label, 'Fine-tune');
});

test('descriptions match whole words or substrings, never scattered letters', () => {
  const ranked = rankCommands([command('Pages', 'Recipes', { description: 'Compose data recipes, preview them and publish runs.' }), command('Pages', 'Fine-tune')], 'tune');
  assert.deepEqual(ranked.map(item => item.label), ['Fine-tune']);
});

test('a search names hidden pages by real words only', () => {
  const hidden = [{ label: 'Evaluate', keywords: 'Evaluation benchmark' }, { label: 'Release gate', description: 'Accept or reject a version.' }, { label: 'Budgets' }];
  assert.deepEqual(hiddenMatches(hidden, 'evaluate'), ['Evaluate']);
  assert.deepEqual(hiddenMatches(hidden, 'accept'), ['Release gate']);
  assert.deepEqual(hiddenMatches(hidden, 'bdg'), [], 'letters in order are not a word');
  assert.deepEqual(hiddenMatches(hidden, ' '), []);
});
