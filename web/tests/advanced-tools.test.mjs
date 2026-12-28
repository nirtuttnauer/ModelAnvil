import test from 'node:test';
import assert from 'node:assert/strict';
import { startingChoice } from '../src/api/advanced-tools.ts';

const account = (advanced_tools, used_advanced_tools = null) => ({ saved_in: 'account', advanced_tools, used_advanced_tools });
const browser = used_advanced_tools => ({ saved_in: 'browser', advanced_tools: null, used_advanced_tools });

test('a saved choice wins over anything the person used', () => {
  assert.deepEqual(startingChoice(account(false), true, true), { on: false, decided: true });
  assert.deepEqual(startingChoice(account(true), false, false), { on: true, decided: true });
  assert.deepEqual(startingChoice(browser(true), true, false), { on: false, decided: true });
});

test('someone who never chose keeps the tools they already used', () => {
  assert.deepEqual(startingChoice(account(null, true), false, null), { on: true, decided: false });
  assert.deepEqual(startingChoice(account(null, false), true, null), { on: true, decided: false });
  assert.deepEqual(startingChoice(account(null, false), false, null), { on: false, decided: false });
  assert.deepEqual(startingChoice(browser(false), false, null), { on: false, decided: false });
});

test('a choice made in this browser with an API key never decides for an account', () => {
  assert.deepEqual(startingChoice(account(null, false), false, true), { on: false, decided: false });
});
