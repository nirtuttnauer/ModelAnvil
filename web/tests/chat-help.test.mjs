import test from 'node:test';
import assert from 'node:assert/strict';
import { helpTopics, playgroundSkills } from '../src/api/chat-help.ts';

test('base completion models get continuation guidance and chat models get conversation guidance', () => {
  const base = helpTopics({ format: 'safetensors', chat_template: '' });
  assert.deepEqual(base.map(topic => topic.id), ['continue', 'plain', 'sample']);
  assert.match(base[0].body, /continues text/);
  const chat = helpTopics({ format: 'safetensors', chat_template: '{{ messages }}' });
  assert.deepEqual(chat.map(topic => topic.id), ['chat', 'compare', 'save']);
  assert.deepEqual(helpTopics(undefined).map(topic => topic.id), ['choose']);
  assert.deepEqual(helpTopics({ format: 'vision', chat_template: '' }).map(topic => topic.id), ['chat', 'compare', 'save']);
});

test('playground skills are stable and describe the surfaces they open', () => {
  assert.deepEqual(playgroundSkills().map(skill => skill.id), ['chat', 'compare', 'tools', 'documents']);
  assert.match(playgroundSkills({ baseCompletion: true }).find(skill => skill.id === 'compare').description, /base it came from/);
  assert.match(playgroundSkills().find(skill => skill.id === 'compare').description, /trained model and its base/);
});
