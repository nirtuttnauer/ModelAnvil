import test from 'node:test';
import assert from 'node:assert/strict';
import { composeMessage, fitAttachments, messageParts, wrapperLength, estimateTokens } from '../src/api/chat-attachments.ts';

test('a message without attachments is unchanged', () => {
  assert.equal(composeMessage('Hello', []), 'Hello');
  assert.deepEqual(messageParts('Hello'), [{ kind: 'text', text: 'Hello' }]);
});

test('documents round-trip through the saved message text', () => {
  const content = composeMessage('What is the refund window?', [{ name: 'policy.pdf', text: 'Refunds take 5 days.\nShipping is free.', characters: 38 }, { name: 'faq.md', text: '# FAQ', characters: 5, truncated: true }]);
  assert.match(content, /^<document name="policy.pdf">\n/);
  assert.ok(content.endsWith('What is the refund window?'));
  assert.deepEqual(messageParts(content), [
    { kind: 'document', name: 'policy.pdf', truncated: false, text: 'Refunds take 5 days.\nShipping is free.' },
    { kind: 'document', name: 'faq.md', truncated: true, text: '# FAQ' },
    { kind: 'text', text: 'What is the refund window?' },
  ]);
});

test('names cannot break out of the wrapper', () => {
  const content = composeMessage('q', [{ name: 'a"b<c>.txt', text: 'x', characters: 1 }]);
  assert.equal(messageParts(content)[0].name, 'a_b_c_.txt');
});

test('an unclosed tag is shown as plain text', () => {
  const content = '<document name="x">\nno end';
  assert.deepEqual(messageParts(content), [{ kind: 'text', text: content }]);
});

test('documents are cut to fit the conversation budget and marked', () => {
  const docs = [{ name: 'a.txt', text: 'a'.repeat(100), characters: 100 }, { name: 'b.txt', text: 'b'.repeat(100), characters: 100 }];
  const overhead = wrapperLength('a.txt', true);
  const fitted = fitAttachments(docs, 150 + overhead * 2);
  assert.equal(fitted[0].text.length, 100); assert.equal(fitted[0].truncated, false);
  assert.equal(fitted[1].text.length, 50); assert.equal(fitted[1].truncated, true);
  assert.ok(composeMessage('', fitted).length <= 150 + overhead * 2);
  assert.equal(fitAttachments(docs, 0)[0].text, '');
});

test('token estimate rounds up', () => {
  assert.equal(estimateTokens(9), 3);
});
