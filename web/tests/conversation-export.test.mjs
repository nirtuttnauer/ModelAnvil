import test from 'node:test';
import assert from 'node:assert/strict';
import { conversationMarkdown } from '../src/api/conversation-export.ts';

test('a conversation exports as titled Markdown with speaker lines', () => {
  const markdown = conversationMarkdown({ title: 'Button review' }, [
    { role: 'user', content: 'How should a primary button look?' },
    { role: 'assistant', content: 'Accent colour, 12x16 padding, visible focus ring.' },
  ]);
  assert.equal(markdown, '# Button review\n\n**You**\n\nHow should a primary button look?\n\n**Assistant**\n\nAccent colour, 12x16 padding, visible focus ring.\n');
});

test('untitled conversations and unknown roles still render', () => {
  const markdown = conversationMarkdown(null, [{ role: 'tool', content: 'result' }]);
  assert.match(markdown, /^# ModelAnvil conversation/);
  assert.match(markdown, /\*\*tool\*\*\n\nresult/);
  assert.equal(conversationMarkdown(null, []), '# ModelAnvil conversation\n');
});
