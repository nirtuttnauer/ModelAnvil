/** Render a conversation as Markdown so a team can paste it into docs or a repository. No React. */

export interface ExportedMessage { role: string; content: string }

const SPEAKER: Record<string, string> = { user: 'You', assistant: 'Assistant', system: 'System' };

/** A title, then one bold speaker line and the message body per turn. */
export function conversationMarkdown(conversation: { title?: string } | null, messages: ExportedMessage[]): string {
  const title = (conversation?.title || '').trim() || 'ModelAnvil conversation';
  const lines = [`# ${title}`, ''];
  for (const message of messages) {
    lines.push(`**${SPEAKER[message.role] ?? message.role}**`, '', (message.content || '').trimEnd(), '');
  }
  return lines.join('\n').trimEnd() + '\n';
}
