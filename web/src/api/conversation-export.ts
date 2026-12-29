/** Render a conversation as Markdown so a team can paste it into docs or a repository. No React. */

import { t } from '../i18n/index.ts';

export interface ExportedMessage { role: string; content: string }

const speaker = (role: string) => role === 'user' ? t('chat.you') : role === 'assistant' ? t('chat.assistant') : role === 'system' ? t('chat.system') : role;

/** A title, then one bold speaker line and the message body per turn. */
export function conversationMarkdown(conversation: { title?: string } | null, messages: ExportedMessage[]): string {
  const title = (conversation?.title || '').trim() || t('play.export.title');
  const lines = [`# ${title}`, ''];
  for (const message of messages) {
    lines.push(`**${speaker(message.role)}**`, '', (message.content || '').trimEnd(), '');
  }
  return lines.join('\n').trimEnd() + '\n';
}
