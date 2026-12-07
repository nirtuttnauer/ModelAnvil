// Documents attached in chat travel inside the user message, wrapped in <document> tags,
// so saved conversations and exports keep exactly what the model saw.

export interface ChatAttachment { name: string; text: string; characters: number; truncated?: boolean }
export type MessagePart = { kind: 'text'; text: string } | { kind: 'document'; name: string; text: string; truncated: boolean };

export const CONVERSATION_CHARACTER_LIMIT = 32000;
export const ATTACHMENT_ACCEPT = '.pdf,.docx,.txt,.md,.csv,.json,.html,.yaml,.yml,.py,.js,.ts,.tsx,.jsx,.sql,.sh,.css,.go,.rs,.java,.c,.cpp,.h';

const OPEN = /<document name="([^"]*)"( truncated="true")?>\n/g;

function escapeName(name: string): string {
  return name.replace(/["<>\n]/g, '_').slice(0, 180);
}

function wrap(attachment: ChatAttachment): string {
  return `<document name="${escapeName(attachment.name)}"${attachment.truncated ? ' truncated="true"' : ''}>\n${attachment.text}\n</document>`;
}

/** Characters the wrappers add around a document, so budgets stay exact. */
export function wrapperLength(name: string, truncated = false): number {
  return wrap({ name, text: '', characters: 0, truncated }).length + 2;
}

/** Build the message text: documents first, then the question. */
export function composeMessage(prompt: string, attachments: ChatAttachment[]): string {
  if (!attachments.length) return prompt;
  return [...attachments.map(wrap), prompt.trim()].filter(Boolean).join('\n\n');
}

/**
 * Fit documents into the characters left in the conversation. Each document keeps its
 * start; anything cut is marked so the model and the person both know.
 */
export function fitAttachments(attachments: ChatAttachment[], available: number): ChatAttachment[] {
  let left = Math.max(0, available);
  return attachments.map(attachment => {
    const overhead = wrapperLength(attachment.name, true);
    const room = Math.max(0, left - overhead);
    const text = attachment.text.length > room ? attachment.text.slice(0, room) : attachment.text;
    left -= text.length + overhead;
    return { ...attachment, text, truncated: !!attachment.truncated || text.length < attachment.text.length };
  });
}

/** Split a saved user message back into its question and attached documents. */
export function messageParts(content: string): MessagePart[] {
  const parts: MessagePart[] = [];
  let cursor = 0;
  OPEN.lastIndex = 0;
  for (let match = OPEN.exec(content); match; match = OPEN.exec(content)) {
    const end = content.indexOf('\n</document>', OPEN.lastIndex);
    if (end === -1) break;
    const before = content.slice(cursor, match.index).trim();
    if (before) parts.push({ kind: 'text', text: before });
    parts.push({ kind: 'document', name: match[1], truncated: !!match[2], text: content.slice(OPEN.lastIndex, end) });
    cursor = end + '\n</document>'.length;
    OPEN.lastIndex = cursor;
  }
  const rest = content.slice(cursor).trim();
  if (rest || !parts.length) parts.push({ kind: 'text', text: parts.length ? rest : content });
  return parts;
}

/** Rough token estimate (about four characters per token) for the context warning. */
export function estimateTokens(characters: number): number {
  return Math.ceil(characters / 4);
}

export function formatCount(value: number): string {
  return value.toLocaleString('en-US');
}
