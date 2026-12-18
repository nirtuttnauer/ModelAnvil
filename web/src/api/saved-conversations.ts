/** Filtering and ordering for the Playground's saved conversations. No React. */

export type ConversationSort = 'recent' | 'title';

export interface SavedConversation { conversation_id: string; title: string }

/**
 * Search by title and order for display. "Recent first" keeps the API's order,
 * which is already newest-first; "Title" sorts case-insensitively.
 */
export function filterConversations<T extends SavedConversation>(conversations: T[], query: string, sort: ConversationSort = 'recent'): T[] {
  const needle = query.trim().toLowerCase();
  const matched = needle ? conversations.filter(item => item.title.toLowerCase().includes(needle)) : [...conversations];
  return sort === 'title' ? matched.sort((a, b) => a.title.localeCompare(b.title, undefined, { sensitivity: 'base' })) : matched;
}
