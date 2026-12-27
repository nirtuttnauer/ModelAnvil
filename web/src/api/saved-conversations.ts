/** Filtering and ordering for the Playground's saved conversations. No React. */

export type ConversationSort = 'recent' | 'title';

export interface SavedConversation { conversation_id: string; title: string; messages?: { content: string }[] }

/**
 * Search by title and order for display. "Recent first" keeps the API's order,
 * which is already newest-first; "Title" sorts case-insensitively.
 */
export function filterConversations<T extends SavedConversation>(conversations: T[], query: string, sort: ConversationSort = 'recent'): T[] {
  const needle = query.trim().toLowerCase();
  // Match the title or anything said in the conversation.
  const matched = needle ? conversations.filter(item => item.title.toLowerCase().includes(needle)
    || (item.messages || []).some(message => (message.content || '').toLowerCase().includes(needle))) : [...conversations];
  return sort === 'title' ? matched.sort((a, b) => a.title.localeCompare(b.title, undefined, { sensitivity: 'base' })) : matched;
}

export const FAVORITES_KEY = 'modelanvil_conversation_favorites';

type Storage = Pick<globalThis.Storage, 'getItem' | 'setItem'>;

/** Favorite conversation ids kept in this browser. Malformed entries are ignored. */
export function readFavorites(storage: Storage): Set<string> {
  try {
    const parsed = JSON.parse(storage.getItem(FAVORITES_KEY) || '[]');
    return new Set(Array.isArray(parsed) ? parsed.filter((value): value is string => typeof value === 'string') : []);
  } catch {
    return new Set();
  }
}

/** Add or remove one favorite and return the new set. Storage failures never break the UI. */
export function toggleFavorite(storage: Storage, conversationId: string): Set<string> {
  const favorites = readFavorites(storage);
  if (favorites.has(conversationId)) favorites.delete(conversationId); else favorites.add(conversationId);
  try { storage.setItem(FAVORITES_KEY, JSON.stringify([...favorites])); } catch { /* storage blocked or full */ }
  return favorites;
}

/** Favorites first, each group keeping its incoming order. */
export function orderConversations<T extends SavedConversation>(conversations: T[], favorites: Set<string>): T[] {
  return [...conversations.filter(item => favorites.has(item.conversation_id)), ...conversations.filter(item => !favorites.has(item.conversation_id))];
}
