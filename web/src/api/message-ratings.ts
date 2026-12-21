/** The browser-side mirror of per-reply ratings; the chat-reply-ratings API keeps the durable copy. No React. */

export type MessageRating = 'up' | 'down';
export const RATINGS_KEY = 'modelanvil_message_ratings';

type RatingStorage = Pick<globalThis.Storage, 'getItem' | 'setItem'>;

/** Every stored rating, keyed by scope and message index. Malformed or foreign values are ignored. */
export function readRatings(storage: RatingStorage): Record<string, MessageRating> {
  try {
    const parsed = JSON.parse(storage.getItem(RATINGS_KEY) || '{}');
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) return {};
    return Object.fromEntries(Object.entries(parsed).filter(([, value]) => value === 'up' || value === 'down')) as Record<string, MessageRating>;
  } catch {
    return {};
  }
}

/** Set (or clear, with null) one rating and return the whole map. Storage failures never break the UI. */
export function setRating(storage: RatingStorage, key: string, rating: MessageRating | null): Record<string, MessageRating> {
  const all = readRatings(storage);
  if (rating) all[key] = rating; else delete all[key];
  try { storage.setItem(RATINGS_KEY, JSON.stringify(all)); } catch { /* storage blocked or full */ }
  return all;
}

/** The rating key for one assistant reply. */
export function ratingKey(scope: string, index: number): string {
  return `${scope || 'new'}:${index}`;
}

/** Count the ratings recorded for one conversation. */
export function summarizeRatings(ratings: Record<string, MessageRating>, scope: string): { up: number; down: number } {
  const prefix = `${scope || 'new'}:`;
  const values = Object.entries(ratings).filter(([key]) => key.startsWith(prefix)).map(([, value]) => value);
  return { up: values.filter(value => value === 'up').length, down: values.filter(value => value === 'down').length };
}
