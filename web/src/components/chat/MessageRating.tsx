import { useEffect, useState } from 'react';
import { ThumbsDown, ThumbsUp } from 'lucide-react';
import { Button } from '../ui';
import { apiRequest } from '../../api/client';
import { ratingKey, readRatings, setRating, type MessageRating } from '../../api/message-ratings';

interface SavedRating { rating_id: string; conversation_id: string; message_index: number; rating: MessageRating }

/**
 * Thumbs up/down on one assistant reply. The server record (chat-reply-ratings) is the
 * durable copy; this browser keeps a local mirror so the saved-conversation summary can
 * read it synchronously.
 */
export function MessageRatingButtons({ token, conversationId, index, disabled }: {
  token: string; conversationId: string; index: number; disabled?: boolean;
}) {
  const key = ratingKey(conversationId, index);
  const [rating, setCurrent] = useState<MessageRating | undefined>(() => readRatings(localStorage)[key]);
  const [saved, setSaved] = useState('');
  const [ratingIds, setRatingIds] = useState<Record<number, string>>({});
  // An unsaved chat has no conversation id yet ('new'); its ratings stay in this browser
  // only, so every unsaved chat in the tenant does not share one server row per turn.
  const shared = !!token && !!conversationId && conversationId !== 'new';
  useEffect(() => {
    if (!shared) return;
    let live = true;
    apiRequest<SavedRating[]>(`/api/v1/chat-reply-ratings/?conversation_id=${encodeURIComponent(conversationId)}`, token)
      .then(rows => {
        if (!live) return;
        for (const row of rows) setRating(localStorage, ratingKey(row.conversation_id, row.message_index), row.rating);
        setRatingIds(Object.fromEntries(rows.map(row => [row.message_index, row.rating_id])));
        setCurrent(readRatings(localStorage)[key]);
      })
      .catch(() => { /* offline: the local mirror still answers */ });
    return () => { live = false; };
  }, [shared, token, conversationId, key]);
  async function choose(next: MessageRating) {
    if (rating === next) {
      // Clicking the pressed thumb again removes the rating, on the server too when it is known there.
      setRating(localStorage, key, null);
      setCurrent(undefined);
      const savedId = ratingIds[index];
      if (!savedId) { setSaved('Rating removed.'); return; }
      try {
        await apiRequest(`/api/v1/chat-reply-ratings/${savedId}/`, token, { method: 'DELETE' });
        setRatingIds(current => { const rest = { ...current }; delete rest[index]; return rest; });
        setSaved('Rating removed.');
      } catch { setSaved('Removed in this browser only; the server copy failed.'); }
      return;
    }
    setRating(localStorage, key, next);
    setCurrent(next);
    if (!shared) { setSaved('Saved in this browser; save the conversation to keep it on the server.'); return; }
    try {
      const stored = await apiRequest<SavedRating>('/api/v1/chat-reply-ratings/', token, {
        method: 'POST',
        body: JSON.stringify({ conversation_id: conversationId, message_index: index, rating: next }),
      });
      setRatingIds(current => ({ ...current, [index]: stored.rating_id }));
      setSaved(next === 'up' ? 'Rated helpful.' : 'Rated not helpful.');
    } catch {
      setSaved('Saved in this browser only; the server copy failed.');
    }
  }
  return <>
    <Button type="button" variant="quiet" icon size="sm" aria-label="Rate reply helpful" title="Rate reply helpful"
      aria-pressed={rating === 'up'} disabled={disabled} onClick={() => void choose('up')}><ThumbsUp size={14} aria-hidden="true" /></Button>
    <Button type="button" variant="quiet" icon size="sm" aria-label="Rate reply not helpful" title="Rate reply not helpful"
      aria-pressed={rating === 'down'} disabled={disabled} onClick={() => void choose('down')}><ThumbsDown size={14} aria-hidden="true" /></Button>
    <span className="sr-only" role="status">{saved}</span>
  </>;
}
