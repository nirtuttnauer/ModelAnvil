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
  useEffect(() => {
    if (!token || !conversationId) return;
    let live = true;
    apiRequest<SavedRating[]>(`/api/v1/chat-reply-ratings/?conversation_id=${encodeURIComponent(conversationId)}`, token)
      .then(rows => {
        if (!live) return;
        for (const row of rows) setRating(localStorage, ratingKey(row.conversation_id, row.message_index), row.rating);
        setCurrent(readRatings(localStorage)[key]);
      })
      .catch(() => { /* offline: the local mirror still answers */ });
    return () => { live = false; };
  }, [token, conversationId, key]);
  async function choose(next: MessageRating) {
    if (rating === next) return;
    setRating(localStorage, key, next);
    setCurrent(next);
    try {
      await apiRequest<SavedRating>('/api/v1/chat-reply-ratings/', token, {
        method: 'POST',
        body: JSON.stringify({ conversation_id: conversationId, message_index: index, rating: next }),
      });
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
