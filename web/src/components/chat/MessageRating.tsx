import { useState } from 'react';
import { ThumbsDown, ThumbsUp } from 'lucide-react';
import { Button } from '../ui';
import { ratingKey, readRatings, setRating, type MessageRating } from '../../api/message-ratings';

/** Thumbs up/down on one assistant reply, kept in this browser (there is no chat rating API). */
export function MessageRatingButtons({ scope, index, disabled }: { scope: string; index: number; disabled?: boolean }) {
  const key = ratingKey(scope, index);
  const [rating, setCurrent] = useState<MessageRating | undefined>(() => readRatings(localStorage)[key]);
  const [saved, setSaved] = useState('');
  function choose(next: MessageRating) {
    const value = rating === next ? null : next;
    setRating(localStorage, key, value);
    setCurrent(value ?? undefined);
    setSaved(value ? `Rated ${value === 'up' ? 'helpful' : 'not helpful'}, kept in this browser.` : 'Rating removed.');
  }
  return <>
    <Button type="button" variant="quiet" icon size="sm" aria-label="Rate reply helpful" title="Rate reply helpful"
      aria-pressed={rating === 'up'} disabled={disabled} onClick={() => choose('up')}><ThumbsUp size={14} aria-hidden="true" /></Button>
    <Button type="button" variant="quiet" icon size="sm" aria-label="Rate reply not helpful" title="Rate reply not helpful"
      aria-pressed={rating === 'down'} disabled={disabled} onClick={() => choose('down')}><ThumbsDown size={14} aria-hidden="true" /></Button>
    <span className="sr-only" role="status">{saved}</span>
  </>;
}
