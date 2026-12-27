import { ThumbsDown, ThumbsUp } from 'lucide-react';
import type { ReplyRating } from '../../pages/chat/types';
import { t } from '../../i18n';
import { Button } from '../ui';

/** Thumbs up or down on one reply. Thumbs down also offers to send the reply to the failure inbox. */
export function ReplyRatingButtons({ rating, saved, disabled, onRate, onReport }: {
  rating?: ReplyRating; saved: boolean; disabled?: boolean; onRate(next: ReplyRating | null): void; onReport(): void;
}) {
  return <>
    <Button type="button" variant="quiet" size="sm" icon className="chat-rate-reply" aria-label={t('chat.goodAnswer')} title={saved ? t('chat.goodAnswerTitle') : t('chat.rateAfterSave')}
      aria-pressed={rating === 'up'} disabled={disabled || !saved} onClick={() => onRate(rating === 'up' ? null : 'up')}><ThumbsUp size={15} fill={rating === 'up' ? 'currentColor' : 'none'} aria-hidden="true" /></Button>
    <Button type="button" variant="quiet" size="sm" icon className="chat-report-failure" aria-label={t('chat.badAnswer')} title={t('chat.badAnswerTitle')}
      aria-pressed={rating === 'down'} disabled={disabled} onClick={() => { if (rating === 'down') { onRate(null); return; } if (saved) onRate('down'); onReport(); }}><ThumbsDown size={15} fill={rating === 'down' ? 'currentColor' : 'none'} aria-hidden="true" /></Button>
  </>;
}
