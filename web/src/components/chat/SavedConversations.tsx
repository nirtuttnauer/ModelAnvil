import { useState } from 'react';
import { Button, Disclosure, Select, TextControl } from '../ui';
import { Star, ThumbsDown, ThumbsUp } from 'lucide-react';
import { t } from '../../i18n';
import { filterConversations, orderConversations, readFavorites, toggleFavorite, type ConversationSort } from '../../api/saved-conversations';
import { readRatings, summarizeRatings } from '../../api/message-ratings';

/** Search, order and pick a saved conversation; "New conversation" clears the selection. */
export function SavedConversations({ conversations, selectedId, locked, open, onToggle, onSelect }: {
  conversations: Array<{ conversation_id: string; title: string; messages?: { content: string }[] }>; selectedId: string; locked: boolean; open: boolean;
  onToggle(open: boolean): void; onSelect(conversationId: string): void;
}) {
  const [query, setQuery] = useState('');
  const [sort, setSort] = useState<ConversationSort>('recent');
  const [favorites, setFavorites] = useState<string[]>(() => [...readFavorites(localStorage)]);
  const shown = orderConversations(filterConversations(conversations, query, sort), new Set(favorites));
  const favorited = favorites.includes(selectedId);
  const summary = summarizeRatings(readRatings(localStorage), selectedId);
  return <Disclosure summary={t('chat.saved')} variant="quiet" open={open} onToggle={event => onToggle(event.currentTarget.open)}>
    <div data-ui="field-grid" className="chat-settings-grid">
      <TextControl label={t('chat.savedSearch')} value={query} onChange={event => setQuery(event.target.value)} disabled={locked} />
      <Select label={t('chat.savedSort')} value={sort} disabled={locked} onChange={event => setSort(event.target.value as ConversationSort)}>
        <option value="recent">{t('chat.savedRecent')}</option>
        <option value="title">{t('chat.savedTitle')}</option>
      </Select>
      <Select label={t('chat.savedOne')} value={selectedId} disabled={locked} onChange={event => onSelect(event.target.value)}>
        <option value="">{t('chat.newConversation')}</option>
        {shown.map(c => <option key={c.conversation_id} value={c.conversation_id}>{favorites.includes(c.conversation_id) ? `★ ${c.title}` : c.title}</option>)}
      </Select>
      <Button type="button" variant="quiet" icon size="sm" aria-label={t('chat.savedFavorite')} title={t('chat.savedFavorite')}
        aria-pressed={favorited} disabled={locked || !selectedId}
        onClick={() => setFavorites([...toggleFavorite(localStorage, selectedId)])}>
        <Star size={14} fill={favorited ? 'currentColor' : 'none'} aria-hidden="true" /></Button>
    </div>
    {summary.up + summary.down > 0 && <p className="muted chat-saved-ratings" aria-label={`Rated ${summary.up} helpful and ${summary.down} not helpful`}>
      <ThumbsUp size={12} aria-hidden="true" /> {summary.up} · <ThumbsDown size={12} aria-hidden="true" /> {summary.down}</p>}
    <p className="muted" role="status">{query.trim() || sort === 'title'
      ? t('chat.savedShowing', { shown: String(shown.length), total: String(conversations.length) })
      : t('chat.savedCount', { total: String(conversations.length) })}</p>
  </Disclosure>;
}
