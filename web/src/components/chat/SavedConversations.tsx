import { useState } from 'react';
import { Disclosure, Select, TextControl } from '../ui';
import { t } from '../../i18n';
import { filterConversations, type ConversationSort } from '../../api/saved-conversations';

/** Search, order and pick a saved conversation; "New conversation" clears the selection. */
export function SavedConversations({ conversations, selectedId, locked, open, onToggle, onSelect }: {
  conversations: Array<{ conversation_id: string; title: string }>; selectedId: string; locked: boolean; open: boolean;
  onToggle(open: boolean): void; onSelect(conversationId: string): void;
}) {
  const [query, setQuery] = useState('');
  const [sort, setSort] = useState<ConversationSort>('recent');
  const shown = filterConversations(conversations, query, sort);
  return <Disclosure summary={t('chat.saved')} variant="quiet" open={open} onToggle={event => onToggle(event.currentTarget.open)}>
    <div data-ui="field-grid" className="chat-settings-grid">
      <TextControl label={t('chat.savedSearch')} value={query} onChange={event => setQuery(event.target.value)} disabled={locked} />
      <Select label={t('chat.savedSort')} value={sort} disabled={locked} onChange={event => setSort(event.target.value as ConversationSort)}>
        <option value="recent">{t('chat.savedRecent')}</option>
        <option value="title">{t('chat.savedTitle')}</option>
      </Select>
      <Select label={t('chat.savedOne')} value={selectedId} disabled={locked} onChange={event => onSelect(event.target.value)}>
        <option value="">{t('chat.newConversation')}</option>
        {shown.map(c => <option key={c.conversation_id} value={c.conversation_id}>{c.title}</option>)}
      </Select>
    </div>
    <p className="muted" role="status">{query.trim() || sort === 'title'
      ? t('chat.savedShowing', { shown: String(shown.length), total: String(conversations.length) })
      : t('chat.savedCount', { total: String(conversations.length) })}</p>
  </Disclosure>;
}
