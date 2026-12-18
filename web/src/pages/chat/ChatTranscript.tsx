import { Bot, Check, Pencil, User, X } from 'lucide-react';
import type { FormEvent } from 'react';
import { variantsAt } from '../../api/chat-branches';
import type { ChatMessage } from '../../api/inference';
import { t } from '../../i18n';
import { TextContent } from '../../components/shared/DataInspector';
import { ChatResponseContent } from '../../components/shared/MarkdownResponse';
import { UserMessageContent } from '../../components/chat/ChatAttachments';
import { ReportFailureButton } from '../../components/chat/ReportFailure';
import { MessageRatingButtons } from '../../components/chat/MessageRating';
import { SaveExampleButton } from '../../components/chat/SaveExample';
import { SpeedStats } from '../../components/chat/SpeedStats';
import { VersionSwitcher } from '../../components/chat/VersionSwitcher';
import { Button, Disclosure, MultilineField } from '../../components/ui';
import type { Answer } from './types';

/** The conversation transcript, including inline editing and version switching. */
export function ChatTranscript({ messages, answers, branches, branchSlot, editing, locked, busy, conversationReady, modelReady, loading, hasModels, selectedModelName, baseCompletion, suggestions, onUseSuggestion, ratingScope = 'new', token = '', singleAnswer,
  onSwitchVersion, onSaveExample, onReport, onStartEdit, onChangeEdit, onCancelEdit, onSubmitEdit }: {
  messages: ChatMessage[]; answers: Answer[]; branches: ChatMessage[][]; branchSlot: number;
  editing: { index: number; text: string } | null; locked: boolean; busy: boolean;
  conversationReady: boolean; modelReady: boolean; loading: boolean; hasModels: boolean; selectedModelName?: string;
  baseCompletion: boolean; suggestions?: string[]; onUseSuggestion?(text: string): void; ratingScope?: string; token?: string;
  singleAnswer: Answer | null;
  onSwitchVersion(target: number): void; onSaveExample(index: number, reply: string): void; onReport(index: number, reply: string): void;
  onStartEdit(index: number, text: string): void; onChangeEdit(index: number, text: string): void; onCancelEdit(): void; onSubmitEdit(event: FormEvent): void;
}) {
  return <div className="chat-transcript" role="log" aria-label={t('chat.conversation')} aria-live="off" aria-busy={busy}>
    {!messages.length && !answers.length && (loading || hasModels) && <div className="chat-empty"><span className="chat-empty-icon"><Bot size={28} aria-hidden="true" /></span><h2>{t('chat.emptyTitle')}</h2>
      <p>{modelReady ? baseCompletion ? 'This is a base completion model: give it the start of a passage and it continues it. It does not follow instructions like a chat model.' : t('chat.emptyWithModel') : t('chat.emptyNoModel')}</p>
      {modelReady && baseCompletion && <p className="muted">Try a sentence rather than a question, for example “Once upon a time”.</p>}
      {modelReady && !!suggestions?.length && <div className="chat-suggestions" aria-label={baseCompletion ? 'Continuation examples' : 'Suggested prompts'}>
        {suggestions.map(text => <button key={text} type="button" className="chat-suggestion" disabled={locked}
          onClick={() => onUseSuggestion?.(text)}>{text.trimEnd() || text}</button>)}
      </div>}
    </div>}
    {messages.filter((m, i) => !(answers.length && i === messages.length - 1 && m.role === 'assistant')).map((message, index) => {
      const variants = variantsAt({ messages, branches, slot: branchSlot }, index);
      const isEditing = editing?.index === index;
      return <article key={index} className={`chat-message chat-${message.role}`} data-editing={isEditing || undefined}>
      <header className="chat-message-author">{message.role === 'user' ? <User size={17} aria-hidden="true" /> : <Bot size={17} aria-hidden="true" />}<strong>{message.role === 'user' ? t('chat.you') : message.role === 'assistant' ? t('chat.assistant') : t('chat.system')}</strong>
        <span className="chat-message-tools">
          {variants.count > 1 && <VersionSwitcher position={variants.position} count={variants.count} disabled={locked || !conversationReady} label={message.role === 'user' ? 'message' : 'response'}
            onChange={position => void onSwitchVersion(variants.targets[position])} />}
          {message.role === 'assistant' && <SaveExampleButton disabled={locked} onClick={() => onSaveExample(index, message.content)} />}
          {message.role === 'assistant' && <ReportFailureButton disabled={locked} onClick={() => onReport(index, message.content)} />}
          {message.role === 'assistant' && <MessageRatingButtons token={token} conversationId={ratingScope} index={index} disabled={locked} />}
          {message.role === 'user' && !isEditing && <Button type="button" variant="quiet" icon size="sm" className="chat-edit-button" aria-label={t('chat.edit')} title={t('chat.editTitle')} disabled={locked || !modelReady} onClick={() => onStartEdit(index, message.content)}><Pencil size={14} aria-hidden="true" /></Button>}
        </span></header>
      {isEditing ? <form className="chat-edit-form" onSubmit={onSubmitEdit}>
        <MultilineField aria-label={t('chat.edit')} dir="auto" autoFocus rows={3} maxLength={16000} value={editing.text} onChange={event => onChangeEdit(index, event.target.value)}
          onKeyDown={event => { if (event.key === 'Escape') onCancelEdit(); if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) { event.preventDefault(); event.currentTarget.form?.requestSubmit(); } }} />
        <div data-ui="actions"><Button type="button" size="sm" onClick={onCancelEdit}><X size={14} aria-hidden="true" />{t('chat.cancel')}</Button>
          <Button type="submit" size="sm" variant="primary" disabled={!editing.text.trim()}><Check size={14} aria-hidden="true" />{t('chat.saveResend')}</Button></div>
        <p className="muted">{t('chat.editKept')}</p>
      </form> : message.role === 'assistant' ? <ChatResponseContent text={message.content} /> : message.role === 'user' ? <UserMessageContent content={message.content} /> : <TextContent text={message.content} />}
    </article>; })}
    {singleAnswer && <article className="chat-message chat-assistant" aria-label={t('chat.assistantResponse')}>
      <header className="chat-message-author"><Bot size={17} aria-hidden="true" /><strong>{t('chat.assistant')}</strong><span>{selectedModelName || singleAnswer.model}</span>
        {!busy && messages.at(-1)?.role === 'assistant' && (() => { const variants = variantsAt({ messages, branches, slot: branchSlot }, messages.length - 1);
          return variants.count > 1 ? <span className="chat-message-tools"><VersionSwitcher position={variants.position} count={variants.count} disabled={locked || !conversationReady} label="response" onChange={position => void onSwitchVersion(variants.targets[position])} /></span> : null; })()}
        {singleAnswer.status === 'completed' && singleAnswer.text && messages.at(-1)?.role === 'assistant' && <span className="chat-message-tools"><SaveExampleButton disabled={locked} onClick={() => onSaveExample(messages.length - 1, singleAnswer.text)} /><ReportFailureButton disabled={locked} onClick={() => onReport(messages.length - 1, singleAnswer.text)} /><MessageRatingButtons token={token} conversationId={ratingScope} index={messages.length} disabled={locked} /></span>}</header>
      <ChatResponseContent copyable={!!singleAnswer.text} text={singleAnswer.text || (singleAnswer.status === 'completed' ? t('chat.noText') : singleAnswer.status === 'failed' || singleAnswer.status === 'stopped' ? t('chat.noResponse') : t('chat.thinking'))} />
      <span className="chat-reply-status" aria-hidden="true">{singleAnswer.status === 'generating' || singleAnswer.status === 'pending' ? t('chat.generating') : singleAnswer.status === 'failed' ? t('chat.failed') : singleAnswer.status === 'stopped' ? t('chat.stopped') : ''}</span>
      <SpeedStats timing={singleAnswer.timing} completionTokens={singleAnswer.usage?.completion_tokens} totalSeconds={singleAnswer.seconds} live={singleAnswer.status === 'generating'} />
      {singleAnswer.seconds > 0 && <Disclosure summary={t('chat.responseDetails')} variant="quiet"><p className="muted">{singleAnswer.seconds.toFixed(2)} seconds including model load{singleAnswer.usage ? ` · ${singleAnswer.usage.prompt_tokens} input / ${singleAnswer.usage.completion_tokens} output tokens` : ''}</p></Disclosure>}
    </article>}
  </div>;
}
