import { shownModel } from '../../api/model-names';
import type { ChatMessage, LocalModel } from '../../api/inference';
import { ChatResponseContent, CopyResponseButton } from '../../components/shared/MarkdownResponse';
import { UserMessageContent, questionText } from '../../components/chat/ChatAttachments';
import { SpeedStats } from '../../components/chat/SpeedStats';
import { TextContent } from '../../components/shared/DataInspector';
import { Button, Disclosure, Select } from '../../components/ui';
import { answerMeta, answerText, usageText } from './format';
import { t } from '../../i18n';
import type { Answer, Comparison } from './types';

const VOTES = { A: 'play.vote.a', B: 'play.vote.b', tie: 'play.vote.tie', neither: 'play.vote.neither' } as const;
/** A recorded vote: the letter of the answer, or a word where neither one won. */
const voteLabel = (vote: string) => vote === 'tie' || vote === 'neither' ? t(VOTES[vote]) : vote;
const nameOf = (id: string, models: LocalModel[]) => { const found = models.find(value => value.id === id); return found ? shownModel(found) : id; };

/** Base-vs-trained side-by-side view: shared input, then each model's answer. */
export function BaseTrainedComparison({ comparisonInputMessages, savedNamed, namedComparisons, conversationId, comparisonAnswers, models, busy, hasAnswers, onSelectSaved }: {
  comparisonInputMessages: ChatMessage[];
  savedNamed?: Comparison; namedComparisons: Comparison[]; conversationId: string; comparisonAnswers: Answer[]; models: LocalModel[]; busy: boolean; hasAnswers: boolean;
  onSelectSaved(comparisonId: string): void;
}) {
  return <section className="chat-model-comparison" aria-label={t('play.pair.label')}>
    <div className="chat-comparison-heading"><h2>{t('play.pair.title')}</h2><p>{t('play.pair.body')}</p></div>
    {comparisonInputMessages.length > 0 && <Disclosure className="chat-comparison-input" variant="quiet" summary={<span>{t('play.pair.prompt', { text: questionText(comparisonInputMessages.filter(message => message.role === 'user').at(-1)?.content || '') })}</span>}>
      <div role="group" aria-label={t('play.pair.input')}>{comparisonInputMessages.map((message, index) => <article className="chat-message chat-user" key={index}><strong>{message.role === 'system' ? t('play.set.system') : t('play.pair.shared')}</strong>{message.role === 'user' ? <UserMessageContent content={message.content} /> : <TextContent text={message.content} />}</article>)}</div>
      {!hasAnswers && savedNamed && <Select label={t('play.pair.saved')} value={savedNamed.comparison_id} disabled={busy} onChange={event => onSelectSaved(event.target.value)}
        options={namedComparisons.filter(pair => pair.conversation_id === conversationId && pair.sides.some(side => side.role)).map(pair => ({ value: pair.comparison_id, label: new Date(pair.created_at).toLocaleString() }))} />}
    </Disclosure>}
    <div className="chat-comparison-columns" role="region" aria-label={t('play.pair.responses')}><div className="chat-arena chat-arena-pair">{comparisonAnswers.map(answer => <article className={`chat-message chat-comparison-card chat-comparison-${answer.role}`} key={answer.model} aria-label={answer.role === 'base' ? t('play.pair.base') : t('play.pair.trained')}>
      <header><div><p data-ui="kicker">{answer.role === 'base' ? t('chat.baseModel') : t('chat.trainedModel')}</p><h3>{answer.name || nameOf(answer.model, models)}</h3></div>{answer.text && <CopyResponseButton text={answer.text} />}</header>
      <div className="chat-comparison-text" role="region" aria-label={answer.role === 'base' ? t('play.pair.baseText') : t('play.pair.trainedText')} tabIndex={0}><ChatResponseContent copyable={false} text={answerText(answer, t('play.pair.idle'))} /></div>
      {answer.error && <p role="alert" className="error-text">{answer.error}</p>}
      <SpeedStats timing={answer.timing} completionTokens={answer.usage?.completion_tokens} totalSeconds={answer.seconds} live={answer.status === 'generating'} />
      {answer.status !== 'idle' && <p className={`muted chat-comparison-status chat-comparison-status-${answer.status}`} role="status">{answerMeta(answer)}</p>}
    </article>)}</div></div>
  </section>;
}

/** A stored blind comparison with vote controls and a review hand-off. */
export function SavedComparisonPanel({ comparison, comparisons, conversationId, locked, onSelect, onSendToReview, onVote }: {
  comparison: Comparison; comparisons: Comparison[]; conversationId: string; locked: boolean;
  onSelect(comparisonId: string): void; onSendToReview(): void; onVote(vote: string): void;
}) {
  return <section className="chat-saved-comparison" aria-label={t('play.saved.label')}>
    <div className="chat-saved-comparison-head">
      <Select label={t('play.saved.select')} value={comparison.comparison_id} disabled={locked} onChange={event => onSelect(event.target.value)}
        options={comparisons.filter(c => c.conversation_id === conversationId).map(c => ({ value: c.comparison_id, label: `${new Date(c.created_at).toLocaleString()} · ${c.vote ? voteLabel(c.vote) : t('play.saved.noVote')}` }))} />
      <Button type="button" disabled={locked} onClick={onSendToReview}>{comparison.review_campaign_id ? t('play.saved.openReview') : t('play.saved.sendReview')}</Button>
    </div>
    <Disclosure summary={t('play.saved.input')} variant="quiet">{comparison.messages.map((message, index) => <p key={index}><strong>{message.role === 'user' ? t('chat.you') : message.role === 'assistant' ? t('chat.assistant') : t('chat.system')}</strong>: {message.content}</p>)}</Disclosure>
    <div className="chat-arena chat-arena-pair">{comparison.sides.map(side => <article className="chat-message chat-comparison-card" key={side.label}><h2>{t('play.saved.response', { name: side.label })}{side.name ? ` · ${shownModel(side)}` : ''}</h2><ChatResponseContent text={side.text} />{side.usage && <p className="muted">{usageText(side.usage)}</p>}</article>)}</div>
    <fieldset className="chat-vote"><legend>{t('play.vote.ask')}</legend>
      <div data-ui="actions">{(['A', 'B', 'tie', 'neither'] as const).map(vote => <Button type="button" key={vote} disabled={locked || !!comparison.vote} onClick={() => onVote(vote)}>{t(VOTES[vote])}</Button>)}</div>
      {comparison.vote && <p role="status">{t('play.vote.recorded', { vote: voteLabel(comparison.vote) })} <a href="#evaluation">{t('play.vote.board')}</a></p>}
      <p className="muted">{t('play.vote.note')}</p>
    </fieldset>
  </section>;
}

/** Two anonymous replies from the same prompt, before a preference is recorded. */
export function BlindComparisonArena({ answers }: { answers: Answer[] }) {
  return <div className="chat-arena chat-arena-pair">{answers.map((answer, index) => <article className="chat-message chat-comparison-card" key={answer.model}><h2>{t('play.saved.response', { name: index + 1 })}</h2><ChatResponseContent copyable={!!answer.text} text={answerText(answer, '')} /><SpeedStats timing={answer.timing} completionTokens={answer.usage?.completion_tokens} totalSeconds={answer.seconds} live={answer.status === 'generating'} /><p className="muted" role="status">{answerMeta(answer)}</p></article>)}</div>;
}
