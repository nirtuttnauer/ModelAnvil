import { shownModel } from '../../api/model-names';
import type { ChatMessage, LocalModel } from '../../api/inference';
import { ChatResponseContent, CopyResponseButton } from '../../components/shared/MarkdownResponse';
import { UserMessageContent, questionText } from '../../components/chat/ChatAttachments';
import { SpeedStats } from '../../components/chat/SpeedStats';
import { TextContent } from '../../components/shared/DataInspector';
import { Button, Disclosure, Select } from '../../components/ui';
import { answerMeta, answerText } from './format';
import type { Answer, Comparison } from './types';

const nameOf = (id: string, models: LocalModel[]) => { const found = models.find(value => value.id === id); return found ? shownModel(found) : id; };

/** Base-vs-trained side-by-side view: shared input, then each model's answer. */
export function BaseTrainedComparison({ comparisonInputMessages, savedNamed, namedComparisons, conversationId, comparisonAnswers, models, busy, hasAnswers, onSelectSaved }: {
  comparisonInputMessages: ChatMessage[];
  savedNamed?: Comparison; namedComparisons: Comparison[]; conversationId: string; comparisonAnswers: Answer[]; models: LocalModel[]; busy: boolean; hasAnswers: boolean;
  onSelectSaved(comparisonId: string): void;
}) {
  return <section className="chat-model-comparison" aria-label="Base and trained model responses">
    <div className="chat-comparison-heading"><h2>Base vs trained responses</h2><p>Same prompt and settings in a fresh context. Answers generate one at a time.</p></div>
    {comparisonInputMessages.length > 0 && <Disclosure className="chat-comparison-input" variant="quiet" summary={<span>Prompt: {questionText(comparisonInputMessages.filter(message => message.role === 'user').at(-1)?.content || '')}</span>}>
      <div role="group" aria-label="Shared comparison input">{comparisonInputMessages.map((message, index) => <article className="chat-message chat-user" key={index}><strong>{message.role === 'system' ? 'System instructions' : 'Shared prompt'}</strong>{message.role === 'user' ? <UserMessageContent content={message.content} /> : <TextContent text={message.content} />}</article>)}</div>
      {!hasAnswers && savedNamed && <Select label="Saved prompt comparison" value={savedNamed.comparison_id} disabled={busy} onChange={event => onSelectSaved(event.target.value)}
        options={namedComparisons.filter(pair => pair.conversation_id === conversationId && pair.sides.some(side => side.role)).map(pair => ({ value: pair.comparison_id, label: new Date(pair.created_at).toLocaleString() }))} />}
    </Disclosure>}
    <div className="chat-comparison-columns" role="region" aria-label="Model responses"><div className="chat-arena chat-arena-pair">{comparisonAnswers.map(answer => <article className={`chat-message chat-comparison-card chat-comparison-${answer.role}`} key={answer.model} aria-label={answer.role === 'base' ? 'Base model response' : 'Trained model response'}>
      <header><div><p data-ui="kicker">{answer.role === 'base' ? 'Base model' : 'Trained model'}</p><h3>{answer.name || nameOf(answer.model, models)}</h3></div>{answer.text && <CopyResponseButton text={answer.text} />}</header>
      <div className="chat-comparison-text" role="region" aria-label={`${answer.role === 'base' ? 'Base' : 'Trained'} answer text`} tabIndex={0}><ChatResponseContent copyable={false} text={answerText(answer, 'Send a message below. The response will appear here.')} /></div>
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
  return <section className="chat-saved-comparison" aria-label="Saved model comparison">
    <div className="chat-saved-comparison-head">
      <Select label="Saved comparison" value={comparison.comparison_id} disabled={locked} onChange={event => onSelect(event.target.value)}
        options={comparisons.filter(c => c.conversation_id === conversationId).map(c => ({ value: c.comparison_id, label: `${new Date(c.created_at).toLocaleString()} · ${c.vote || 'Not voted'}` }))} />
      <Button type="button" disabled={locked} onClick={onSendToReview}>{comparison.review_campaign_id ? 'Open independent review batch' : 'Send comparison to independent review'}</Button>
    </div>
    <Disclosure summary="Comparison input" variant="quiet">{comparison.messages.map((message, index) => <p key={index}><strong>{message.role}</strong>: {message.content}</p>)}</Disclosure>
    <div className="chat-arena chat-arena-pair">{comparison.sides.map(side => <article className="chat-message chat-comparison-card" key={side.label}><h2>Response {side.label}{side.name ? ` · ${shownModel(side)}` : ''}</h2><ChatResponseContent text={side.text} />{side.usage && <p className="muted">{side.usage.prompt_tokens} input / {side.usage.completion_tokens} output tokens</p>}</article>)}</div>
    <fieldset className="chat-vote"><legend>Which response do you prefer?</legend>
      <div data-ui="actions">{[['A', 'Prefer A'], ['B', 'Prefer B'], ['tie', 'Tie'], ['neither', 'Neither']].map(([vote, label]) => <Button type="button" key={vote} disabled={locked || !!comparison.vote} onClick={() => onVote(vote)}>{label}</Button>)}</div>
      {comparison.vote && <p role="status">Recorded preference: {comparison.vote}. Model identities are revealed above. <a href="#evaluation">See the leaderboard</a></p>}
      <p className="muted">This comparison is informal. An arena vote does not become qualified human feedback.</p>
    </fieldset>
  </section>;
}

/** Two anonymous replies from the same prompt, before a preference is recorded. */
export function BlindComparisonArena({ answers }: { answers: Answer[] }) {
  return <div className="chat-arena chat-arena-pair">{answers.map((answer, index) => <article className="chat-message chat-comparison-card" key={answer.model}><h2>Response {index + 1}</h2><ChatResponseContent copyable={!!answer.text} text={answerText(answer, '')} /><SpeedStats timing={answer.timing} completionTokens={answer.usage?.completion_tokens} totalSeconds={answer.seconds} live={answer.status === 'generating'} /><p className="muted" role="status">{answerMeta(answer)}</p></article>)}</div>;
}
