import { useId, useState } from 'react';
import { GraduationCap } from 'lucide-react';
import { Button, Dialog, MultilineControl } from '../ui';
import { TextContent } from '../shared/DataInspector';
import { apiRequest, errorMessage } from '../../api/client';
import type { ChatMessage } from '../../api/inference';

export interface ExampleDraft { history: ChatMessage[]; reply: string; conversationId?: string; modelName?: string }

/** Turn a reply into a training example; the person can correct it into the ideal answer first. */
export function SaveExampleDialog({ token, draft, onClose, onSaved }: { token: string; draft: ExampleDraft | null; onClose(): void; onSaved(count: number): void }) {
  const [reply, setReply] = useState(''), [busy, setBusy] = useState(false), [error, setError] = useState('');
  const [shown, setShown] = useState<ExampleDraft | null>(null);
  const formId = useId();
  if (draft !== shown) { setShown(draft); setReply(draft?.reply || ''); setError(''); }
  const question = draft?.history.filter(m => m.role === 'user').at(-1)?.content || '';
  async function save(event: React.FormEvent) {
    event.preventDefault(); if (!draft || !reply.trim()) return;
    setBusy(true); setError('');
    try {
      await apiRequest('/api/v1/chat-examples/', token, { method: 'POST', body: JSON.stringify({ messages: [...draft.history, { role: 'assistant', content: reply }],
        conversation_id: draft.conversationId || null, model_name: (draft.modelName || '').slice(0, 180), edited: reply !== draft.reply }) });
      const all = await apiRequest<unknown[]>('/api/v1/chat-examples/', token).catch(() => []);
      onSaved(all.length);
    } catch (e) { setError(errorMessage(e)); } finally { setBusy(false); }
  }
  return <Dialog title="Save as a training example" description="Fix the reply until it is the answer you want the model to learn, then save it. Fine-tune can use every saved example." open={!!draft} onClose={onClose} size="lg"
    footer={<><Button type="button" disabled={busy} onClick={onClose}>Cancel</Button><Button form={formId} type="submit" variant="primary" disabled={busy || !reply.trim()}><GraduationCap size={16} aria-hidden="true" />{busy ? 'Saving…' : 'Save example'}</Button></>}>
    <form id={formId} data-ui="form" onSubmit={save} className="chat-example-form">
      <div className="chat-example-question"><strong>Prompt</strong><TextContent text={question.length > 600 ? `${question.slice(0, 600)}…` : question} />
        {draft && draft.history.length > 1 && <small className="muted">Includes {draft.history.length - 1} earlier {draft.history.length === 2 ? 'message' : 'messages'} as context.</small>}</div>
      <MultilineControl label="Ideal reply" rows={8} maxLength={16000} value={reply} onChange={event => setReply(event.target.value)} />
      {reply !== draft?.reply && <p className="muted">Edited from the model's reply.</p>}
      {error && <p className="error-text" role="alert">{error}</p>}
    </form>
  </Dialog>;
}

export function SaveExampleButton({ disabled, onClick }: { disabled?: boolean; onClick(): void }) {
  return <Button type="button" variant="quiet" size="sm" className="chat-save-example" aria-label="Save as example for training" title="Save as a training example for fine-tuning" disabled={disabled} onClick={onClick}><GraduationCap size={15} aria-hidden="true" />Save as example</Button>;
}
