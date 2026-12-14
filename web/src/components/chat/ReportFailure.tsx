import { useId, useState } from 'react';
import { ThumbsDown } from 'lucide-react';
import { Button, Dialog, MultilineControl, Select } from '../ui';
import { TextContent } from '../shared/DataInspector';
import { errorMessage } from '../../api/client';
import { chatReport, PICKABLE_REASONS, reportFailure, type FailureReason } from '../../api/failure-inbox';
import type { ChatMessage } from '../../api/inference';
import { t, type MessageKey } from '../../i18n';

export interface FailureDraft { history: ChatMessage[]; reply: string; modelId?: string }

/** Send a bad reply to the failure inbox, with what went wrong. */
export function ReportFailureDialog({ token, draft, onClose, onSent }: { token: string; draft: FailureDraft | null; onClose(): void; onSent(): void }) {
  const [reason, setReason] = useState<FailureReason>('wrong'), [note, setNote] = useState('');
  const [busy, setBusy] = useState(false), [error, setError] = useState('');
  const [shown, setShown] = useState<FailureDraft | null>(null);
  const formId = useId();
  if (draft !== shown) { setShown(draft); setReason('wrong'); setNote(''); setError(''); }
  const question = draft?.history.filter(m => m.role === 'user').at(-1)?.content || '';
  async function send(event: React.FormEvent) {
    event.preventDefault(); if (!draft) return;
    setBusy(true); setError('');
    try { await reportFailure(token, chatReport(draft.history, draft.reply, draft.modelId, reason, note)); onSent(); }
    catch (e) { setError(errorMessage(e)); } finally { setBusy(false); }
  }
  return <Dialog title={t('chat.report.title')} description={t('chat.report.desc')} open={!!draft} onClose={onClose}
    footer={<><Button type="button" disabled={busy} onClick={onClose}>{t('inbox.cancel')}</Button><Button form={formId} type="submit" variant="primary" disabled={busy}><ThumbsDown size={16} aria-hidden="true" />{busy ? t('chat.report.sending') : t('chat.report.send')}</Button></>}>
    <form id={formId} data-ui="form" onSubmit={send} className="chat-example-form">
      <div className="chat-example-question"><strong>{t('inbox.user')}</strong><TextContent text={question.length > 400 ? `${question.slice(0, 400)}…` : question} /></div>
      <Select label={t('chat.report.reason')} value={reason} onChange={e => setReason(e.target.value as FailureReason)}
        options={PICKABLE_REASONS.map(value => ({ value, label: t(`inbox.reason.${value}` as MessageKey) }))} />
      <MultilineControl label={t('chat.report.note')} rows={2} maxLength={500} value={note} onChange={e => setNote(e.target.value)} />
      {error && <p className="error-text" role="alert">{error}</p>}
    </form>
  </Dialog>;
}

export function ReportFailureButton({ disabled, onClick }: { disabled?: boolean; onClick(): void }) {
  return <Button type="button" variant="quiet" size="sm" icon className="chat-report-failure" aria-label={t('chat.badAnswer')} title={t('chat.badAnswerTitle')} disabled={disabled} onClick={onClick}><ThumbsDown size={15} aria-hidden="true" /></Button>;
}
