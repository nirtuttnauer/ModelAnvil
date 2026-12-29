import { t } from '../../i18n';
import { FileText, X } from 'lucide-react';
import { Button, Disclosure } from '../ui';
import { TextContent } from '../shared/DataInspector';
import { ChatAttachment, formatCount, messageParts } from '../../api/chat-attachments';
import { apiRequest } from '../../api/client';

export async function extractDocument(token: string, file: File, signal?: AbortSignal): Promise<ChatAttachment> {
  const data = new FormData(); data.set('file', file);
  const result = await apiRequest<{ name: string; text: string; characters: number }>('/api/v1/inference/models/extract-document/', token, { method: 'POST', body: data, signal });
  return { name: result.name, text: result.text, characters: result.characters };
}

/** Files waiting in the composer, with how much of each will reach the model. */
export function AttachmentTray({ attachments, fitted, disabled, onRemove }: { attachments: ChatAttachment[]; fitted: ChatAttachment[]; disabled: boolean; onRemove(index: number): void }) {
  if (!attachments.length) return null;
  return <ul className="chat-attachment-tray" aria-label={t('play.file.list')}>
    {attachments.map((attachment, index) => {
      const kept = fitted[index]?.text.length ?? attachment.characters;
      const cut = kept < attachment.characters;
      return <li key={`${attachment.name}-${index}`} className="chat-attachment-chip" data-truncated={cut || undefined}>
        <span className="chat-attachment-icon"><FileText size={16} aria-hidden="true" /></span>
        <span className="chat-attachment-text"><strong>{attachment.name}</strong>
          <small>{cut ? t('play.file.cut', { kept: formatCount(kept), total: formatCount(attachment.characters) }) : t('play.file.size', { count: formatCount(attachment.characters) })}</small></span>
        <Button type="button" variant="quiet" icon size="sm" disabled={disabled} aria-label={t('play.file.removeNamed', { name: attachment.name })} title={t('play.file.remove')} onClick={() => onRemove(index)}><X size={14} aria-hidden="true" /></Button>
      </li>;
    })}
  </ul>;
}

/** A sent user message: attached documents collapse into cards above the question. */
export function UserMessageContent({ content }: { content: string }) {
  const parts = messageParts(content);
  if (parts.length === 1 && parts[0].kind === 'text') return <TextContent text={parts[0].text} />;
  return <div className="chat-user-parts">
    {parts.map((part, index) => part.kind === 'text' ? <TextContent key={index} text={part.text} />
      : <Disclosure key={index} variant="quiet" className="chat-attached-document" summary={<span className="chat-attached-summary"><FileText size={16} aria-hidden="true" /><strong>{part.name}</strong>
        <small>{t('play.file.size', { count: formatCount(part.text.length) })}{part.truncated ? ` · ${t('play.file.shortened')}` : ''}</small></span>}>
        <TextContent text={part.text} />
      </Disclosure>)}
  </div>;
}

/** Plain question text for titles and previews. */
export function questionText(content: string): string {
  const parts = messageParts(content);
  const text = parts.filter(part => part.kind === 'text').map(part => part.text).join(' ').trim();
  const names = parts.flatMap(part => part.kind === 'document' ? [part.name] : []);
  return text || (names.length ? t('play.file.about', { names: names.join(', ') }) : content);
}
