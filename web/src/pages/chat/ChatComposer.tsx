import { ArrowUp, Paperclip, RotateCcw, Square, Wrench } from 'lucide-react';
import { useRef, useState, type FormEvent, type RefObject } from 'react';
import { ATTACHMENT_ACCEPT, type ChatAttachment } from '../../api/chat-attachments';
import { t } from '../../i18n';
import { AttachmentTray } from '../../components/chat/ChatAttachments';
import { Button, MultilineField } from '../../components/ui';

/** The message box with attachments, drag-and-drop, stop and regenerate controls. */
export function ChatComposer({ prompt, onPromptChange, busy, locked, voteBusy, attaching, attachments, fitted, contextWarning, baseComparison, baseCompletion, pairReady, modelReady, canRegenerate,
  composerRef, onAttach, onRemoveAttachment, onSubmit, onStop, onRegenerate, modelSummary, temperature, onTemperatureChange, maxTokens, maxOutputTokens, onMaxTokensChange, seed, onSeedChange, onOpenTools, promptFormat, onPromptFormatChange }: {
  prompt: string; onPromptChange(value: string): void;
  busy: boolean; locked: boolean; voteBusy: boolean; attaching: boolean;
  attachments: ChatAttachment[]; fitted: ChatAttachment[]; contextWarning: string;
  baseComparison: boolean; baseCompletion: boolean; pairReady: boolean; modelReady: boolean; canRegenerate: boolean; modelSummary?: string | null;
  temperature: number; onTemperatureChange(value: number): void;
  maxTokens: number; maxOutputTokens: number; onMaxTokensChange(value: number): void;
  seed: number; onSeedChange(value: number): void;
  onOpenTools?(): void;
  promptFormat: string; onPromptFormatChange(value: string): void;
  composerRef: RefObject<HTMLTextAreaElement | null>;
  onAttach(files: FileList | File[] | null): void; onRemoveAttachment(index: number): void;
  onSubmit(event: FormEvent): void; onStop(): void; onRegenerate(): void;
}) {
  const [dragging, setDragging] = useState(false);
  const fileInput = useRef<HTMLInputElement>(null);
  return <form className="chat-composer" onSubmit={onSubmit} data-dragging={dragging || undefined}
    onDragOver={event => { if (event.dataTransfer.types.includes('Files') && !locked) { event.preventDefault(); setDragging(true); } }}
    onDragLeave={event => { if (!event.currentTarget.contains(event.relatedTarget as Node | null)) setDragging(false); }}
    onDrop={event => { if (!event.dataTransfer.files.length) return; event.preventDefault(); setDragging(false); void onAttach(event.dataTransfer.files); }}>
    <AttachmentTray attachments={attachments} fitted={fitted} disabled={locked || attaching} onRemove={onRemoveAttachment} />
    {contextWarning && <p className="chat-attachment-warning" role="status">{contextWarning}</p>}
    {dragging && <div className="chat-drop-hint" aria-hidden="true"><Paperclip size={18} />{t('chat.dropToAttach')}</div>}
    <div className="chat-composer-frame">
    <label className="chat-composer-box"><span className="chat-visually-hidden">{t('chat.message')}</span>
      <MultilineField ref={composerRef} dir="auto" aria-label={t('chat.message')} aria-describedby="chat-keyboard-hint" placeholder={attachments.length ? t('chat.placeholderDocument') : baseComparison ? t('chat.placeholderBoth') : baseCompletion ? 'Start a passage for the model to continue…' : t('chat.placeholder')} value={prompt} onChange={event => onPromptChange(event.target.value)}
        onKeyDown={event => { if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) { event.preventDefault(); event.currentTarget.form?.requestSubmit(); } }} maxLength={16000} readOnly={busy} aria-disabled={busy || undefined} required rows={1} />
    </label>
    <div className="chat-composer-footer">
      <div className="chat-composer-tools">
        <input ref={fileInput} type="file" hidden multiple accept={ATTACHMENT_ACCEPT} onChange={event => { const files = Array.from(event.target.files || []); event.target.value = ''; void onAttach(files); }} />
        <Button type="button" variant="quiet" icon aria-label={t('chat.attach')} title={t('chat.attachTitle')} disabled={locked || attaching} onClick={() => fileInput.current?.click()}><Paperclip size={17} aria-hidden="true" /></Button>
        {onOpenTools && <Button type="button" variant="quiet" icon aria-label="Open tools chat" title="Open tools chat" disabled={locked} onClick={onOpenTools}><Wrench size={16} aria-hidden="true" /></Button>}
        <small id="chat-keyboard-hint">{attaching ? t('chat.readingDocument') : t('chat.keyboardHint')}</small>
        {modelSummary && <small className="chat-model-summary" title={modelSummary}>{modelSummary}</small>}
        <span className="chat-inline-controls">
        <label className="chat-inline-control" title="Sampling temperature: 0 is deterministic, higher is more varied.">
          <span>Temp</span>
          <input type="number" min={0} max={2} step={0.1} value={temperature} disabled={busy || locked}
            aria-label="Sampling temperature" onChange={event => onTemperatureChange(Math.min(2, Math.max(0, Number(event.target.value) || 0)))} />
        </label>
        <label className="chat-inline-control" title="Maximum tokens in the reply.">
          <span>Max</span>
          <input type="number" min={1} max={maxOutputTokens} step={1} value={maxTokens} disabled={busy || locked}
            aria-label="Maximum output tokens" onChange={event => onMaxTokensChange(Math.min(maxOutputTokens, Math.max(1, Math.round(Number(event.target.value) || 1))))} />
        </label>
        <label className="chat-inline-control" title="Random seed: the same seed and settings reproduce a reply.">
          <span>Seed</span>
          <input type="number" min={0} step={1} value={seed} disabled={busy || locked}
            aria-label="Sampling seed" onChange={event => onSeedChange(Math.max(0, Math.round(Number(event.target.value) || 0)))} />
        </label>
        <label className="chat-inline-control" title="How the prompt is formatted before it reaches the model.">
          <span>Format</span>
          <select aria-label="Inline prompt formatting" value={promptFormat} disabled={busy || locked}
            onChange={event => onPromptFormatChange(event.target.value)}>
            <option value="model">Model</option><option value="plain">Plain</option><option value="chatml">ChatML</option>
          </select>
        </label>
        </span>
      </div>
      <div data-ui="actions">
        {busy ? <Button type="button" onClick={onStop}><Square size={16} aria-hidden="true" />{t('chat.stop')}</Button>
          : canRegenerate && <Button type="button" variant="quiet" title={t('chat.regenerate')} disabled={voteBusy || !modelReady || baseComparison && !pairReady} onClick={onRegenerate}><RotateCcw size={16} aria-hidden="true" />{t('chat.regenerate')}</Button>}
        <Button variant="primary" aria-label={t('chat.sendMessage')} disabled={locked || attaching || !modelReady || !prompt.trim() || baseComparison && !pairReady}>{t('chat.send')}<ArrowUp size={17} aria-hidden="true" /></Button>
      </div>
    </div>
    </div>
  </form>;
}
