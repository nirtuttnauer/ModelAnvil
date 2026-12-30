import { useId, useRef, useState, type ClipboardEvent, type DragEvent, type FormEvent } from 'react';
import { Files, X } from 'lucide-react';
import { Button, Checkbox, Notice, SegmentedControl, Select, TextControl } from '../ui';
import { addFiles, addTexts, freeName, openRoom, slotOf, splitLabels, type Added, type Room, type Tool } from '../../api/labeling';
import { errorMessage } from '../../api/client';
import { t, tp } from '../../i18n';

/** What people drop, choose or paste: files, or lines of text. */
export type Brought = { files: File[]; texts: string[] };
export const broughtCount = (brought: Brought) => brought.files.length + brought.texts.length;

export async function bringIn(token: string, room: string, brought: Brought, onProgress?: (done: number) => void): Promise<Added> {
  const files = await addFiles(token, room, brought.files, onProgress);
  if (!brought.texts.length) return files;
  const texts = await addTexts(token, room, brought.texts);
  return { ...files, added: files.added + texts.added, repeated: files.repeated + texts.repeated };
}

/** One place for everything: drop files, choose them, or paste text or a picture. */
export function DropArea({ onBring, disabled, small }: { onBring: (brought: Brought) => void; disabled?: boolean; small?: boolean }) {
  const [over, setOver] = useState(false), input = useRef<HTMLInputElement>(null), id = useId();
  const bring = (list: FileList | null | undefined, text = '') => {
    const files = Array.from(list ?? []), texts = files.length ? [] : text.split(/\r?\n/).map(line => line.trim()).filter(Boolean);
    if (!disabled && files.length + texts.length) onBring({ files, texts });
  };
  const drop = (event: DragEvent) => { event.preventDefault(); setOver(false); bring(event.dataTransfer.files, event.dataTransfer.getData('text/plain')); };
  const paste = (event: ClipboardEvent) => { event.preventDefault(); bring(event.clipboardData.files, event.clipboardData.getData('text/plain')); };
  return <div className="label-drop" data-drag={over || undefined} data-small={small || undefined} tabIndex={0} role="group" aria-labelledby={id} onPaste={paste}
    onDragOver={event => { event.preventDefault(); setOver(true); }} onDragLeave={() => setOver(false)} onDrop={drop}>
    <Files size={small ? 20 : 28} aria-hidden="true" />
    <div><strong id={id}>{t('label.drop')}</strong><p>{t('label.dropMore')}</p></div>
    <input ref={input} type="file" multiple hidden aria-label={t('label.chooseFiles')} onChange={event => { bring(event.target.files); event.target.value = ''; }} />
    <Button type="button" disabled={disabled} onClick={() => input.current?.click()}>{t('label.chooseFiles')}</Button>
  </div>;
}

/** Labels as chips. Enter or a comma adds one, and a pasted list adds all of them. */
export function LabelsField({ labels, onChange, kept = [] }: { labels: string[]; onChange: (labels: string[]) => void; kept?: string[] }) {
  const [text, setText] = useState('');
  const add = (value: string) => { onChange([...new Set([...labels, ...splitLabels(value)])]); setText(''); };
  return <div className="label-labels">
    <TextControl label={t('label.labels')} hint={t('label.labelsHint')} value={text}
      onChange={event => /[,;\n،]/.test(event.target.value) ? add(event.target.value) : setText(event.target.value)}
      onPaste={event => { const value = event.clipboardData.getData('text/plain'); if (splitLabels(value).length > 1) { event.preventDefault(); add(value); } }}
      onKeyDown={event => { if (event.key === 'Enter' && text.trim()) { event.preventDefault(); add(text); } }} onBlur={() => text.trim() && add(text)} />
    {labels.length > 0 && <ul className="label-chips">{labels.map(label => <li key={label} className="label-chip" data-slot={slotOf(labels, label)}><span>{label}</span>
      {!kept.includes(label) && <Button type="button" variant="quiet" size="sm" icon aria-label={t('label.removeLabel', { label })} onClick={() => onChange(labels.filter(one => one !== label))}><X size={14} aria-hidden="true" /></Button>}</li>)}</ul>}
  </div>;
}

export function NeededSelect({ value, onChange }: { value: number; onChange: (value: number) => void }) {
  return <Select label={t('label.needed')} hint={t('label.neededHint')} value={String(value)} onChange={event => onChange(Number(event.target.value))}
    options={[1, 2, 3, 4, 5].map(count => ({ value: String(count), label: tp('label.people', count) }))} />;
}

/** What a room is called until somebody names it: its question, or else what is in it. */
function roomName(question: string, brought: Brought): string {
  const asked = question.trim().replace(/[?？؟¿]+/g, '').trim();
  if (asked) return asked;
  const files = brought.files.filter(file => file.size);
  const first = ((files[0] ?? brought.files[0])?.name.replace(/(.)\.[^.]+$/, '$1') ?? brought.texts[0] ?? '').slice(0, 60).trim(), more = files.length + brought.texts.length - 1;
  return more > 0 ? tp('label.nameMore', more, { first }) : first;
}

/** One short form: a question, the labels, and off you go. */
export function NewRoom({ token, brought, taken, onOpened, onCancel }: { token: string; brought: Brought; taken: string[]; onOpened: (room: Room, added: Added) => void; onCancel: () => void }) {
  const [named, setNamed] = useState<string | null>(null), [question, setQuestion] = useState(''), [tool, setTool] = useState<Tool>('choose');
  const [labels, setLabels] = useState<string[]>([]), [several, setSeveral] = useState(false), [needed, setNeeded] = useState(1);
  const [done, setDone] = useState(-1), [error, setError] = useState(''), opened = useRef<Room | null>(null);
  const name = named ?? freeName(roomName(question, brought), taken);
  const empty = brought.files.filter(file => !file.size).length, usable = broughtCount(brought) - empty;
  const missing = tool === 'choose' ? 2 - labels.length : tool === 'mark' ? 1 - labels.length : 0;
  async function submit(event: FormEvent) {
    event.preventDefault();
    setError(''); setDone(0); setNamed(name);
    try {
      // A second try after a failed upload goes on in the same room.
      const room = opened.current ??= await openRoom(token, { name: name.trim(), question: question.trim() || t(`label.ask.${tool}`), tool, labels: tool === 'write' ? [] : labels, several: tool === 'choose' && several, answers_needed: needed, guide: '' });
      onOpened(room, await bringIn(token, room.room_id, brought, setDone));
    } catch (e) { setError(errorMessage(e)); setDone(-1); }
  }
  return <form className="label-new" onSubmit={submit}>
    <p className="label-brought">{usable > 0 && tp('label.brought', usable)}{empty > 0 && ` ${tp('label.emptyFiles', empty)}`}</p>
    <TextControl label={t('label.question')} placeholder={t(`label.ask.${tool}`)} value={question} onChange={event => setQuestion(event.target.value)} maxLength={500} autoFocus />
    <div className="label-field"><SegmentedControl<Tool> label={t('label.how')} value={tool} onChange={setTool}
      options={(['choose', 'mark', 'write'] as const).map(value => ({ value, label: t(`label.tool.${value}`) }))} /><small>{t(`label.toolHint.${tool}`)}</small></div>
    {tool !== 'write' && <LabelsField labels={labels} onChange={setLabels} />}
    {tool === 'choose' && <Checkbox label={t('label.several')} checked={several} onChange={event => setSeveral(event.target.checked)} />}
    <div className="label-row"><TextControl label={t('label.name')} value={name} onChange={event => setNamed(event.target.value)} maxLength={120} required /><NeededSelect value={needed} onChange={setNeeded} /></div>
    {error && <Notice tone="error" role="alert">{error}</Notice>}
    <div className="label-actions"><Button type="submit" variant="primary" disabled={done >= 0 || !usable || !name.trim() || missing > 0}>{t('label.start')}</Button>
      <Button type="button" variant="quiet" disabled={done >= 0} onClick={onCancel}>{t('common.cancel')}</Button>
      {done >= 0 ? <span role="status">{t('label.adding', { done, all: broughtCount(brought) })}</span> : missing > 0 && <span>{tp('label.missing', missing)}</span>}</div>
  </form>;
}
