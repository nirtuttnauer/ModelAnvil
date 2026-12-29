import { X } from 'lucide-react';
import { Button, MultilineControl } from '../ui';
import { clock, slotOf, type Answer, type Item, type Mark, type Room } from '../../api/labeling';
import { t } from '../../i18n';

const wholeText = (item: Item, mark: Mark) => Array.from(item.text).slice(mark.start, mark.end).join('');
/** What a mark covers, in a few words. */
export function markPlace(item: Item, mark: Mark): string {
  if (mark.start !== undefined) return wholeText(item, mark);
  if (mark.part !== undefined) return t('label.part', { part: mark.part });
  if (mark.from !== undefined) return mark.from === mark.to ? clock(mark.from) : `${clock(mark.from)} – ${clock(mark.to!)}`;
  return t('label.box');
}

/** An answer in one line, for the list of what teammates said. */
export function AnswerText({ answer, room, item }: { answer: Answer; room: Room; item: Item }) {
  if (answer.unsure) return <span>{t('label.unsure')}</span>;
  if (answer.text !== undefined) return <span dir="auto">{answer.text}</span>;
  if (answer.labels) return <span className="label-chips">{answer.labels.map(label => <span key={label} className="label-chip" data-slot={slotOf(room.labels, label)}>{label}</span>)}</span>;
  if (!answer.marks?.length) return <span>{t('label.nothingMarked')}</span>;
  return <span className="label-chips">{answer.marks.map((mark, index) => <span key={index} className="label-chip" data-slot={slotOf(room.labels, mark.label)} title={markPlace(item, mark)}>{mark.label}</span>)}</span>;
}

/** The room's labels as large buttons with their number keys, or a place to write. */
export function AnswerPanel({ room, item, draft, label, selected, disabled, onPick, onDraft, onSelect, onSubmit }: {
  room: Room; item: Item; draft: Answer; label: string; selected: number; disabled?: boolean;
  onPick: (label: string) => void; onDraft: (answer: Answer) => void; onSelect: (index: number) => void; onSubmit: () => void;
}) {
  if (room.tool === 'write') return <MultilineControl label={t('label.yourAnswer')} hint={t('label.writeKeys')} rows={4} dir="auto" value={draft.text ?? ''} disabled={disabled} maxLength={20000} autoFocus
    onChange={event => onDraft({ text: event.target.value })} onKeyDown={event => { if (event.key === 'Enter' && (event.metaKey || event.ctrlKey)) { event.preventDefault(); onSubmit(); } }} />;
  const marks = draft.marks ?? [];
  const on = (name: string) => room.tool === 'mark' ? name === label : !!draft.labels?.includes(name);
  return <>
    <div className="label-choices" role="group" aria-label={t('label.labels')}>
      {room.labels.map((name, index) => <button key={name} type="button" className="label-choice" data-slot={index % 8} data-answer aria-pressed={on(name)} disabled={disabled}
        // Keeps the text a person has selected, so the label lands on it.
        onPointerDown={event => event.preventDefault()} onClick={() => onPick(name)}>
        <span className="label-dot" aria-hidden="true" /><span dir="auto">{name}</span>{index < 9 && <span className="label-choice-key" aria-hidden="true"><kbd>{index + 1}</kbd></span>}</button>)}
    </div>
    {room.tool === 'mark' && (marks.length ? <ul className="label-marks" aria-label={t('label.marks')}>{marks.map((mark, index) => <li key={index} data-selected={selected === index || undefined}>
      <button type="button" className="label-mark" data-slot={slotOf(room.labels, mark.label)} aria-pressed={selected === index} onClick={() => onSelect(selected === index ? -1 : index)}>
        <span className="label-dot" aria-hidden="true" /><strong dir="auto">{mark.label}</strong><span dir="auto">{markPlace(item, mark)}</span></button>
      <Button type="button" size="sm" variant="quiet" icon disabled={disabled} aria-label={t('label.removeMark', { label: mark.label })} onClick={() => { onDraft({ marks: marks.filter((_, at) => at !== index) }); onSelect(-1); }}><X size={14} aria-hidden="true" /></Button></li>)}</ul>
      : <p className="label-hint">{t(`label.markHow.${item.kind}`)}</p>)}
  </>;
}
