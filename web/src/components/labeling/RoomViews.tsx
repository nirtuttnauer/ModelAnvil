import { useEffect, useState, type FormEvent } from 'react';
import { Download, FileText, Film, Image, Music, Shapes, Sparkles, Trash2 } from 'lucide-react';
import { Badge, Button, Card, Dialog, LinkButton, MultilineControl, Notice, Section, SegmentedControl, Stat, StatRow, TextControl } from '../ui';
import { EmptyState } from '../shared/Feedback';
import { changeRoom, deleteRoom, loadItems, loadReport, makeExamples, proposeRule, saveLabels, slotOf, type ItemRow, type Report, type Room } from '../../api/labeling';
import { errorMessage } from '../../api/client';
import { t, tp } from '../../i18n';
import { LabelsField, NeededSelect } from './NewRoom';

const ICONS = { text: FileText, image: Image, svg: Shapes, video: Film, audio: Music };
const TONES = { open: 'neutral', talk: 'caution', agreed: 'success', decided: 'success' } as const;
export type Show = 'all' | 'open' | 'talk' | 'settled';

/** Every item in the room, as pictures or lines, by what is still to do. */
export function ItemsView({ token, room, show, onShow, tick, onOpen }: { token: string; room: Room; show: Show; onShow: (show: Show) => void; tick: number; onOpen: (item: ItemRow) => void }) {
  const [rows, setRows] = useState<ItemRow[] | null>(null), [count, setCount] = useState(0), [pages, setPages] = useState(1), [error, setError] = useState('');
  useEffect(() => { setRows(null); setPages(1); }, [show, room.room_id]);
  useEffect(() => {
    const stop = new AbortController();
    Promise.all(Array.from({ length: pages }, (_, index) => loadItems(token, room.room_id, { show, page: index + 1 }, stop.signal)))
      .then(found => { setRows(found.flatMap(page => page.results)); setCount(found[0].count); setError(''); }).catch(e => { if (!stop.signal.aborted) setError(errorMessage(e)); });
    return () => stop.abort();
  }, [token, room.room_id, show, pages, tick]);
  return <div className="label-items">
    <SegmentedControl label={t('label.show')} value={show} onChange={onShow} options={(['all', 'open', 'talk', 'settled'] as const).map(value => ({ value, label: t(`label.show.${value}`) }))} />
    {error && <Notice tone="error" role="alert">{error}</Notice>}
    {rows?.length === 0 && <EmptyState kind="annotations" title={t(`label.none.${show}`)} />}
    <ul className="label-grid">{rows?.map(row => { const Icon = ICONS[row.kind]; return <li key={row.item_id}><button type="button" className="label-tile" onClick={() => onOpen(row)}>
      {row.media && row.kind === 'video' ? <video className="label-tile-media" src={`${row.media}#t=0.1`} preload="metadata" muted playsInline tabIndex={-1} aria-hidden="true" /> : row.media ? <img className="label-tile-media" src={row.media} alt="" loading="lazy" data-kind={row.kind} /> : row.kind === 'text' ? <span className="label-tile-text" dir="auto">{row.text}</span> : <span className="label-tile-icon"><Icon size={28} aria-hidden="true" /></span>}
      <span className="label-tile-foot"><span>{row.number}{row.kind !== 'text' && row.name ? ` · ${row.name}` : ''}</span>{row.is_check && <Badge tone="info">{t('label.check')}</Badge>}<Badge tone={TONES[row.state]}>{t(`label.state.${row.state}`)}</Badge></span></button></li>; })}</ul>
    {rows && rows.length < count && <Button type="button" onClick={() => setPages(value => value + 1)}>{t('label.more', { count: count - rows.length })}</Button>}
  </div>;
}

const share = (part: number, whole: number) => `${Math.round(part / whole * 100)}%`;

/** How the team is doing, and the finished labels to take away. */
export function ReportView({ token, room, tick, mayChange, onChanged }: { token: string; room: Room; tick: number; mayChange: boolean; onChanged: (room: Room) => void }) {
  const [report, setReport] = useState<Report | null>(null), [error, setError] = useState(''), [saved, setSaved] = useState(''), [busy, setBusy] = useState(false);
  useEffect(() => {
    const stop = new AbortController();
    loadReport(token, room.room_id, stop.signal).then(setReport).catch(e => { if (!stop.signal.aborted) setError(errorMessage(e)); });
    return () => stop.abort();
  }, [token, room.room_id, tick]);
  const run = async (work: () => Promise<unknown>) => { setBusy(true); setError(''); try { await work(); } catch (e) { setError(errorMessage(e)); } finally { setBusy(false); } };
  const { settled, items } = room.progress;
  return <div className="label-report">
    {error && <Notice tone="error" role="alert">{error}</Notice>}
    {report && <StatRow>
      <Stat label={t('label.settled')} value={`${settled} / ${items}`} />
      <Stat label={t('label.matchRate')} value={report.compared ? share(report.matched, report.compared) : t('label.noneYet')} hint={t('label.matchRateHint')} />
      <Stat label={t('label.toTalk')} value={room.progress.talk} tone={room.progress.talk ? 'caution' : 'neutral'} />
    </StatRow>}
    {!!report?.mixed_up.length && <Card padded className="label-sheet"><h3>{t('label.mixedUp')}</h3><ul className="label-lines">{report.mixed_up.map(pair => <li key={pair.labels.join()}>
      <span className="label-chips">{pair.labels.map(label => <span key={label} className="label-chip" data-slot={slotOf(room.labels, label)}>{label}</span>)}</span><span>{tp('label.times', pair.times)}</span></li>)}</ul>
      <p>{t('label.mixedUpHint')}</p></Card>}
    {!!report?.people.length && <Card padded className="label-sheet"><h3>{t('label.team')}</h3><ul className="label-lines">{report.people.map(one => <li key={one.name}><strong>{one.name}</strong>
      <span>{tp('label.answers', one.answers)}{one.compared > 0 && ` · ${t('label.matched', { share: share(one.matched, one.compared) })}`}</span></li>)}</ul></Card>}
    {report?.model && <ModelReport token={token} room={room} model={report.model} mayChange={mayChange} onChanged={onChanged} />}
    {settled > 0 && room.tool !== 'write' && report && <Card padded className="label-sheet"><h3>{t('label.labels')}</h3><ul className="label-lines">{report.labels.map(one => <li key={one.label}>
      <span className="label-chip" data-slot={slotOf(room.labels, one.label)}>{one.label}</span><span>{one.items}</span></li>)}</ul></Card>}
    <Card padded className="label-sheet"><h3>{t('label.takeOut')}</h3><p>{settled ? tp('label.takeOutCount', settled) : t('label.takeOutNone')}</p>
      <div className="label-actions">
        {!room.trainable && mayChange && <Button type="button" variant="primary" disabled={busy} onClick={() => run(async () => { const made = await makeExamples(token, room.room_id); setSaved(tp('label.examplesSaved', made.rows, { name: made.name })); })}><Sparkles size={16} aria-hidden="true" />{t('label.toExamples')}</Button>}
        {(['jsonl', 'csv', ...(room.tool === 'mark' ? ['coco' as const] : [])] as const).map(kind => <Button key={kind} type="button" disabled={busy || !settled} onClick={() => run(() => saveLabels(token, room, kind))}><Download size={16} aria-hidden="true" />{t(`label.file.${kind}`)}</Button>)}
      </div>
      {saved && <Notice tone="success" role="status">{saved} <LinkButton size="sm" href="#datasets">{t('label.seeExamples')}</LinkButton></Notice>}
      {!room.trainable && !!report?.model?.seen.of && <p className="label-hint">{t('label.ai.notInTest')}</p>}
      {(room.trainable === 'answers' || room.trainable === 'kinds') && <p className="label-hint">{t(`label.noTraining.${room.trainable}`)}</p>}
    </Card>
  </div>;
}

/** How good the model's suggestions are, where it goes wrong, and a rule that would teach it. */
function ModelReport({ token, room, model, mayChange, onChanged }: { token: string; room: Room; model: NonNullable<Report['model']>; mayChange: boolean; onChanged: (room: Room) => void }) {
  const [rule, setRule] = useState(''), [busy, setBusy] = useState(false), [error, setError] = useState(''), [saved, setSaved] = useState(false);
  if (!model.unseen.of && !model.seen.of) return null;
  const run = async (work: () => Promise<void>) => { setBusy(true); setError(''); setSaved(false); try { await work(); } catch (e) { setError(errorMessage(e)); } finally { setBusy(false); } };
  const chip = (label: string) => <span className="label-chip" data-slot={slotOf(room.labels, label)}>{label}</span>;
  return <Card padded className="label-sheet"><h3><Sparkles size={16} aria-hidden="true" />{t('label.ai.title')}</h3>
    {model.unseen.of > 0 && <p>{t('label.ai.unseen', model.unseen)}</p>}
    {model.seen.of > 0 && <p>{t('label.ai.seen', model.seen)}</p>}
    {model.differ.length > 0 && <ul className="label-lines">{model.differ.map(pair => <li key={`${pair.suggested}/${pair.answer}`}>
      <span>{t('label.ai.differModel')} {chip(pair.suggested)} · {t('label.ai.differTeam')} {chip(pair.answer)} · {tp('label.times', pair.times)}</span>
      {mayChange && room.helper && <Button type="button" size="sm" disabled={busy} onClick={() => run(async () => setRule(await proposeRule(token, room.room_id, pair.suggested, pair.answer)))}>{t('label.ai.propose')}</Button>}</li>)}</ul>}
    {rule && <><MultilineControl label={t('label.ai.rule')} hint={t('label.ai.ruleHint')} rows={3} dir="auto" value={rule} maxLength={2000} onChange={event => setRule(event.target.value)} />
      <div className="label-actions"><Button type="button" variant="primary" size="sm" disabled={busy || !rule.trim()} onClick={() => run(async () => { onChanged(await changeRoom(token, room.room_id, { guide: [room.guide.trim(), rule.trim()].filter(Boolean).join('\n') })); setRule(''); setSaved(true); })}>{t('label.ai.addRule')}</Button>
        <Button type="button" variant="quiet" size="sm" onClick={() => setRule('')}>{t('common.cancel')}</Button></div></>}
    {saved && <p role="status">{t('label.ai.ruleSaved')}</p>}
    {error && <Notice tone="error" role="alert">{error}</Notice>}
  </Card>;
}

export function RoomSettings({ token, room, onChanged }: { token: string; room: Room; onChanged: (room: Room) => void }) {
  const [draft, setDraft] = useState({ name: room.name, question: room.question, guide: room.guide, labels: room.labels, answers_needed: room.answers_needed });
  const [state, setState] = useState<'' | 'saving' | 'saved'>(''), [error, setError] = useState(''), [asking, setAsking] = useState(false);
  const set = (fresh: Partial<typeof draft>) => { setDraft(value => ({ ...value, ...fresh })); setState(''); };
  async function save(event: FormEvent) {
    event.preventDefault(); setState('saving'); setError('');
    try { onChanged(await changeRoom(token, room.room_id, draft)); setState('saved'); } catch (e) { setError(errorMessage(e)); setState(''); }
  }
  async function remove() {
    setState('saving'); setError('');
    try { await deleteRoom(token, room.room_id); window.location.hash = 'label'; } catch (e) { setError(errorMessage(e)); setState(''); setAsking(false); }
  }
  return <form className="label-new" onSubmit={save}>
    <TextControl label={t('label.question')} value={draft.question} onChange={event => set({ question: event.target.value })} maxLength={500} required />
    {room.tool !== 'write' && <LabelsField labels={draft.labels} kept={room.labels} onChange={labels => set({ labels })} />}
    <MultilineControl label={t('label.guide')} hint={t('label.guideHint')} rows={5} dir="auto" value={draft.guide} onChange={event => set({ guide: event.target.value })} maxLength={20000} />
    <div className="label-row"><TextControl label={t('label.name')} value={draft.name} onChange={event => set({ name: event.target.value })} maxLength={120} required /><NeededSelect value={draft.answers_needed} onChange={answers_needed => set({ answers_needed })} /></div>
    {error && <Notice tone="error" role="alert">{error}</Notice>}
    <div className="label-actions"><Button type="submit" variant="primary" disabled={state === 'saving'}>{t('label.save')}</Button>{state === 'saved' && <span role="status">{t('label.saved')}</span>}
      <Button type="button" variant="quiet" onClick={() => setAsking(true)}><Trash2 size={16} aria-hidden="true" />{t('label.delete')}</Button></div>
    <Dialog open={asking} onClose={() => setAsking(false)} title={t('label.deleteTitle', { name: room.name })} footer={<><Button type="button" variant="quiet" onClick={() => setAsking(false)}>{t('common.cancel')}</Button>
      <Button type="button" variant="primary" disabled={state === 'saving'} onClick={() => void remove()}><Trash2 size={16} aria-hidden="true" />{t('label.delete')}</Button></>}><p>{t('label.deleteText')}</p></Dialog>
  </form>;
}

/** The room's rules: what whoever opened it wrote, and what the team agreed on while talking. */
export function Rules({ room }: { room: Room }) {
  if (!room.guide && !room.decisions.length) return null;
  return <Section level={3} title={t('label.rules')} collapsible className="label-rules">
    {room.guide && <p dir="auto">{room.guide}</p>}
    {room.decisions.length > 0 && <ul>{[...room.decisions].reverse().map((one, index) => <li key={index}><span dir="auto">{one.text}</span> <small>{t('label.ruleFrom', { name: one.by, number: one.item })}</small></li>)}</ul>}
  </Section>;
}
