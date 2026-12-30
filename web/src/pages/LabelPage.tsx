import { useEffect, useState } from 'react';
import { ListPlus, Users } from 'lucide-react';
import { Badge, Button, Dialog, MultilineControl, Notice, Section } from '../components/ui';
import { EmptyState } from '../components/shared/Feedback';
import { useReviewOnly } from '../components/access/Access';
import { DropArea, NewRoom, type Brought } from '../components/labeling/NewRoom';
import { RoomScreen } from '../components/labeling/RoomScreen';
import { LABELING_EVENT, loadRooms, roomInHash, type Added, type Room } from '../api/labeling';
import { errorMessage } from '../api/client';
import { t, tp } from '../i18n';
import './styles/label.css';

/** A team labels anything together: text, images, drawings, video and sound. */
export function LabelPage({ token, refreshKey }: { token: string; refreshKey?: number }) {
  const [open, setOpen] = useState(() => roomInHash(window.location.hash).room), [added, setAdded] = useState<Added | null>(null);
  const [rooms, setRooms] = useState<Room[] | null>(null), [error, setError] = useState(''), [tick, setTick] = useState(0);
  const [brought, setBrought] = useState<Brought | null>(null), [pasting, setPasting] = useState(false), [text, setText] = useState('');
  const mayOpen = !useReviewOnly();
  useEffect(() => {
    const follow = () => { const { room } = roomInHash(window.location.hash); setOpen(room); if (!room) setAdded(null); };
    const changed = () => setTick(value => value + 1);
    window.addEventListener('hashchange', follow); window.addEventListener(LABELING_EVENT, changed);
    return () => { window.removeEventListener('hashchange', follow); window.removeEventListener(LABELING_EVENT, changed); };
  }, []);
  useEffect(() => {
    if (open) return;
    const stop = new AbortController();
    loadRooms(token, stop.signal).then(found => { setRooms(found); setError(''); }).catch(e => { if (!stop.signal.aborted) setError(errorMessage(e)); });
    return () => stop.abort();
  }, [token, refreshKey, open, tick]);

  if (open) return <RoomScreen key={open} token={token} id={open} justAdded={added} />;
  const lines = text.split(/\r?\n/).map(line => line.trim()).filter(Boolean);
  return <div className="label-page">
    {error && <Notice tone="error" role="alert">{error}</Notice>}
    {mayOpen && (brought
      ? <Section title={t('label.newTitle')}><NewRoom token={token} brought={brought} taken={rooms?.map(room => room.name) ?? []} onCancel={() => setBrought(null)} onOpened={(room, result) => { setAdded(result); setBrought(null); window.location.hash = `label/${room.room_id}`; }} /></Section>
      : <><DropArea onBring={setBrought} /><div className="label-actions"><Button type="button" variant="quiet" onClick={() => setPasting(true)}><ListPlus size={16} aria-hidden="true" />{t('label.pasteText')}</Button></div></>)}
    {rooms === null ? !error && <p role="status">{t('label.loading')}</p> : rooms.length === 0 ? !brought && <EmptyState kind="annotations" title={t('label.noRooms')} description={t(mayOpen ? 'label.noRoomsMore' : 'label.noRoomsReview')} />
      : <Section title={t('label.rooms')}><ul className="label-rooms">{rooms.map(room => <li key={room.room_id}><a className="label-card" href={`#label/${room.room_id}`}>
        <strong dir="auto">{room.name}</strong><span dir="auto">{room.question}</span>
        <progress value={room.progress.settled} max={Math.max(1, room.progress.items)} aria-label={t('label.settled')} />
        <span className="label-card-foot">{t('label.progress', { settled: room.progress.settled, items: room.progress.items })}
          {room.progress.talk > 0 && <Badge tone="caution">{tp('label.talkCount', room.progress.talk)}</Badge>}
          {room.together && <Badge tone="running"><Users size={14} aria-hidden="true" />{tp('label.togetherNow', room.together.people.length)}</Badge>}</span></a></li>)}</ul></Section>}
    <Dialog open={pasting} onClose={() => setPasting(false)} title={t('label.pasteText')} footer={<Button type="button" variant="primary" disabled={!lines.length} onClick={() => { setPasting(false); setBrought({ files: [], texts: lines }); setText(''); }}>{t('label.goOn')}</Button>}>
      <MultilineControl label={t('label.pasteLabel')} rows={10} dir="auto" value={text} onChange={event => setText(event.target.value)} /></Dialog>
  </div>;
}
