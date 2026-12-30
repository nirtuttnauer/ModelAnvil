import { useCallback, useEffect, useRef, useState } from 'react';
import { Check, Layers, Sparkles, X } from 'lucide-react';
import { Badge, Button, Card, Checkbox, Dialog, LinkButton, Notice, Radio } from '../ui';
import { TeacherTerms } from '../models/TeacherTerms';
import { listTeachers, type TeacherChoice } from '../../api/model-builds';
import {
  LABELING_EVENT, acceptGroup, loadGroups, loadSuggesting, slotOf, stepSuggesting, type Answer, type Group, type Item, type Room, type Suggesting,
} from '../../api/labeling';
import { errorMessage } from '../../api/client';
import { t, tp } from '../../i18n';
import { AnswerText } from './AnswerPanel';

const AGAIN_MS = 15_000;

/** What the room's model is doing. While somebody who may change the room has it open, their browser keeps the model going. */
export function useSuggesting(token: string, room: Room | null, mayDrive: boolean, tick: number) {
  const [state, setState] = useState<Suggesting | null>(null), [error, setError] = useState(''), [round, setRound] = useState(0);
  const id = room?.tool === 'write' ? '' : room?.room_id ?? '';
  const load = useCallback(async (signal?: AbortSignal) => { if (id) setState(await loadSuggesting(token, id, signal)); }, [token, id]);
  useEffect(() => {
    const stop = new AbortController();
    load(stop.signal).catch(() => { /* the room works without suggestions */ });
    return () => stop.abort();
  }, [load, tick]);
  const due = mayDrive && !!state?.on && state.left > 0 && !error;
  useEffect(() => {
    if (!due) return;
    let over = false, timer: ReturnType<typeof setTimeout> | undefined;
    void (async () => {
      try {
        const fresh = await stepSuggesting(token, id, 'work');
        if (over) return;
        const wait = () => { timer = setTimeout(() => setRound(value => value + 1), fresh.made ? 0 : AGAIN_MS); };
        setState(fresh);
        if (fresh.made) window.dispatchEvent(new Event(LABELING_EVENT));
        if (fresh.left) wait();
      } catch (e) { if (!over) setError(errorMessage(e)); }
    })();
    return () => { over = true; clearTimeout(timer); };
  }, [due, round, token, id]);
  return { state, error, setState, retry: () => setError('') };
}

/** One line above the item: offer suggestions, or say how far they are and what can be done with them. */
export function SuggestBar({ token, room, state, error, mayChange, mayLabel, onState, onRetry, onGroups }: {
  token: string; room: Room; state: Suggesting; error: string; mayChange: boolean; mayLabel: boolean;
  onState: (state: Suggesting) => void; onRetry: () => void; onGroups: () => void;
}) {
  const [choosing, setChoosing] = useState(false), [busy, setBusy] = useState(false), [failed, setFailed] = useState('');
  const stop = async () => { setBusy(true); setFailed(''); try { onState(await stepSuggesting(token, room.room_id, 'stop')); } catch (e) { setFailed(errorMessage(e)); } finally { setBusy(false); } };
  if (!state.on) return state.able || !mayChange || room.progress.settled >= room.progress.items ? null : <div className="label-actions">
    <Button type="button" size="sm" onClick={() => setChoosing(true)}><Sparkles size={16} aria-hidden="true" />{t('label.ai.offer')}</Button>
    {choosing && <ChooseHelper token={token} room={room} outside={state.outside ?? []} onClose={() => setChoosing(false)} onStarted={fresh => { setChoosing(false); onRetry(); onState(fresh); }} />}
  </div>;
  return <div className="label-ai" role="group" aria-label={t('label.ai.title')}>
    <Sparkles size={16} aria-hidden="true" />
    <span>{t('label.ai.by', { model: state.name ?? '' })}{state.provider ? ` · ${state.provider}` : ''}</span>
    {!!state.left && <Badge tone="running">{tp('label.ai.left', state.left)}</Badge>}
    {!!state.unsure && <Badge tone="caution">{tp('label.ai.unsureFirst', state.unsure)}</Badge>}
    <span className="label-actions label-ai-end">
      {mayLabel && room.tool === 'choose' && !room.several && (state.sure ?? 0) > 1 && <Button type="button" size="sm" onClick={onGroups}><Layers size={16} aria-hidden="true" />{t('label.ai.groups')}</Button>}
      {mayChange && <Button type="button" size="sm" variant="quiet" disabled={busy} onClick={() => void stop()}>{t('label.ai.stop')}</Button>}</span>
    {(error || failed) && <Notice tone="error" role="alert">{error || failed} {error && <Button type="button" size="sm" onClick={onRetry}>{t('label.ai.retry')}</Button>}</Notice>}
  </div>;
}

/** Which model, and what leaves this computer with it. Nothing outside is chosen for anybody. */
function ChooseHelper({ token, room, outside, onClose, onStarted }: { token: string; room: Room; outside: NonNullable<Suggesting['outside']>; onClose: () => void; onStarted: (state: Suggesting) => void }) {
  const [local, setLocal] = useState<TeacherChoice[] | null>(null), [value, setValue] = useState(''), [busy, setBusy] = useState(false), [error, setError] = useState('');
  useEffect(() => {
    const stop = new AbortController();
    listTeachers(token, stop.signal).then(found => { const here = found.filter(model => model.owned_by !== 'external-provider'); setLocal(here); if (here.length === 1) setValue(here[0].id); })
      .catch(e => { if (!stop.signal.aborted) { setLocal([]); setError(errorMessage(e)); } });
    return () => stop.abort();
  }, [token]);
  const far = outside.find(model => model.id === value);
  const start = async () => { setBusy(true); setError(''); try { onStarted(await stepSuggesting(token, room.room_id, 'start', value)); } catch (e) { setError(errorMessage(e)); setBusy(false); } };
  return <Dialog open onClose={onClose} title={t('label.ai.offer')} footer={<><Button type="button" variant="quiet" onClick={onClose}>{t('common.cancel')}</Button>
    <Button type="button" variant="primary" disabled={!value || busy} onClick={() => void start()}>{t('label.ai.start')}</Button></>}>
    <div className="label-new">
      <p>{t('label.ai.how')}</p>
      <fieldset className="label-helpers"><legend>{t('build.choice.which')}</legend>
        {local === null && <p role="status">{t('label.loading')}</p>}
        {local?.map(model => <Radio key={model.id} name="label-helper" checked={value === model.id} onChange={() => setValue(model.id)} label={model.name} hint={t('label.ai.staysHere')} />)}
        {outside.map(model => <Radio key={model.id} name="label-helper" checked={value === model.id} onChange={() => setValue(model.id)} label={model.name} hint={t('label.ai.outside', { provider: model.provider ?? '' })} />)}
        {local?.length === 0 && <p className="label-hint">{t('build.choice.localNone')} <LinkButton size="sm" href="#models">{t('nav.models')}</LinkButton></p>}
      </fieldset>
      {far && <div role="status"><p><strong>{t('label.ai.receives', { provider: far.provider ?? '' })}</strong>{far.host && far.host !== far.provider ? ` ${t('build.choice.address', { host: far.host })}` : ''}</p>
        <p>{t('label.ai.cost')}</p><TeacherTerms terms={far.terms} provider={far.provider} /></div>}
      {error && <Notice tone="error" role="alert">{error}</Notice>}
    </div>
  </Dialog>;
}

/** What the model suggests for the open item. It stays a suggestion until this person answers. */
export function SuggestedAnswer({ item, room, disabled, onAccept }: { item: Item; room: Room; disabled: boolean; onAccept: ((answer: Answer) => void) | null }) {
  const { suggestion } = item;
  if (!suggestion) return null;
  return <div className="label-suggested" data-unsure={!suggestion.sure || undefined}>
    <p><Sparkles size={16} aria-hidden="true" /><strong>{t(suggestion.sure ? 'label.ai.suggested' : 'label.ai.guess')}</strong> <AnswerText answer={suggestion.value} room={room} item={item} /></p>
    {onAccept && <Button type="button" size="sm" disabled={disabled} onClick={() => onAccept(suggestion.value)}><Check size={16} aria-hidden="true" />{t('label.ai.accept')} <kbd className="label-keys" aria-hidden="true">Enter</kbd></Button>}
  </div>;
}

/** Items the model is sure of, one label at a time. What looks unlike the rest is set aside and not ticked. */
export function GroupsView({ token, room, onDone, onClose }: { token: string; room: Room; onDone: (accepted: number) => void; onClose: () => void }) {
  const [groups, setGroups] = useState<Group[] | null>(null), [at, setAt] = useState(0), [ticked, setTicked] = useState<Set<string>>(new Set()), [busy, setBusy] = useState(false), [error, setError] = useState('');
  const heading = useRef<HTMLHeadingElement>(null);
  const show = useCallback((found: Group[], index: number) => { setGroups(found); setAt(index); setTicked(new Set(found[index]?.items.filter(item => !item.odd).map(item => item.item_id))); }, []);
  useEffect(() => {
    const stop = new AbortController();
    loadGroups(token, room.room_id, stop.signal).then(found => show(found, 0)).catch(e => { if (!stop.signal.aborted) setError(errorMessage(e)); });
    return () => stop.abort();
  }, [token, room.room_id, show]);
  useEffect(() => { heading.current?.focus(); }, [at, groups]);
  const group = groups?.[at];
  const go = async () => {
    setBusy(true); setError('');
    try { onDone(await acceptGroup(token, room.room_id, [...ticked])); show(groups!, at + 1); } catch (e) { setError(errorMessage(e)); } finally { setBusy(false); }
  };
  const line = (item: Group['items'][number]) => <li key={item.item_id}><Checkbox checked={ticked.has(item.item_id)} label={<span dir="auto">{item.text}</span>}
    onChange={() => setTicked(value => { const fresh = new Set(value); if (!fresh.delete(item.item_id)) fresh.add(item.item_id); return fresh; })} /></li>;
  if (!groups) return error ? <Notice tone="error" role="alert">{error}</Notice> : <p role="status">{t('label.loading')}</p>;
  const odd = group?.items.filter(item => item.odd) ?? [];
  return <Card padded className="label-sheet label-group">
    <div className="label-head"><h3 ref={heading} tabIndex={-1}>{group ? <>{t('label.ai.groupTitle')} <span className="label-chip" data-slot={slotOf(room.labels, group.label)}>{group.label}</span>?</> : t('label.ai.groupsDone')}</h3>
      <Button type="button" size="sm" variant="quiet" onClick={onClose}><X size={16} aria-hidden="true" />{t('label.ai.oneByOne')}</Button></div>
    {error && <Notice tone="error" role="alert">{error}</Notice>}
    {group ? <>
      <p>{t('label.ai.groupHow')}</p>
      <ul className="label-group-list">{group.items.filter(item => !item.odd).map(line)}</ul>
      {odd.length > 0 && <><h4>{t('label.ai.odd')}</h4><ul className="label-group-list">{odd.map(line)}</ul></>}
      {group.count > group.items.length && <p className="label-hint">{tp('label.ai.groupRest', group.count - group.items.length)}</p>}
      <div className="label-actions"><Button type="button" variant="primary" disabled={busy || !ticked.size} onClick={() => void go()}><Check size={16} aria-hidden="true" />{tp('label.ai.groupYes', ticked.size, { label: group.label })}</Button>
        <Button type="button" disabled={busy} onClick={() => show(groups, at + 1)}>{t('label.skip')}</Button></div>
    </> : <p>{t('label.ai.groupsDoneMore')}</p>}
  </Card>;
}
