import { useCallback, useContext, useEffect, useRef, useState } from 'react';
import { ArrowLeft, ArrowRight, Check, CircleHelp, Link2, MessageSquare, Users } from 'lucide-react';
import { Badge, Button, Card, Checkbox, LinkButton, Notice, SegmentedControl, TextControl } from '../ui';
import { EmptyState } from '../shared/Feedback';
import { useCanReview, useReviewOnly } from '../access/Access';
import { LiveAvatar, LiveContext } from '../shell/live-context';
import { people } from '../../api/live';
import {
  LABELING_EVENT, answerWords, comment, decide, loadItem, loadItems, loadRoom, nextItem, ready, roomInHash, sendAnswer, startingAnswer, stepTogether, undecide,
  type Added, type Answer, type Item, type Room, type Round,
} from '../../api/labeling';
import { ApiRequestError, errorMessage } from '../../api/client';
import { t, tp } from '../../i18n';
import { AnswerPanel, AnswerText } from './AnswerPanel';
import { AddedNotice } from './AddedNotice';
import { DropArea, bringIn, broughtCount, type Brought } from './NewRoom';
import { ItemsView, ReportView, RoomSettings, Rules, type Show } from './RoomViews';
import { Stage } from './Stage';
import { GroupsView, SuggestBar, SuggestedAnswer, useSuggesting } from './Suggestions';

type View = 'work' | 'items' | 'report' | 'settings';
const HERE_EVERY_MS = 5000;
const TYPING = 'input:not([type=checkbox]):not([type=radio]):not([type=range]), textarea, select, dialog, [contenteditable="true"]';

/** One labeling room: the item in the middle, the answer beside it, and the team around it. */
export function RoomScreen({ token, id, justAdded }: { token: string; id: string; justAdded: Added | null }) {
  const [room, setRoom] = useState<Room | null>(null), [item, setItem] = useState<Item | null>(null), [draft, setDraft] = useState<Answer>({});
  const [view, setView] = useState<View>('work'), [show, setShow] = useState<Show>('all'), [tick, setTick] = useState(0);
  const [label, setLabel] = useState(''), [selected, setSelected] = useState(-1), [looking, setLooking] = useState('');
  const [busy, setBusy] = useState(false), [error, setError] = useState(''), [said, setSaid] = useState(''), [gone, setGone] = useState(false);
  const [finished, setFinished] = useState(false), [joined, setJoined] = useState(false), [added, setAdded] = useState(justAdded), [adding, setAdding] = useState('');
  const [remark, setRemark] = useState(''), [asRule, setAsRule] = useState(false), [grouping, setGrouping] = useState(false);
  const pick = useRef<((label: string) => boolean) | null>(null), size = useRef<[number, number] | undefined>(undefined);
  const queue = useRef(true), past = useRef<string[]>([]), skipped = useRef<number[]>([]), now = useRef({ item, joined, room, busy, draft }), alive = useRef(true);
  now.current = { item, joined, room, busy, draft };
  const mayLabel = useCanReview(), mayChange = !useReviewOnly();
  const suggesting = useSuggesting(token, room, mayChange, tick);
  const live = useContext(LiveContext);
  const others = live ? people(live.state).filter(peer => peer.page?.startsWith(`label/${id}`)) : [];
  const round = room?.together ?? null, hidden = joined && round?.phase === 'answer' && round.item === item?.item_id;

  const open = useCallback((fresh: Item | null) => {
    size.current = undefined;
    setItem(fresh); setFinished(!fresh); setSelected(-1); setLooking(''); setRemark(''); setAsRule(false);
    setDraft(startingAnswer(now.current.room ?? { tool: 'choose', several: false }, fresh));
    // Teammates on the same item share pointers, so the address says which one this is.
    window.location.replace(`#label/${id}${fresh ? `/${fresh.number}` : ''}`);
  }, [id]);
  const closeAdded = useCallback(() => setAdded(null), []);
  const run = useCallback(async (work: () => Promise<void>) => {
    setBusy(true); setError('');
    try { await work(); } catch (e) { if (alive.current) setError(errorMessage(e)); } finally { if (alive.current) setBusy(false); }
  }, []);
  const advance = useCallback(async (after: number) => { queue.current = true; open(await nextItem(token, id, after, skipped.current)); }, [token, id, open]);

  useEffect(() => {
    alive.current = true;
    const stop = new AbortController();
    (async () => {
      const found = await loadRoom(token, id, stop.signal);
      now.current.room = found; setRoom(found); setLabel(found.labels[0] ?? '');
      const { number } = roomInHash(window.location.hash);
      const row = number ? (await loadItems(token, id, { number }, stop.signal)).results[0] : undefined;
      if (row) { const linked = await loadItem(token, row.item_id, stop.signal); queue.current = !linked.mine && linked.state === 'open'; open(linked); }
      else if (mayLabel && found.progress.items) await advance(0);
      else setFinished(true);
    })().catch(e => { if (stop.signal.aborted) return; if (e instanceof ApiRequestError && e.status === 404) setGone(true); else setError(errorMessage(e)); });
    return () => { alive.current = false; stop.abort(); };
  }, [token, id, open, advance, mayLabel]);

  /** Take over what the server says about the round, and follow it to its item. */
  const follow = useCallback(async (state: { together: Round | null; progress: Room['progress'] }) => {
    if (!alive.current) return;
    setRoom(value => value && { ...value, ...state });
    const { item: current, joined: inRound } = now.current;
    if (!inRound) return;
    if (!state.together) { setJoined(false); setSaid(t('label.roundOver')); await advance(0); return; }
    const moved = state.together.item !== current?.item_id, was = now.current.room?.together;
    if (!moved && was?.phase === state.together.phase && JSON.stringify(was.people) === JSON.stringify(state.together.people) && state.together.phase === 'answer') return;
    const fresh = await loadItem(token, state.together.item);
    if (!alive.current || !now.current.joined) return;
    if (moved) { queue.current = false; open(fresh); } else setItem(fresh);
  }, [token, open, advance]);
  const here = useCallback(async () => { if (now.current.joined) await follow(await stepTogether(token, id, 'here')); }, [token, id, follow]);

  useEffect(() => {
    if (!joined) return;
    const timer = setInterval(() => { here().catch(() => { /* the next one may get through */ }); }, HERE_EVERY_MS);
    const leave = () => { void stepTogether(token, id, 'leave', '', true).catch(() => {}); };
    window.addEventListener('pagehide', leave);
    return () => { clearInterval(timer); window.removeEventListener('pagehide', leave); leave(); };
  }, [joined, token, id, here]);

  useEffect(() => {
    let timer: ReturnType<typeof setTimeout> | null = null;
    const changed = () => {
      if (timer) return;
      timer = setTimeout(() => {
        timer = null; setTick(value => value + 1);
        (async () => {
          if (now.current.joined) {
            await here();
            // A new rule or label reaches the round too. Where the round stands comes from "here" alone.
            const { together: _, ...fresh } = await loadRoom(token, id);
            if (alive.current) setRoom(value => value && { ...value, ...fresh });
          } else {
            const fresh = await loadRoom(token, id), current = now.current.item;
            if (!alive.current) return;
            setRoom(fresh);
            // Only the team's side is taken over. What this person is typing or drawing stays.
            if (current) { const seen = await loadItem(token, current.item_id); if (alive.current && now.current.item?.item_id === seen.item_id) {
              // A suggestion that arrives late is taken only if this person has not begun to answer.
              if (JSON.stringify(now.current.draft) === JSON.stringify(startingAnswer(fresh, now.current.item))) setDraft(startingAnswer(fresh, seen));
              setItem(seen);
            } }
          }
        })().catch(() => { /* a missed update is caught by the next one */ });
      }, 250);
    };
    window.addEventListener(LABELING_EVENT, changed);
    return () => { window.removeEventListener(LABELING_EVENT, changed); if (timer) clearTimeout(timer); };
  }, [token, id, here]);

  const refreshRoom = async () => { const fresh = await loadRoom(token, id); if (alive.current) { setRoom(fresh); setTick(value => value + 1); } };
  const submit = (value: Answer) => {
    if (!item || now.current.busy || !mayLabel || !ready(value)) return;
    const from = item;
    void run(async () => {
      const fresh = await sendAnswer(token, from.item_id, value, size.current);
      setDraft(value);
      if (from.is_check || fresh.is_check) { setItem(fresh); setSaid(t('label.answerSaved')); await refreshRoom(); return; }
      if (now.current.joined) { setItem(fresh); await here(); return; }
      if (!queue.current) { setItem(fresh); setSaid(t('label.answerSaved')); await refreshRoom(); return; }
      past.current.push(from.item_id);
      setSaid(t(fresh.state === 'talk' ? 'label.savedTalk' : 'label.savedNumber', { number: from.number }));
      await advance(from.number);
      // The next item is open: a fast hand may answer it while the counts still load.
      void refreshRoom().catch(() => {});
    });
  };
  const choose = (name: string) => {
    if (busy || !mayLabel || !room) return;
    if (room.tool === 'mark') {
      if (!pick.current?.(name) && selected >= 0 && draft.marks?.[selected]) setDraft({ marks: draft.marks.map((mark, index) => index === selected ? { ...mark, label: name } : mark) });
      setLabel(name);
    } else if (room.several) setDraft(value => ({ labels: value.labels?.includes(name) ? value.labels.filter(one => one !== name) : [...value.labels ?? [], name] }));
    else { setDraft({ labels: [name] }); submit({ labels: [name] }); }
  };
  const step = (name: 'start' | 'show' | 'next' | 'leave') => run(async () => {
    if (name === 'leave') { setJoined(false); now.current.joined = false; await advance(0); return; }
    if (name === 'start') { now.current.joined = true; setJoined(true); setSaid(''); setView('work'); }
    try { await follow(await stepTogether(token, id, name, item?.item_id)); } catch (e) { if (name === 'start') setJoined(false); throw e; }
  });
  const skip = () => { if (item && !joined) skipped.current.push(item.number); if (item && !joined) void run(() => advance(item.number)); };
  const back = () => { const last = past.current.pop(); if (last) void run(async () => { queue.current = false; open(await loadItem(token, last)); }); };
  const settle = (value: Answer) => item && run(async () => { setItem(await decide(token, item.item_id, value)); setLooking(''); await refreshRoom(); });
  // Enter takes the suggested label. With marks and several labels it is already in the answer, to correct.
  const offered = item && !item.mine && item.suggestion ? item.suggestion.value : null;
  const canGoOn = joined && round?.phase === 'talk';
  const done = () => { if (canGoOn) void step('next'); else submit(offered && !ready(draft) ? offered : draft); };

  // The latest handlers, for one listener on the window.
  const keys = useRef<(event: KeyboardEvent) => void>(() => {});
  keys.current = event => {
    const target = event.target as HTMLElement;
    if (view !== 'work' || (grouping && !joined) || !item || !room || !mayLabel || event.ctrlKey || event.metaKey || event.altKey || target.closest(TYPING)) return;
    const rtl = document.documentElement.dir === 'rtl', digit = /^Digit([1-9])$/.exec(event.code)?.[1] ?? /^Numpad([1-9])$/.exec(event.code)?.[1];
    const name = digit && room.tool !== 'write' ? room.labels[Number(digit) - 1] : undefined;
    if (name) choose(name);
    else if (event.key === '0') submit({ unsure: true });
    else if (event.key === 'Enter' && !(target.closest('button, a, summary') && !target.closest('[data-answer]'))) done();
    else if (event.key === (rtl ? 'ArrowLeft' : 'ArrowRight') && !target.matches('[type=range]')) { if (canGoOn) void step('next'); else skip(); }
    else if (event.key === (rtl ? 'ArrowRight' : 'ArrowLeft') && !target.matches('[type=range]')) back();
    else if ((event.key === 'Backspace' || event.key === 'Delete') && selected >= 0 && draft.marks) { setDraft({ marks: draft.marks.filter((_, index) => index !== selected) }); setSelected(-1); }
    else return;
    event.preventDefault();
  };
  useEffect(() => {
    const listen = (event: KeyboardEvent) => { if (!event.defaultPrevented) keys.current(event); };
    window.addEventListener('keydown', listen);
    return () => window.removeEventListener('keydown', listen);
  }, []);

  const bring = (brought: Brought) => void run(async () => {
    setAdded(null); setAdding(t('label.adding', { done: 0, all: broughtCount(brought) }));
    try { setAdded(await bringIn(token, id, brought, count => setAdding(t('label.adding', { done: count, all: broughtCount(brought) })))); } finally { setAdding(''); }
    await refreshRoom();
    if (!now.current.item && !now.current.joined) await advance(0);
  });

  if (gone) return <EmptyState kind="annotations" title={t('label.gone')} action={<LinkButton href="#label">{t('label.allRooms')}</LinkButton>} />;
  if (!room) return error ? <Notice tone="error" role="alert">{error}</Notice> : <p role="status">{t('label.loading')}</p>;
  const { items, settled, talk } = room.progress;
  const marking = room.tool === 'mark', theirs = item?.answers.find(one => one.person === looking)?.value ?? null;
  const peers = item?.answers.filter(one => !item.mine || JSON.stringify(one.value) !== JSON.stringify(item.mine) || item.state === 'talk') ?? [];
  const seen = !hidden && !!item && (!!item.mine || item.state === 'agreed' || item.state === 'decided');
  const isSettled = item?.state === 'agreed' || item?.state === 'decided';
  const dirty = !!item && JSON.stringify(draft) !== JSON.stringify(startingAnswer(room, item));

  // While the team talks, what everyone said comes first and the buttons to change an answer come after it.
  const talking = joined && round?.phase === 'talk';
  const teamSaid = item && !hidden && !item.is_check && item.answers.length > 0 && (seen ? <Card padded className="label-others"><h3>{t(isSettled ? 'label.teamAnswer' : 'label.whatTeamSaid')}</h3>
          {isSettled && item.final && <p className="label-final"><Check size={16} aria-hidden="true" /><AnswerText answer={item.final} room={room} item={item} />{item.settled_by && <small>{t('label.decidedBy', { name: item.settled_by })}</small>}</p>}
          {(item.answers.length > 1 || !item.mine) && <ul>{(isSettled ? item.answers : peers).map(one => <li key={one.person}><LiveAvatar peer={{ user: one.person, name: one.name }} size="sm" /><div><strong>{one.name}</strong>
            {one.value && <AnswerText answer={one.value} room={room} item={item} />}
            <div className="label-actions">{marking && one.value?.marks && <Button type="button" size="sm" variant="quiet" aria-pressed={looking === one.person} onClick={() => setLooking(looking === one.person ? '' : one.person)}>{t('label.lookAt')}</Button>}
              {mayLabel && item.state === 'talk' && one.value && !one.value.unsure && <Button type="button" size="sm" disabled={busy} onClick={() => void settle(one.value!)}>{t('label.useThis')}</Button>}</div></div></li>)}</ul>}
          {mayLabel && item.state === 'talk' && dirty && ready(draft) && !draft.unsure && !theirs && <Button type="button" size="sm" disabled={busy} onClick={() => void settle(draft)}>{t('label.useMine')}</Button>}
          {mayLabel && item.state === 'decided' && <Button type="button" size="sm" variant="quiet" disabled={busy} onClick={() => void run(async () => { setItem(await undecide(token, item.item_id)); await refreshRoom(); })}>{t('label.undecide')}</Button>}
        </Card> : <p className="label-hint">{t('label.hiddenUntil', { names: item.answers.map(one => one.name).join(', ') })}</p>);

  return <div className="label-room">
    <header className="label-head">
      <div className="label-title"><LinkButton href="#label" variant="quiet" size="sm">{t('label.allRooms')}</LinkButton><h2 dir="auto">{room.name}</h2>
        <progress value={settled} max={Math.max(1, items)} aria-label={t('label.settled')} /><span>{t('label.progress', { settled, items })}</span></div>
      <div className="label-actions">
        {others.length > 0 && <span className="label-people" aria-label={t('label.hereNow', { names: others.map(peer => peer.name).join(', ') })} role="img">{others.slice(0, 6).map(peer => <LiveAvatar key={peer.user} peer={peer} size="sm" />)}</span>}
        <Button type="button" size="sm" variant="quiet" onClick={() => void navigator.clipboard.writeText(`${window.location.origin}${window.location.pathname}#label/${id}`).then(() => setSaid(t('label.linkCopied')), () => setError(t('label.linkFailed')))}><Link2 size={16} aria-hidden="true" />{t('label.copyLink')}</Button>
        {mayLabel && items > 0 && (joined ? <Button type="button" size="sm" disabled={busy} onClick={() => void step('leave')}>{t('label.leaveRound')}</Button>
          : settled < items && <Button type="button" size="sm" variant="primary" disabled={busy} onClick={() => void step('start')}><Users size={16} aria-hidden="true" />{t(round ? 'label.joinRound' : 'label.startRound')}</Button>)}
      </div>
    </header>
    <SegmentedControl<View> label={t('label.views')} value={view} onChange={setView} options={[{ value: 'work', label: t('label.view.work') },
      { value: 'items', label: <>{t('label.view.items')}{talk > 0 && <Badge tone="caution">{tp('label.talkCount', talk)}</Badge>}</> }, { value: 'report', label: t('label.view.report') },
      ...(mayChange ? [{ value: 'settings' as const, label: t('label.view.settings') }] : [])]} />
    {error && <Notice tone="error" role="alert">{error}</Notice>}
    {added && <AddedNotice added={added} onClose={closeAdded} />}
    {adding && <Notice role="status">{adding}</Notice>}
    {round && !joined && mayLabel && <Notice tone="info">{t('label.roundOn', { name: round.leader })}</Notice>}

    {view === 'items' && <>{mayChange && <DropArea small disabled={busy} onBring={bring} />}<ItemsView token={token} room={room} show={show} onShow={setShow} tick={tick}
      onOpen={row => { setView('work'); if (joined) { setJoined(false); now.current.joined = false; } void run(async () => { queue.current = false; open(await loadItem(token, row.item_id)); }); }} /></>}
    {view === 'report' && <ReportView token={token} room={room} tick={tick} mayChange={mayChange} onChanged={fresh => { setRoom(fresh); setTick(value => value + 1); }} />}
    {view === 'settings' && <RoomSettings token={token} room={room} onChanged={setRoom} />}

    {view === 'work' && !joined && suggesting.state && <SuggestBar token={token} room={room} state={suggesting.state} error={suggesting.error} mayChange={mayChange} mayLabel={mayLabel}
      onState={fresh => { suggesting.setState(fresh); if (!fresh.on) { setGrouping(false); setTick(value => value + 1); } }} onRetry={suggesting.retry} onGroups={() => setGrouping(true)} />}
    {view === 'work' && !joined && grouping && <GroupsView token={token} room={room} onDone={count => { setSaid(tp('label.ai.groupSaved', count)); void refreshRoom(); }} onClose={() => { setGrouping(false); void run(() => advance(0)); }} />}

    {view === 'work' && !(grouping && !joined) && !item && finished && (items === 0 ? <>
      {mayChange ? <DropArea disabled={busy} onBring={bring} /> : <EmptyState kind="annotations" title={t('label.none.all')} />}</>
      : <EmptyState kind="annotations" title={t(settled === items ? 'label.allDone' : mayLabel ? 'label.yoursDone' : 'label.lookOnly')} description={settled === items ? t('label.allDoneMore') : talk ? tp('label.waitingTalk', talk) : mayLabel ? t('label.yoursDoneMore') : undefined}
          action={<div className="label-actions">{talk > 0 && <Button type="button" variant="primary" onClick={() => { setShow('talk'); setView('items'); }}>{t('label.openTalk')}</Button>}
            <Button type="button" variant={talk ? 'secondary' : 'primary'} onClick={() => setView(settled === items ? 'report' : 'items')}>{t(settled === items ? 'label.view.report' : 'label.view.items')}</Button></div>} />)}

    {view === 'work' && !(grouping && !joined) && item && <div className="label-work">
      <div className="label-stage">
        <p className="label-question" dir="auto">{room.question}</p>
        <Stage key={item.item_id} item={item} labels={room.labels} label={label} marking={marking} marks={(theirs ?? draft).marks ?? (marking && item.final?.marks && !item.mine ? item.final.marks : [])} selected={theirs ? -1 : selected}
          readOnly={!mayLabel || !!theirs} pick={pick} onMarks={marks => setDraft({ marks })} onSelect={setSelected} onSize={value => { size.current = value; }} />
        <p className="label-foot"><span>{t('label.itemNumber', { number: item.number })}{item.kind !== 'text' && item.name ? ` · ${item.name}` : ''}</span>{item.is_check && <Badge tone="info">{t('label.check')}</Badge>}<Badge tone={item.state === 'talk' ? 'caution' : isSettled ? 'success' : 'neutral'}>{t(`label.state.${item.state}`)}</Badge></p>
      </div>
      <div className="label-side">
        {joined && round && <Card padded className="label-round"><h3>{t(round.phase === 'answer' ? 'label.everyoneAnswers' : isSettled ? 'label.youAgree' : 'label.timeToTalk')}</h3>
          {!talking && <ul className="label-present">{round.people.map(one => <li key={one.id}><LiveAvatar peer={{ user: one.id, name: one.name }} size="sm" /><span>{one.name}</span>{one.answered && <Check size={16} role="img" aria-label={t('label.answered')} />}</li>)}</ul>}
          <div className="label-actions">{round.phase === 'answer' ? round.people.some(one => one.answered) && <Button type="button" size="sm" disabled={busy} onClick={() => void step('show')}>{t('label.showNow')}</Button>
            : <Button type="button" size={isSettled ? undefined : 'sm'} variant={isSettled ? 'primary' : 'secondary'} disabled={busy} onClick={() => void step('next')}>{t(isSettled ? 'label.nextItem' : 'label.leaveItem')}</Button>}</div></Card>}
        {talking && teamSaid}
        {mayLabel && <Card padded className="label-answer" aria-label={t('label.yourAnswer')}>
          {item.is_check && !item.mine && <p className="label-hint">{t('label.checkHint')}</p>}
          {!item.mine && <SuggestedAnswer item={item} room={room} disabled={busy} onAccept={room.tool === 'choose' && !room.several ? submit : null} />}
          <AnswerPanel room={room} item={item} draft={draft} label={label} selected={selected} disabled={busy && room.tool === 'write'} onPick={choose} onDraft={setDraft} onSelect={setSelected} onSubmit={() => submit(draft)} />
          {item.is_check && item.mine && item.check_result && <Notice tone={item.check_result.correct ? 'success' : 'error'} role="status" aria-live="polite">
            {item.check_result.correct ? t('label.checkCorrect') : t('label.checkWrong', { answer: answerWords(item.check_result.expected) })}
          </Notice>}
          <div className="label-actions">
            {(room.tool !== 'choose' || room.several) && <Button type="button" variant={canGoOn ? 'secondary' : 'primary'} disabled={busy || !ready(draft)} onClick={() => submit(draft)}><Check size={16} aria-hidden="true" />{t(marking && !draft.marks?.length ? 'label.nothingHere' : 'label.done')}</Button>}
            <Button type="button" variant="quiet" aria-pressed={!!draft.unsure} disabled={busy} onClick={() => { setDraft({ unsure: true }); submit({ unsure: true }); }}><CircleHelp size={16} aria-hidden="true" />{t('label.unsure')}</Button>
          </div>
          {!joined && <div className="label-actions label-steps">
            <Button type="button" size="sm" variant="quiet" disabled={busy || !past.current.length} onClick={back}><ArrowLeft className="label-flip" size={16} aria-hidden="true" />{t('label.back')}</Button>
            <Button type="button" size="sm" variant="quiet" disabled={busy} onClick={skip}>{t(item.mine ? 'label.nextItem' : 'label.skip')}<ArrowRight className="label-flip" size={16} aria-hidden="true" /></Button></div>}
          <p className="label-hint label-keys">{t(room.tool === 'write' ? 'label.keysWrite' : room.tool === 'mark' ? 'label.keysMark' : room.several ? 'label.keysSeveral' : 'label.keysChoose')}</p>
        </Card>}
        <p className="label-said" role="status">{said}</p>
        {!talking && teamSaid}
        {seen && <Card padded className="label-comments"><h3><MessageSquare size={16} aria-hidden="true" />{t('label.talkTitle')}</h3>
          {item.comments.length > 0 && <ul>{item.comments.map(one => <li key={one.comment_id}><strong>{one.name}</strong> <span dir="auto">{one.text}</span></li>)}</ul>}
          {mayLabel && <form onSubmit={event => { event.preventDefault(); if (remark.trim()) void run(async () => { setItem(await comment(token, item.item_id, remark.trim(), asRule)); setRemark(''); setAsRule(false); await refreshRoom(); }); }}>
            <TextControl label={t('label.remark')} value={remark} maxLength={2000} dir="auto" onChange={event => setRemark(event.target.value)} />
            {remark.trim() && <><Checkbox label={t('label.asRule')} checked={asRule} onChange={event => setAsRule(event.target.checked)} /><Button type="submit" size="sm" disabled={busy}>{t('label.send')}</Button></>}
          </form>}</Card>}
        <Rules room={room} />
      </div>
    </div>}
  </div>;
}
