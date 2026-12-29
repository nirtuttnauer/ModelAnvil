import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Pause, Play, Square, ZoomIn, ZoomOut } from 'lucide-react';
import { Button } from '../ui';
import { clock, pieces, slotOf, trimmed, type Box, type Item, type Mark } from '../../api/labeling';
import { t } from '../../i18n';
import { BoxLayer, placed } from './BoxLayer';

export type StageProps = {
  item: Item; labels: string[]; label: string; marks: Mark[]; selected: number; readOnly?: boolean; marking: boolean;
  onMarks: (marks: Mark[]) => void; onSelect: (index: number) => void; onSize?: (size: [number, number]) => void;
  /** Label buttons and number keys go through this, so each kind of item can answer to them. True when it made or ended a mark. */
  pick: React.RefObject<((label: string) => boolean) | null>;
};

const withBoxes = (marks: Mark[]) => marks.map((mark, index) => ({ mark, index })).filter(one => one.mark.w !== undefined);
const change = (marks: Mark[], index: number, fresh: Partial<Mark>) => marks.map((mark, at) => at === index ? { ...mark, ...fresh } : mark);

/** A small picture grows to a size that is easy to mark, up to four times its own, and always fits the screen. */
const filling = (natural: [number, number] | null) => natural?.[1] ? { inlineSize: `min(100%, ${natural[0] * 4}px, calc(var(--label-tallest) * ${natural[0] / natural[1]}))` } : undefined;

/** The item itself, at a size to work on. */
export function Stage(props: StageProps) {
  const { item } = props;
  if (item.kind === 'text') return <TextStage {...props} />;
  if (item.kind === 'image') return <ImageStage {...props} />;
  if (item.kind === 'svg') return <DrawingStage {...props} />;
  return <TimeStage {...props} />;
}

function position(node: Node, offset: number): number | null {
  const inText = node.nodeType === Node.TEXT_NODE;
  const piece = (inText ? node.parentElement : node as Element)?.closest<HTMLElement>('[data-start]');
  if (!piece) return null;
  return Number(piece.dataset.start) + (inText ? Array.from(node.textContent!.slice(0, offset)).length : offset ? Array.from(piece.textContent!).length : 0);
}

function TextStage({ item, labels, label, marks, selected, readOnly, marking, onMarks, onSelect, pick }: StageProps) {
  const box = useRef<HTMLDivElement>(null), chosen = useRef<{ start: number; end: number } | null>(null);
  const active = marking && !readOnly;
  useEffect(() => {
    if (!active) return;
    const follow = () => {
      const found = getSelection();
      chosen.current = null;
      if (!found?.rangeCount || found.isCollapsed || !box.current?.contains(found.anchorNode)) return;
      const range = found.getRangeAt(0), start = position(range.startContainer, range.startOffset);
      // A selection that runs past the text ends where the text ends.
      const end = position(range.endContainer, range.endOffset) ?? Array.from(item.text).length;
      if (start !== null) chosen.current = trimmed(item.text, start, end);
    };
    document.addEventListener('selectionchange', follow);
    return () => document.removeEventListener('selectionchange', follow);
  }, [active, item.text]);
  function add(name: string) {
    const range = chosen.current;
    if (!active || !range) return false;
    if (!marks.some(one => one.start === range.start && one.end === range.end && one.label === name)) { onMarks([...marks, { ...range, label: name }]); onSelect(marks.length); }
    getSelection()?.removeAllRanges(); chosen.current = null;
    return true;
  }
  pick.current = add;
  // A finger keeps adjusting the selection after it lifts, so on touch the label is tapped after the text is chosen.
  return <div ref={box} className="label-text" dir="auto" tabIndex={0} role="group" aria-label={t('label.theItem')}
    onPointerUp={event => { if (event.pointerType !== 'touch') setTimeout(() => pick.current?.(label)); }}>
    {pieces(item.text, marks).map(piece => piece.marks.length
      ? <mark key={piece.start} data-start={piece.start} className="label-span" data-slot={slotOf(labels, piece.marks.at(-1)!.label)} title={piece.marks.map(one => one.label).join(', ')}
          data-selected={piece.marks.includes(marks[selected]) || undefined} onClick={() => onSelect(marks.indexOf(piece.marks.at(-1)!))}>{piece.text}</mark>
      : <span key={piece.start} data-start={piece.start}>{piece.text}</span>)}
  </div>;
}

function ImageStage({ item, labels, label, marks, selected, readOnly, marking, onMarks, onSelect, onSize, pick }: StageProps) {
  const [zoom, setZoom] = useState(1), [natural, setNatural] = useState<[number, number] | null>(null), [broken, setBroken] = useState(false);
  pick.current = null;
  const add = (box: Box) => { onMarks([...marks, { ...box, label }]); onSelect(marks.length); };
  if (broken) return <p role="alert">{t('label.cantShow')}</p>;
  return <div className="label-picture">
    <div className="label-scroll" tabIndex={0} role="group" aria-label={t('label.theItem')}>
      <div className="label-frame" data-zoomed={zoom > 1 || undefined} style={zoom > 1 ? { inlineSize: `${zoom * 100}%` } : filling(natural)}>
        <img src={item.media ?? ''} alt={item.name || t('label.itemNumber', { number: item.number })} draggable={false}
          onError={() => setBroken(true)} onLoad={event => { const real: [number, number] = [event.currentTarget.naturalWidth, event.currentTarget.naturalHeight]; setNatural(real); onSize?.(real); }} />
        {marking && <BoxLayer marks={withBoxes(marks)} labels={labels} label={label} selected={selected} readOnly={readOnly} onSelect={onSelect}
          onDraw={add} onChange={(index, box) => onMarks(change(marks, index, box))} />}
      </div>
    </div>
    <div className="label-tools">
      <Button type="button" size="sm" variant="quiet" icon aria-label={t('label.zoomOut')} disabled={zoom <= 1} onClick={() => setZoom(value => Math.max(1, value / 1.5))}><ZoomOut size={16} aria-hidden="true" /></Button>
      <Button type="button" size="sm" variant="quiet" icon aria-label={t('label.zoomIn')} disabled={zoom >= 7} onClick={() => setZoom(value => value * 1.5)}><ZoomIn size={16} aria-hidden="true" /></Button>
      {marking && !readOnly && <Button type="button" size="sm" variant="quiet" onClick={() => add({ x: 0.35, y: 0.35, w: 0.3, h: 0.3 })}><Square size={16} aria-hidden="true" />{t('label.addBox')}</Button>}
    </div>
  </div>;
}

const partOf = (element: Element | null | undefined) => Number(element?.closest('[data-part]')?.getAttribute('data-part') ?? 0);

/** A drawing keeps its own shapes: a click marks a shape, and "whole group" widens it. It lives apart from the page's styles. */
function DrawingStage({ item, labels, label, marks, selected, readOnly, marking, onMarks, onSelect, pick }: StageProps) {
  const host = useRef<HTMLDivElement>(null), [drawing, setDrawing] = useState<SVGSVGElement | null>(null);
  const [places, setPlaces] = useState<Record<number, Box>>({}), [over, setOver] = useState(0);
  const active = marking && !readOnly;
  const count = useMemo(() => (item.text.match(/ data-part="/g) ?? []).length, [item.text]);
  useEffect(() => {
    const element = host.current!, root = element.shadowRoot ?? element.attachShadow({ mode: 'open' });
    const parsed = new DOMParser().parseFromString(item.text, 'image/svg+xml').documentElement;
    if (parsed.localName !== 'svg') { root.replaceChildren(); setDrawing(null); return; }
    const svg = document.importNode(parsed, true) as unknown as SVGSVGElement;
    const [width, height] = [svg.getAttribute('width'), svg.getAttribute('height')].map(value => parseFloat(value ?? ''));
    if (!svg.hasAttribute('viewBox') && width && height) svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
    svg.setAttribute('width', '100%'); svg.setAttribute('height', '100%');
    root.replaceChildren(svg);
    setDrawing(svg); setOver(0);
  }, [item.text]);
  const wanted = [...new Set([...marks.map(mark => mark.part!), over])].filter(Boolean).join();
  const measure = useCallback(() => {
    const area = host.current?.getBoundingClientRect();
    if (!drawing || !area?.width) return;
    setPlaces(Object.fromEntries(wanted.split(',').filter(Boolean).flatMap(part => {
      const found = drawing.querySelector(`[data-part="${part}"]`)?.getBoundingClientRect();
      return found ? [[part, { x: (found.left - area.left) / area.width, y: (found.top - area.top) / area.height, w: found.width / area.width, h: found.height / area.height }]] : [];
    })));
  }, [drawing, wanted]);
  useEffect(() => {
    measure();
    const watch = new ResizeObserver(measure);
    watch.observe(host.current!);
    return () => watch.disconnect();
  }, [measure]);
  function toggle(part: number) {
    if (!active || !part) return;
    const known = marks.findIndex(mark => mark.part === part);
    if (known >= 0 && marks[known].label === label) { onMarks(marks.filter((_, index) => index !== known)); onSelect(-1); }
    else if (known >= 0) { onMarks(change(marks, known, { label })); onSelect(known); }
    else { onMarks([...marks, { part, label }]); onSelect(marks.length); }
  }
  pick.current = null;
  const target = (event: React.SyntheticEvent) => partOf(event.nativeEvent.composedPath()[0] as Element);
  const wider = marks[selected] && drawing ? partOf(drawing.querySelector(`[data-part="${marks[selected].part}"]`)?.parentElement) : 0;
  function keys(event: React.KeyboardEvent) {
    const step = ({ ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 } as Record<string, number>)[event.key];
    if (!active || !count || (!step && !(event.key === ' ' && over))) return;
    event.preventDefault(); event.stopPropagation();
    if (step) setOver(value => (value ? value - 1 + step + count : step > 0 ? 0 : count - 1) % count + 1); else toggle(over);
  }
  const outline = (part: number, extra: object, name?: string) => places[part] && <span key={part} className="label-box" {...extra} style={placed(places[part])}>
    {name && <span className="label-box-name">{name}</span>}</span>;
  return <div className="label-picture">
    <div className="label-drawing" dir="ltr" style={drawing?.viewBox.baseVal?.height ? { aspectRatio: drawing.viewBox.baseVal.width / drawing.viewBox.baseVal.height } : undefined} data-active={active || undefined} tabIndex={0} role="group" onKeyDown={keys}
      aria-label={active ? t('label.partKeys', { part: over || 1, count }) : item.name || t('label.theItem')}>
      <div ref={host} className="label-drawing-host" onPointerMove={event => { if (active) setOver(target(event)); }} onPointerLeave={() => setOver(0)} onClick={event => toggle(target(event))} />
      <div className="label-boxes" data-readonly aria-hidden="true">
        {marks.map((mark, index) => outline(mark.part!, { 'data-slot': slotOf(labels, mark.label), 'data-selected': index === selected || undefined }, mark.label))}
        {active && over > 0 && !marks.some(mark => mark.part === over) && outline(over, { 'data-slot': slotOf(labels, label), 'data-over': true })}
      </div>
    </div>
    {active && <div className="label-tools"><span>{t('label.drawingHow')}</span>
      {wider > 0 && <Button type="button" size="sm" variant="quiet" onClick={() => { if (!marks.some(mark => mark.part === wider)) onMarks(change(marks, selected, { part: wider })); }}>{t('label.wholeGroup')}</Button>}</div>}
  </div>;
}

const BARS = 240;
/** Loudness along a recording, so speech and silence can be told apart by eye. */
function useWave(address: string | null, enabled: boolean): number[] {
  const [wave, setWave] = useState<number[]>([]);
  useEffect(() => {
    setWave([]);
    if (!address || !enabled) return;
    const stop = new AbortController();
    (async () => {
      const response = await fetch(address, { signal: stop.signal });
      if (!response.ok || Number(response.headers.get('Content-Length')) > 30e6) { stop.abort(); return; }
      const context = new AudioContext();
      try {
        const sound = (await context.decodeAudioData(await response.arrayBuffer())).getChannelData(0);
        const size = Math.max(1, Math.floor(sound.length / BARS)), skip = Math.ceil(size / 400);
        const found = Array.from({ length: BARS }, (_, bar) => {
          let peak = 0;
          for (let at = bar * size; at < (bar + 1) * size; at += skip) peak = Math.max(peak, Math.abs(sound[at] ?? 0));
          return peak;
        });
        const top = Math.max(...found, 0.01);
        if (!stop.signal.aborted) setWave(found.map(value => value / top));
      } finally { void context.close(); }
    })().catch(() => { /* the player still works without the picture of the sound */ });
    return () => stop.abort();
  }, [address, enabled]);
  return wave;
}

/** Video and sound: a label key starts a mark at this moment and the same key ends it. On video a box can be drawn on the frame. */
function TimeStage({ item, labels, label, marks, selected, readOnly, marking, onMarks, onSelect, onSize, pick }: StageProps) {
  const player = useRef<HTMLVideoElement>(null);
  const [now, setNow] = useState(0), [length, setLength] = useState(0), [playing, setPlaying] = useState(false), [natural, setNatural] = useState<[number, number] | null>(null), [broken, setBroken] = useState(false);
  const [started, setStarted] = useState<{ label: string; from: number } | null>(null);
  const wave = useWave(item.media, item.kind === 'audio'), active = marking && !readOnly;
  useEffect(() => {
    if (!playing) return;
    let frame = requestAnimationFrame(function tick() { setNow(player.current?.currentTime ?? 0); frame = requestAnimationFrame(tick); });
    return () => cancelAnimationFrame(frame);
  }, [playing]);
  const moment = () => Math.round((player.current?.currentTime ?? 0) * 100) / 100;
  const toggle = useCallback(() => { const media = player.current; if (media) { if (media.paused) void media.play().catch(() => { /* a pause right after play */ }); else media.pause(); } }, []);
  const seek = (to: number) => { if (player.current) { player.current.currentTime = Math.min(length || to, Math.max(0, to)); setNow(player.current.currentTime); } };
  function mark(name: string) {
    if (started?.label !== name) { setStarted({ label: name, from: moment() }); return true; }
    const to = moment();
    onMarks([...marks, { from: Math.min(started.from, to), to: Math.max(started.from, to), label: name }]); onSelect(marks.length);
    setStarted(null);
    return true;
  }
  pick.current = active ? mark : null;
  useEffect(() => {
    const keys = (event: KeyboardEvent) => {
      if (event.key !== ' ' || (event.target as HTMLElement).closest('input:not([type=range]), textarea, select, button, a, summary, dialog, [role="button"]')) return;
      event.preventDefault(); toggle();
    };
    window.addEventListener('keydown', keys);
    return () => window.removeEventListener('keydown', keys);
  }, [toggle]);
  const share = (at: number) => `${length ? Math.min(100, at / length * 100) : 0}%`;
  const chosen = marks[selected], shown = withBoxes(marks).filter(one => one.mark.from! - 0.3 <= now && one.mark.to! + 0.3 >= now);
  const measure = () => { const it = player.current!; if (Number.isFinite(it.duration)) setLength(it.duration); if (it.videoWidth) { setNatural([it.videoWidth, it.videoHeight]); onSize?.([it.videoWidth, it.videoHeight]); } };
  const media = {
    ref: player, src: item.media ?? '', preload: 'metadata', onPlay: () => setPlaying(true), onPause: () => { setPlaying(false); setNow(player.current?.currentTime ?? 0); },
    onLoadedMetadata: measure, onDurationChange: measure, onSeeked: () => setNow(player.current?.currentTime ?? 0), onError: () => setBroken(true),
  };
  if (broken) return <p role="alert">{t('label.cantPlay')}</p>;
  return <div className="label-picture">
    {item.kind === 'video' ? <div className="label-frame" style={filling(natural)}>
      <video {...media} playsInline aria-label={item.name || t('label.theItem')} />
      {(active || shown.length > 0) && <BoxLayer marks={shown} labels={labels} label={label} selected={selected} readOnly={!active} onSelect={onSelect}
        onDraw={box => { player.current?.pause(); const at = moment(); onMarks([...marks, { from: at, to: at, ...box, label }]); onSelect(marks.length); }}
        onChange={(index, box) => onMarks(change(marks, index, box))} />}
    </div> : <audio {...media} aria-label={item.name || t('label.theItem')} />}
    <div className="label-player" dir="ltr">
      <Button type="button" icon size="sm" aria-label={playing ? t('label.pause') : t('label.play')} onClick={toggle}>{playing ? <Pause size={16} aria-hidden="true" /> : <Play size={16} aria-hidden="true" />}</Button>
      <div className="label-timeline">
        {wave.length > 0 && <svg className="label-wave" viewBox={`0 0 ${BARS} 40`} preserveAspectRatio="none" aria-hidden="true">
          <path d={wave.map((value, index) => `M${index + 0.5} ${20 - value * 19}V${20 + value * 19}`).join('')} /></svg>}
        <input type="range" min={0} max={length || 1} step={0.01} value={now} aria-label={t('label.position')} aria-valuetext={clock(now)} onChange={event => seek(Number(event.target.value))} />
        <div className="label-stretches">
          {marks.map((one, index) => <button key={index} type="button" className="label-stretch" data-slot={slotOf(labels, one.label)} data-selected={index === selected || undefined} data-moment={one.from === one.to || undefined}
            style={{ insetInlineStart: share(one.from!), inlineSize: one.from === one.to ? undefined : `max(24px, ${share(one.to! - one.from!)})` }} aria-label={`${one.label}, ${clock(one.from!)} – ${clock(one.to!)}`}
            onClick={() => { onSelect(index); seek(one.from!); }} />)}
          {started && <span className="label-stretch" data-running data-slot={slotOf(labels, started.label)} style={{ insetInlineStart: share(Math.min(started.from, now)), inlineSize: share(Math.abs(now - started.from)) }} />}
        </div>
      </div>
      <output>{clock(now)} / {clock(length)}</output>
    </div>
    {active && <p className="label-hint" role="status">{started ? t('label.markRunning', { label: started.label, time: clock(started.from) }) : t(item.kind === 'video' ? 'label.videoHow' : 'label.audioHow')}</p>}
    {active && chosen && !started && <div className="label-tools"><Button type="button" size="sm" variant="quiet" onClick={() => onMarks(change(marks, selected, { from: Math.min(moment(), chosen.to!) }))}>{t('label.startsHere')}</Button>
        <Button type="button" size="sm" variant="quiet" onClick={() => onMarks(change(marks, selected, { to: Math.max(moment(), chosen.from!) }))}>{t('label.endsHere')}</Button></div>}
  </div>;
}
