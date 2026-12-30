import { useEffect, useMemo, useRef, useState, type PointerEvent } from 'react';
import { apiRequest } from '../../api/client';
import { average, hardest, linkedTo, placed, type ExampleText, type Inside, type MapRow, type StartRow } from '../../api/inside';
import { t } from '../../i18n';
import { ChartPanel } from '../shared/Charts';
import { Button } from '../ui';

const PLAY_MS = 1100, GLIDE_MS = 600, REACH = 26, HARDEST = 5;
type Place = { x: number; y: number };
const percent = (share: number) => `${Math.round(100 * share)}%`;
const color = (wrong: number) => `color-mix(in oklab, var(--chart-1) ${Math.round(100 * wrong)}%, var(--surface))`;
const still = () => !!window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;

/** Lets the examples walk to their new places instead of jumping there. */
function useGlide(goal: Place[]): Place[] {
  const [now, setNow] = useState(goal);
  const shown = useRef(goal);
  useEffect(() => {
    const from = shown.current, settle = (places: Place[]) => { shown.current = places; setNow(places); };
    if (from.length !== goal.length || still()) return settle(goal);
    let frame = 0; const began = performance.now();
    const tick = (time: number) => {
      const share = Math.min(1, Math.max(0, (time - began) / GLIDE_MS)), eased = share * share * (3 - 2 * share);
      settle(share < 1 ? goal.map((place, k) => ({ x: from[k].x + (place.x - from[k].x) * eased, y: from[k].y + (place.y - from[k].y) * eased })) : goal);
      if (share < 1) frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [goal]);
  return now.length === goal.length ? now : goal;
}

function useTexts(token: string, runId: string, wanted: boolean) {
  const [texts, setTexts] = useState<Record<string, ExampleText> | null>(null);
  useEffect(() => {
    if (!wanted) return;
    const controller = new AbortController();
    void apiRequest<{ examples: Record<string, ExampleText> }>(`/api/v1/training-runs/${runId}/inside/examples/`, token, { signal: controller.signal })
      .then(answer => { if (!controller.signal.aborted) setTexts(answer.examples); }).catch(() => { if (!controller.signal.aborted) setTexts({}); });
    return () => controller.abort();
  }, [token, runId, wanted]);
  return texts;
}

function Picture({ map, aside, picked, marked, onPick }: { map: MapRow; aside: number; picked: number | null; marked: Set<number>; onPick: (index: number | null) => void }) {
  const box = useRef<HTMLDivElement>(null);
  const [wide, setWide] = useState(640);
  const [over, setOver] = useState<number | null>(null);
  useEffect(() => {
    if (!box.current) return;
    const observer = new ResizeObserver(entries => setWide(Math.max(260, Math.round(entries[0]?.contentRect.width || 640))));
    observer.observe(box.current);
    return () => observer.disconnect();
  }, []);
  const tall = Math.round(Math.max(280, Math.min(460, wide * .6)));
  const places = useGlide(useMemo(() => placed(map, wide, tall, 16), [map, wide, tall]));
  const near = (event: PointerEvent) => {
    const area = event.currentTarget.getBoundingClientRect(), x = event.clientX - area.left, y = event.clientY - area.top;
    let best: number | null = null, away = REACH;
    places.forEach((place, index) => { const gap = Math.hypot(place.x - x, place.y - y); if (gap < away) { away = gap; best = index; } });
    return best;
  };
  const strong = over ?? picked, size = Math.max(2.5, Math.min(5.5, .15 * tall / Math.sqrt(map.x.length)));
  const lit = strong == null ? marked : new Set([strong, ...linkedTo(map, strong)]);
  return <div ref={box}>
    <svg className="inside-examples" width={wide} height={tall} viewBox={`0 0 ${wide} ${tall}`} role="img" data-dim={lit.size > 0 || undefined}
      aria-label={t('inside.map.label', { examples: map.x.length, wrong: percent(average(map.wrong)) })}
      onPointerMove={event => { if (event.pointerType === 'mouse') setOver(near(event)); }} onPointerLeave={() => setOver(null)} onClick={event => onPick(near(event as unknown as PointerEvent))}>
      {map.links.map(([a, b]) => <line key={`${a}-${b}`} x1={places[a].x} y1={places[a].y} x2={places[b].x} y2={places[b].y} data-on={(strong == null ? lit.has(a) && lit.has(b) : a === strong || b === strong) || undefined} />)}
      {places.map((place, index) => {
        const common = { style: { fill: color(map.wrong[index]) }, 'data-on': lit.has(index) || undefined, 'data-picked': index === strong || undefined };
        return index < aside ? <circle key={index} cx={place.x} cy={place.y} r={size} {...common} />
          : <rect key={index} x={place.x - size * .9} y={place.y - size * .9} width={size * 1.8} height={size * 1.8} transform={`rotate(45 ${place.x} ${place.y})`} {...common} />;
      })}
    </svg>
  </div>;
}

/** One example: what it says, and how much of it the model gets wrong now and got wrong at the first map. */
function Example({ index, map, first, start, texts }: { index: number; map: MapRow; first: MapRow; start: StartRow; texts: Record<string, ExampleText> | null }) {
  const { examples, held } = start.map!, words = texts?.[examples[index]], alike = linkedTo(map, index).length;
  return <div className="inside-example" role="status">
    {words ? <blockquote><p dir="auto">{words.text || words.answer}</p>{words.text && words.answer && <p dir="auto"><strong>{t('inside.map.answer')}</strong> {words.answer}</p>}</blockquote>
      : <p className="inside-note">{t(texts ? 'inside.map.noText' : 'inside.map.loading')}</p>}
    <p className="inside-note">{t(first.step === map.step ? 'inside.map.oneNow' : 'inside.map.one', { wrong: percent(map.wrong[index]), before: percent(first.wrong[index]), since: first.step })}
      {' '}{t(index >= examples.length - held ? 'inside.map.aside' : 'inside.map.trained')} {alike > 0 && t('inside.map.linked', { count: alike })}</p>
  </div>;
}

/** The person's own examples as the model sees them: alike ones close together and linked, colored by what it still gets wrong. */
export function ExampleMap({ token, runId, inside, live }: { token: string; runId: string; inside: Inside; live: boolean }) {
  const { maps } = inside, start = inside.start!, plan = start.map;
  const [chosen, setChosen] = useState<number | null>(null);
  const [playing, setPlaying] = useState(false);
  const [picked, setPicked] = useState<number | null>(null);
  const [spot, setSpot] = useState(false);
  const texts = useTexts(token, runId, maps.length > 0);
  const last = maps.length - 1, at = chosen == null ? last : Math.min(chosen, last), map = maps[at];
  useEffect(() => {
    if (!playing) return;
    if (at >= last) { setPlaying(false); setChosen(null); return; }
    const timer = window.setTimeout(() => setChosen(at + 1), PLAY_MS);
    return () => window.clearTimeout(timer);
  }, [playing, at, last]);
  const hard = map?.hard, marked = useMemo(() => new Set(spot && hard ? hard.members : []), [spot, hard]);
  if (!plan && !live) return null;  // measured before there were maps
  if (!plan || !map) {
    const why = !plan ? 'waiting' : plan.state === 'waiting' || plan.state === 'measured' ? live ? 'waiting' : 'ended' : plan.state;
    return <ChartPanel title={t('inside.map.title')}><p className="inside-note">{t(`inside.map.none.${why}`)}</p></ChartPanel>;
  }
  const first = maps[0], pick = (index: number | null) => { setSpot(false); setPicked(index); };
  return <ChartPanel title={t('inside.map.title')} description={t('inside.map.hint')}
    action={<strong className="inside-when">{t(at === last && live ? 'inside.newest' : 'inside.step', { step: map.step })}</strong>}>
    <p className="inside-outcome">{t(first.step === map.step ? 'inside.map.nowWrong' : 'inside.map.wentWrong', { wrong: percent(average(map.wrong)), before: percent(average(first.wrong)), since: first.step })}
      {' '}{hard ? t('inside.map.hard', { count: hard.members.length, wrong: percent(hard.wrong), rest: percent(hard.rest) }) : t('inside.map.noHard')}
      {hard && <> <Button type="button" size="sm" variant="quiet" aria-pressed={spot} onClick={() => { setPicked(null); setSpot(!spot); }}>{t(spot ? 'inside.map.hideHard' : 'inside.map.showHard')}</Button></>}</p>
    {maps.length > 1 && <div className="inside-through" dir="ltr">
      <Button type="button" size="sm" onClick={() => { if (playing) return setPlaying(false); if (at >= last) setChosen(0); setPlaying(true); }}>{t(playing ? 'inside.pause' : 'inside.play')}</Button>
      <input type="range" min={0} max={last} value={at} aria-label={t('inside.map.through')} aria-valuetext={t('inside.step', { step: map.step })}
        onChange={event => { setPlaying(false); const to = Number(event.target.value); setChosen(to === last ? null : to); }} />
    </div>}
    <Picture map={map} aside={plan.examples.length - plan.held} picked={picked} marked={marked} onPick={pick} />
    <div className="inside-under inside-legend">
      <p className="inside-key" data-wrong><span>{t('inside.map.right')}</span><i /><span>{t('inside.map.wrong')}</span></p>
      <p className="inside-key"><svg width="12" height="12" aria-hidden="true"><circle cx="6" cy="6" r="4.5" /></svg><span>{t('inside.map.keyTrained')}</span>
        {plan.held > 0 && <><svg width="12" height="12" aria-hidden="true"><rect x="2" y="2" width="8" height="8" transform="rotate(45 6 6)" /></svg><span>{t('inside.map.keyAside')}</span></>}</p>
    </div>
    {picked != null ? <Example index={picked} map={map} first={first} start={start} texts={texts} /> : <p className="inside-read">{t('inside.map.point')}</p>}
    {texts && hardest(map, HARDEST).some(index => texts[plan.examples[index]]) && <div className="inside-hardest">
      <h4>{t('inside.map.hardest')}</h4>
      <ol>{hardest(map, HARDEST).map(index => { const words = texts[plan.examples[index]]; return <li key={index}>
        <button type="button" aria-pressed={picked === index} onClick={() => pick(picked === index ? null : index)}><span dir="auto">{words ? words.text || words.answer : t('inside.map.noText')}</span><em>{percent(map.wrong[index])}</em></button>
      </li>; })}</ol>
    </div>}
    <p className="inside-note">{t('inside.map.flat', { kept: percent(map.kept) })}</p>
  </ChartPanel>;
}
