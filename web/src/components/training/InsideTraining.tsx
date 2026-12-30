import { useEffect, useState } from 'react';
import { Button, Disclosure, Section } from '../ui';
import { ChartPanel, LineChart } from '../shared/Charts';
import { distances, downhill, outcome, type Inside, type Look, type StartRow, type Verdict } from '../../api/inside';
import { t } from '../../i18n';
import { digits, Landscape } from './Landscape';
import { ExampleMap } from './ExampleMap';
import { LayerMap } from './LayerMap';
import { useInside } from './useInside';
import './inside-training.css';

const PLAY_MS = 900;
const percent = (share: number) => `${Math.round(100 * share)}%`;

/** Whether the training helps, in one sentence with the numbers it rests on. */
function Progress({ verdict, live }: { verdict: Verdict; live: boolean }) {
  const { before, now, since = 0, examples = 0, chance, best, best_step } = verdict;
  return <div className="inside-verdict" data-code={verdict.code} role="status">
    <strong>{t(`inside.verdict.${verdict.code}`)}</strong>
    {before != null && now != null && verdict.code !== 'early' && <p>{t('inside.verdictNumbers', { examples, before: digits(before), now: digits(now), since })}{chance != null && ` ${t('inside.verdictChance', { chance: digits(chance, 2) })}`}
      {verdict.code === 'memorizing' && best != null && best_step != null && ` ${t('inside.verdictBest', { best: digits(best), step: best_step })}`}</p>}
    {verdict.code === 'early' && <p>{t(live ? 'inside.earlyLive' : 'inside.earlyDone')}</p>}
    {verdict.code === 'no_held_out' && <p>{t('inside.noHeldOutHint')}</p>}
  </div>;
}

/** What the arrow promised, whether it held, and what that means for examples the model has not seen. */
function Words({ look, start }: { look: Look; start: StartRow }) {
  const found = outcome(look);
  return <>
    <p className="inside-outcome">{t(`inside.outcome.${found.code}`, { own: digits(found.own), other: digits(found.other), chance: Number.isFinite(found.chance) ? digits(found.chance, 2) : '—' })}</p>
    <Disclosure summary={t('inside.numbers')} variant="quiet"><ul className="inside-facts">
      <li>{t('inside.checked', { promised: digits(look.steep), got: digits(look.checked.trained) })}</li>
      {look.checked.heights != null && <li>{t('inside.checkedOther', { promised: digits(look.promised), got: digits(look.checked.heights) })}</li>}
      {look.agree != null && <li>{t('inside.agree', { agree: digits(look.agree, 2) })}</li>}
      <li>{t(look.went_down < 0 ? 'inside.wentAgainst' : 'inside.went', { step: look.went_since, share: percent(Math.abs(look.went_down)) })}</li>
      <li>{t(look.heights === 'held_out' ? 'inside.examplesHeld' : 'inside.examplesTrained', { gradient: start.gradient_examples, heights: look.examples })}</li>
      <li>{t('inside.slice')}</li>
      <li>{t('inside.time', { share: percent(look.took) })}</li>
    </ul></Disclosure>
  </>;
}

function Descent({ inside, live }: { inside: Inside; live: boolean }) {
  const { looks } = inside, start = inside.start!;
  const [picked, setPicked] = useState<number | null>(null);
  const [playing, setPlaying] = useState(false);
  const last = looks.length - 1, at = picked == null ? last : Math.min(picked, last), look = looks[at];
  useEffect(() => {
    if (!playing) return;
    if (at >= last) { setPlaying(false); setPicked(null); return; }
    const timer = window.setTimeout(() => setPicked(at + 1), PLAY_MS);
    return () => window.clearTimeout(timer);
  }, [playing, at, last]);
  if (!look) {
    const why = start.landscape === 'no_room' || start.landscape === 'failed' ? start.landscape : live ? 'waiting' : 'short';
    return <ChartPanel title={t('inside.descent')}><p className="inside-note">{t(`inside.none.${why}`)}</p></ChartPanel>;
  }
  const measured = (points: { x: number; y: number | null }[]) => points.flatMap(p => p.y == null ? [] : [{ x: p.x, y: p.y }]);
  const own = { name: t('inside.trained'), points: measured(distances(look).map((x, k) => ({ x, y: look.own[k] }))) };
  const other = { name: t('inside.unseen'), points: measured(downhill(look)) };
  return <>
    <ChartPanel title={t('inside.descent')} description={t(look.heights === 'held_out' ? 'inside.descentHint' : 'inside.descentHintTrained')}
      action={<strong className="inside-when">{t(at === last && live ? 'inside.newest' : 'inside.step', { step: look.step })}</strong>}>
      {looks.length > 1 && <div className="inside-through" dir="ltr">
        <Button type="button" size="sm" onClick={() => { if (playing) return setPlaying(false); if (at >= last) setPicked(0); setPlaying(true); }}>{t(playing ? 'inside.pause' : 'inside.play')}</Button>
        <input type="range" min={0} max={last} value={at} aria-label={t('inside.through')} aria-valuetext={t('inside.step', { step: look.step })}
          onChange={event => { setPlaying(false); const to = Number(event.target.value); setPicked(to === last ? null : to); }} />
      </div>}
      <Landscape look={look} />
    </ChartPanel>
    <ChartPanel title={t('inside.straight')} description={t('inside.straightHint')}>
      <LineChart series={look.heights === 'held_out' ? [own, other] : [own]} xLabel={t('inside.distance')} yLabel={t('inside.error')} marker={{ x: 0, label: t('inside.model') }} />
      <Words look={look} start={start} />
    </ChartPanel>
  </>;
}

/** Looks into the model while it trains. Shows nothing for runs that measured nothing. */
export function InsideTraining({ token, runId, live }: { token: string; runId: string; live: boolean }) {
  const inside = useInside(token, runId, live);
  if (!inside.start) return null;
  return <Section title={t('inside.title')} level={2} description={t('inside.about')} className="inside-training">
    {inside.trend && <Progress verdict={inside.trend.verdict} live={live} />}
    <Descent key={runId} inside={inside} live={live} />
    <ExampleMap key={`map ${runId}`} token={token} runId={runId} inside={inside} live={live} />
    {inside.layers.length > 0 && <ChartPanel title={t('inside.layers')} description={t('inside.layersHint')}><LayerMap start={inside.start} rows={inside.layers} /></ChartPanel>}
  </Section>;
}
