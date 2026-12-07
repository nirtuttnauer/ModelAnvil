import { useEffect, useState, type CSSProperties } from 'react';
import { Sparkles } from 'lucide-react';
import { celebratedKey, readSmallWin, shouldCelebrate, smallWinKey, type Reveal, type SmallWin } from '../../api/delight';
import { getActiveProjectId } from '../../api/client';
import { Notice } from '../ui';
import { prefersReducedMotion, useFun } from './useFun';
import { playChime } from './chime';
import './delight.css';

// left %, size px, rise seconds, sideways drift px: fixed so every celebration looks the same and screenshots are stable.
const EMBERS: [number, number, number, number][] = [[6, 5, 1.7, -8], [13, 4, 2.1, 10], [21, 6, 1.6, -4], [29, 4, 2.3, 14], [37, 5, 1.9, -12], [46, 4, 2.2, 6], [58, 5, 1.8, -6], [71, 4, 2.0, 12], [84, 5, 1.7, -10]];

const number = (value: number) => value.toLocaleString(undefined, { maximumSignificantDigits: 4 });

/** Plays a celebration once per run on this device. Returns whether this view is the first one. */
export function useCelebrateOnce(runId: string, eligible: boolean): boolean {
  const { fun, sounds } = useFun();
  const [play, setPlay] = useState(false);
  useEffect(() => {
    if (!eligible || !fun) return;
    let saved: string | null = null;
    try { saved = localStorage.getItem(celebratedKey); } catch { /* storage blocked */ }
    const result = shouldCelebrate(runId, saved);
    try { localStorage.setItem(celebratedKey, result.store); } catch { /* storage blocked */ }
    if (!result.play) return;
    setPlay(true);
    if (sounds) playChime();
    // Embers are decoration; take them out of the DOM once they have risen.
    const timer = setTimeout(() => setPlay(false), prefersReducedMotion() ? 0 : 2600);
    return () => clearTimeout(timer);
  }, [runId, eligible, fun, sounds]);
  return play;
}

/** A handful of embers drifting up from the bottom of the card. Hidden from assistive tech and under reduced motion. */
export function Embers() {
  return <span className="forge-embers" aria-hidden="true">{EMBERS.map((ember, index) => <i key={index} style={{
    '--x': `${ember[0]}%`, '--size': `${ember[1]}px`, '--duration-ember': `${ember[2]}s`, '--delay': `${index * 0.09}s`, '--drift': `${ember[3]}px`,
  } as CSSProperties} />)}</span>;
}

export function FinishKicker() {
  return <span className="finish-kicker"><Sparkles size={14} aria-hidden="true" />Fresh from the forge</span>;
}

/** Before/after validation loss as two bars, with the change in plain words. Useful with fun touches off too. */
export function LossReveal({ reveal, examples }: { reveal: Reveal; examples?: number }) {
  const { fun } = useFun();
  const change = Math.abs(reveal.percent);
  return <div className="loss-reveal" data-improved={reveal.improved || undefined}>
    <dl>
      <div><dt>Before</dt><dd><span className="loss-reveal-bar" data-kind="before"><i style={{ width: `${Math.max(2, Math.round((reveal.before / Math.max(reveal.before, reveal.after)) * 100))}%` }} /></span><span className="loss-reveal-value">{number(reveal.before)}</span></dd></div>
      <div><dt>After</dt><dd><span className="loss-reveal-bar" data-kind="after"><i style={{ width: `${reveal.afterWidth}%` }} /></span><span className="loss-reveal-value">{number(reveal.after)}</span></dd></div>
    </dl>
    <p className="loss-reveal-change"><strong>{reveal.improved ? `${change}% lower loss` : change === 0 ? 'No change in loss' : `${change}% higher loss`}</strong>
      <span>{examples ? `validation loss on ${examples} examples, lower is better` : 'validation loss, lower is better'}{fun && reveal.improved ? ' · fewer mistakes than where you started' : ''}</span></p>
  </div>;
}

export function loadSmallWin(): SmallWin | null {
  try { return readSmallWin(localStorage.getItem(smallWinKey(getActiveProjectId()))); } catch { return null; }
}

/** Remembers the first time a small model held its own against a big one, for the Giant slayer milestone. */
export function saveSmallWin(win: Omit<SmallWin, 'at'>) {
  if (loadSmallWin()) return;
  try { localStorage.setItem(smallWinKey(getActiveProjectId()), JSON.stringify({ ...win, at: Date.now() })); } catch { /* storage blocked */ }
}

/** "Small but mighty": a short celebration when a small model keeps up with a big one. Hidden when fun touches are off. */
export function SmallWinBanner({ id, title, detail }: { id: string; title: string; detail: string }) {
  const { fun } = useFun();
  const celebrating = useCelebrateOnce(id, true);
  if (!fun) return null;
  return <Notice tone="success" className="celebrate-card small-win" data-fun-glow="" data-celebrating={celebrating ? '' : undefined} role="status">
    {celebrating && <Embers />}
    <div>
      <span className="finish-kicker"><Sparkles size={14} aria-hidden="true" />Small but mighty</span>
      <strong className="finish-headline">{title}</strong>
      <p>{detail}</p>
    </div>
  </Notice>;
}
