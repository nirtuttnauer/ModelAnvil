import { useEffect, useState, type ReactNode } from 'react';
import { Award, CalendarCheck, Flame, FlaskConical, Hammer, Medal, Repeat, Swords, TrendingUp, Trophy, X } from 'lucide-react';
import { Button, Section } from '../ui';
import { milestoneKey, milestones, newlyEarned, type Milestone, type MilestoneEvaluation, type MilestoneId, type MilestoneRun } from '../../api/delight';
import { useFun } from './useFun';
import { playChime } from './chime';
import { loadSmallWin } from './Celebration';
import './delight.css';

const ICONS: Record<MilestoneId, ReactNode> = {
  'first-spark': <Flame size={16} aria-hidden="true" />, forged: <Hammer size={16} aria-hidden="true" />, smarter: <TrendingUp size={16} aria-hidden="true" />,
  tested: <FlaskConical size={16} aria-hidden="true" />, accepted: <Trophy size={16} aria-hidden="true" />, 'giant-slayer': <Swords size={16} aria-hidden="true" />, 'five-runs': <Repeat size={16} aria-hidden="true" />,
  'ten-runs': <Award size={16} aria-hidden="true" />, 'streak-3': <CalendarCheck size={16} aria-hidden="true" />,
};

const plural = (count: number, one: string, many: string) => `${count.toLocaleString()} ${count === 1 ? one : many}`;

/** A quiet record of what this workspace has made: milestones and a light activity strip. Hidden when fun touches are off. */
export function ForgeRecord({ runs, evaluations, project, loading, now = Date.now() }: {
  runs: MilestoneRun[]; evaluations: MilestoneEvaluation[]; project?: string | null; loading: boolean; now?: number;
}) {
  const { fun, sounds } = useFun();
  const [smallWin] = useState(loadSmallWin);
  const record = milestones(runs, evaluations, now, undefined, smallWin);
  const [fresh, setFresh] = useState<Milestone[]>([]);
  const earnedIds = record.list.filter(item => item.earned).map(item => item.id).join(',');

  useEffect(() => {
    if (!fun || loading) return;
    const key = milestoneKey(project);
    let saved: string | null = null;
    try { saved = localStorage.getItem(key); } catch { /* storage blocked */ }
    const result = newlyEarned(record.list, saved);
    try { localStorage.setItem(key, result.store); } catch { /* storage blocked */ }
    if (!result.fresh.length) return;
    setFresh(result.fresh);
    if (sounds) playChime();
    const timer = setTimeout(() => setFresh([]), 8000);
    return () => clearTimeout(timer);
    // earnedIds stands in for the list: re-check only when what is earned changes.
  }, [fun, loading, project, earnedIds, sounds]);

  if (!fun) return null;
  const earned = record.list.filter(item => item.earned);
  const locked = record.list.filter(item => !item.earned);
  const active = record.streak.days.filter(Boolean).length;
  const summary = runs.length
    ? `${plural(runs.length, 'run', 'runs')} · ${plural(record.improved, 'run lowered its loss', 'runs lowered their loss')} · ${earned.length} of ${record.list.length} milestones`
    : 'Your first training run lights the first spark.';
  return <Section collapsible title="Forge record" variant="card" className="forge-record" description={summary}>
    {fresh.length > 0 && <div className="milestone-toast" role="status">
      <Medal size={16} aria-hidden="true" />
      <span>{fresh.length === 1 ? 'Milestone' : `${fresh.length} milestones`}: <strong>{fresh.map(item => item.title).join(', ')}</strong></span>
      <Button type="button" variant="quiet" size="sm" icon aria-label="Dismiss milestone" title="Dismiss" onClick={() => setFresh([])}><X size={14} aria-hidden="true" /></Button>
    </div>}
    {runs.length > 0 && <div className="forge-activity">
      <ol aria-label={`Training activity, last ${record.streak.days.length} days: ${plural(active, 'active day', 'active days')}`}>
        {record.streak.days.map((count, index) => <li key={index} data-level={count === 0 ? 0 : count < 3 ? 1 : 2} title={`${record.streak.days.length - 1 - index === 0 ? 'Today' : `${record.streak.days.length - 1 - index} days ago`}: ${plural(count, 'run', 'runs')}`} />)}
      </ol>
      <p>{record.streak.current >= 2 ? `Trained ${record.streak.current} days in a row. No pressure.` : active ? `${plural(active, 'day', 'days')} at the anvil in the last two weeks.` : 'Quiet fortnight. The forge keeps warm.'}</p>
    </div>}
    <ul className="milestones">
      {[...earned, ...locked].map(item => <li key={item.id} data-earned={item.earned || undefined}>
        <span className="milestone-icon">{ICONS[item.id]}</span>
        <strong>{item.title}</strong>
        <small>{item.description}</small>
        {!item.earned && item.progress && <small className="milestone-progress">{item.progress.value} of {item.progress.goal}</small>}
        <span className="milestone-state">{item.earned ? 'Earned' : 'Not earned yet'}</span>
      </li>)}
    </ul>
  </Section>;
}
