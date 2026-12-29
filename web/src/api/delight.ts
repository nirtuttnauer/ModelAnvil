/** "Fun touches": small celebrations, milestones and friendly copy. Pure logic, so it can be tested without a browser. */
import { t } from '../i18n/index.ts';

export const FUN_KEY = 'modelanvil_fun';
export const SOUND_KEY = 'modelanvil_fun_sounds';
export const FUN_EVENT = 'modelanvil:fun-change';

export type FunPrefs = { fun: boolean; sounds: boolean };

/** Fun touches are on unless someone turned them off. Sounds are off unless someone turned them on. */
export function readFunPrefs(fun: string | null, sounds: string | null): FunPrefs {
  return { fun: fun !== 'off', sounds: fun !== 'off' && sounds === 'on' };
}

type LossSummary = { baseline_loss: number | null; validation_loss: number | null; validation_examples?: number } | null | undefined;

export type Reveal = { before: number; after: number; percent: number; improved: boolean; afterWidth: number };

/** Before/after numbers for the "your model learned your examples" reveal. Null when either loss is missing or not a positive number. */
export function smarterReveal(summary: LossSummary): Reveal | null {
  const before = summary?.baseline_loss; const after = summary?.validation_loss;
  if (typeof before !== 'number' || typeof after !== 'number' || !Number.isFinite(before) || !Number.isFinite(after) || before <= 0 || after < 0) return null;
  const percent = Math.round(((before - after) / before) * 100);
  const largest = Math.max(before, after);
  return { before, after, percent, improved: after < before, afterWidth: Math.max(2, Math.round((after / largest) * 100)) };
}

/** The headline for a finished run. Playful only when fun touches are on and the loss really fell. */
export function finishHeadline(trained: boolean, reveal: Reveal | null, fun: boolean): string {
  if (fun && trained && reveal?.improved) return 'Your model learned your examples';
  if (fun && trained) return 'Fresh from the forge: your model is ready';
  return trained ? 'Your trained model is ready.' : 'Training finished.';
}

const STAGES: { until: number; lines: string[] }[] = [
  { until: 5, lines: ['Heating the forge…', 'Laying out your examples…', 'Warming up the weights…'] },
  { until: 35, lines: ['Folding in your examples…', 'Hammering out the first rough edges…', 'Finding the shape of your data…'] },
  { until: 70, lines: ['Tempering the weights…', 'Working the details in…', 'Learning your tone and format…'] },
  { until: 95, lines: ['Polishing the edges…', 'Checking against held-out examples…', 'Almost cool enough to handle…'] },
  { until: 101, lines: ['Quenching…', 'Saving your model…'] },
];

/** A friendly line for a running job. It follows real progress and only changes every `everyMs`, so it never flickers. */
export function trainingLine(percent: number | null, status: string, now: number, everyMs = 9000): string {
  if (status === 'pending') return 'Waiting for a free anvil… your run is queued.';
  const value = percent === null ? 0 : Math.min(100, Math.max(0, percent));
  const stage = STAGES.find(item => value < item.until) || STAGES[STAGES.length - 1];
  return stage.lines[Math.floor(now / everyMs) % stage.lines.length];
}

export type MilestoneRun = {
  run_id: string; status: string; created_at?: string; output_model_version?: number | null; output_model_version_uuid?: string | null;
  quality_summary?: LossSummary;
};
export type MilestoneEvaluation = { run_id: string; status: string; created_at?: string; improvement_decision?: { outcome: 'accept' | 'reject' } | null };

export type MilestoneId = 'first-spark' | 'forged' | 'smarter' | 'tested' | 'accepted' | 'giant-slayer' | 'five-runs' | 'ten-runs' | 'streak-3';
export type Milestone = { id: MilestoneId; title: string; description: string; earned: boolean; progress?: { value: number; goal: number } };

const DAY = 86_400_000;
/** Local calendar day number, so "today" matches the person's clock and not UTC. */
export function dayNumber(time: number, offsetMinutes = new Date(time).getTimezoneOffset()): number {
  return Math.floor((time - offsetMinutes * 60_000) / DAY);
}

/** Activity for the last `days` days (oldest first) and the current run of consecutive active days ending today or yesterday. */
export function streak(times: number[], now: number, days = 14, offsetMinutes?: number): { days: number[]; current: number } {
  const counts = new Map<number, number>();
  for (const time of times) if (Number.isFinite(time)) { const day = dayNumber(time, offsetMinutes); counts.set(day, (counts.get(day) || 0) + 1); }
  const today = dayNumber(now, offsetMinutes);
  const window = Array.from({ length: days }, (_, index) => counts.get(today - (days - 1 - index)) || 0);
  let cursor = counts.has(today) ? today : today - 1;
  let current = 0;
  while (counts.has(cursor)) { current += 1; cursor -= 1; }
  return { days: window, current };
}

const time = (value?: string) => (value ? Date.parse(value) : Number.NaN);

/** Every milestone with whether it is earned, worked out from the runs the workspace already has. */
export function milestones(runs: MilestoneRun[], evaluations: MilestoneEvaluation[], now: number, offsetMinutes?: number, smallWin: SmallWin | null = null): { list: Milestone[]; streak: { days: number[]; current: number }; improved: number } {
  const trained = runs.filter(run => run.status === 'completed' && (run.output_model_version != null || !!run.output_model_version_uuid));
  const improved = runs.filter(run => run.status === 'completed' && smarterReveal(run.quality_summary)?.improved).length;
  const compared = evaluations.filter(item => item.status === 'completed').length;
  const accepted = evaluations.some(item => item.improvement_decision?.outcome === 'accept');
  const activity = streak(runs.map(run => time(run.created_at)), now, 14, offsetMinutes);
  const best = longestStreak(runs.map(run => time(run.created_at)), offsetMinutes);
  const count = runs.length;
  const list: Milestone[] = [
    { id: 'first-spark', title: t('forge.first-spark.title'), description: t('forge.first-spark.description'), earned: count > 0 },
    { id: 'forged', title: t('forge.forged.title'), description: t('forge.forged.description'), earned: trained.length > 0 },
    { id: 'smarter', title: t('forge.smarter.title'), description: t('forge.smarter.description'), earned: improved > 0 },
    { id: 'tested', title: t('forge.tested.title'), description: t('forge.tested.description'), earned: compared > 0 },
    { id: 'accepted', title: t('forge.accepted.title'), description: t('forge.accepted.description'), earned: accepted },
    { id: 'giant-slayer', title: t('forge.giant-slayer.title'), description: smallWin ? t('forge.giant-slayer.named', { small: smallWin.small, big: smallWin.big }) : t('forge.giant-slayer.description'), earned: !!smallWin },
    { id: 'five-runs', title: t('forge.five-runs.title'), description: t('forge.five-runs.description'), earned: count >= 5, progress: { value: Math.min(count, 5), goal: 5 } },
    { id: 'ten-runs', title: t('forge.ten-runs.title'), description: t('forge.ten-runs.description'), earned: count >= 10, progress: { value: Math.min(count, 10), goal: 10 } },
    { id: 'streak-3', title: t('forge.streak-3.title'), description: t('forge.streak-3.description'), earned: best >= 3, progress: { value: Math.min(best, 3), goal: 3 } },
  ];
  return { list, streak: activity, improved };
}

function longestStreak(times: number[], offsetMinutes?: number): number {
  const days = [...new Set(times.filter(Number.isFinite).map(value => dayNumber(value, offsetMinutes)))].sort((a, b) => a - b);
  let best = 0; let run = 0;
  days.forEach((day, index) => { run = index && day === days[index - 1] + 1 ? run + 1 : 1; best = Math.max(best, run); });
  return best;
}

export const milestoneKey = (project: string | null | undefined) => `modelanvil_milestones_${project || 'workspace'}`;

/** Milestones earned since the last visit. The first visit only records what is already earned, so nobody gets a burst of old news. */
export function newlyEarned(list: Milestone[], saved: string | null): { fresh: Milestone[]; store: string } {
  const earned = list.filter(item => item.earned).map(item => item.id);
  let seen: string[] | null = null;
  try { const parsed = saved ? JSON.parse(saved) : null; if (Array.isArray(parsed)) seen = parsed.filter(item => typeof item === 'string'); } catch { seen = null; }
  const fresh = seen ? list.filter(item => item.earned && !seen!.includes(item.id)) : [];
  return { fresh, store: JSON.stringify([...new Set([...(seen || []), ...earned])]) };
}

/** Which celebrations already played, so a reload does not replay them. */
export const celebratedKey = 'modelanvil_celebrated';
export function shouldCelebrate(runId: string, saved: string | null): { play: boolean; store: string } {
  let seen: string[] = [];
  try { const parsed = saved ? JSON.parse(saved) : []; if (Array.isArray(parsed)) seen = parsed.filter(item => typeof item === 'string'); } catch { seen = []; }
  if (seen.includes(runId)) return { play: false, store: JSON.stringify(seen) };
  return { play: true, store: JSON.stringify([...seen, runId].slice(-50)) };
}

/** A small model that held its own against a big one, from the small vs big comparison or the chat arena. */
export type SmallWin = { small: string; big: string; source: 'showdown' | 'arena'; at: number };
export const smallWinKey = (project: string | null | undefined) => `modelanvil_small_win_${project || 'workspace'}`;

export function readSmallWin(saved: string | null): SmallWin | null {
  try {
    const value = saved ? JSON.parse(saved) : null;
    if (value && typeof value.small === 'string' && typeof value.big === 'string' && (value.source === 'showdown' || value.source === 'arena') && Number.isFinite(value.at)) return value;
  } catch { /* damaged value */ }
  return null;
}

/** The small model "wins" the comparison when it is clearly faster and a judge kept at least 85% of its answers on at least 3 questions. */
export function showdownWin(speedup: number | null, kept: number, graded: number): { speedup: number; keptPercent: number } | null {
  if (speedup === null || speedup < 1.05 || graded < 3 || kept / graded < 0.85) return null;
  return { speedup, keptPercent: Math.round((kept / graded) * 100) };
}

type ArenaHead = { model: string; name: string; battles: number; score: number };
type ArenaEntry = { model: string; name: string; provisional: boolean; head_to_head: ArenaHead[] };

/** A fine-tuned model that won most of at least 3 blind votes against a model that was not fine-tuned. Best record first. */
export function arenaUpset(rows: ArenaEntry[], fineTuned: Set<string>, minimumBattles = 3): { small: string; big: string; score: number; battles: number } | null {
  let best: { small: string; big: string; score: number; battles: number } | null = null;
  for (const row of rows) {
    if (!fineTuned.has(row.model)) continue;
    for (const rival of row.head_to_head) {
      if (fineTuned.has(rival.model) || rival.battles < minimumBattles || rival.score <= 0.5) continue;
      if (!best || rival.score > best.score || (rival.score === best.score && rival.battles > best.battles)) best = { small: row.name, big: rival.name, score: rival.score, battles: rival.battles };
    }
  }
  return best;
}
