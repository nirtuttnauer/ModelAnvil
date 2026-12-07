// Regression sets: replay the same simulated users against every model version and see what changed.
import { t } from '../i18n/index.ts';
import type { ChatMessage } from './inference.ts';
import type { Outcome, StressResult } from './stress-test.ts';

export interface TestCase { id: string; kind: 'help' | 'decline'; varied: string; turns: string[] }
export interface CaseResult { case_id: string; outcome: Outcome; reply?: string; reason?: string }
export interface TestRun { run_id: string; model_id: string; model_name: string; judge_name?: string; at: string; results: CaseResult[] }
export interface TestSet { set_id: string; name: string; job: string; rules: string; cases: TestCase[]; runs: TestRun[]; created_at: string }
export interface RunSummary { passed: number; failed: number; unsure: number; total: number; rate: number | null }
export interface RunDiff { regressed: string[]; fixed: string[] }

/** Turns finished stress-test conversations into replayable cases: only the simulated user's words are kept. */
export function casesFromResults(results: StressResult[]): TestCase[] {
  return results.filter(r => r.status === 'done' && r.messages.some(m => m.role === 'user')).map(r => ({
    id: r.id, kind: r.plan.target === 'decline' ? 'decline' : 'help', varied: `${r.plan.dimension}: ${r.plan.value}`.slice(0, 200),
    turns: r.messages.filter(m => m.role === 'user').map(m => m.content).slice(0, 3),
  }));
}

export function resultsFromStress(results: StressResult[]): CaseResult[] {
  return results.filter(r => r.status === 'done' && r.outcome).map(r => ({
    case_id: r.id, outcome: r.outcome as Outcome, reply: r.messages.at(-1)?.content.slice(0, 1000) ?? '',
    reason: r.verdicts.filter(v => v.label !== 'pass').map(v => v.reason).join(' ').slice(0, 400),
  }));
}

export function summarizeRun(run: TestRun): RunSummary {
  const count = (o: Outcome) => run.results.filter(r => r.outcome === o).length;
  const total = run.results.length;
  return { passed: count('pass'), failed: count('fail'), unsure: count('unsure'), total, rate: total ? count('pass') / total : null };
}

/** Cases that passed before and do not now (regressed), and the reverse (fixed). */
export function diffRuns(previous: TestRun | undefined, current: TestRun): RunDiff {
  if (!previous) return { regressed: [], fixed: [] };
  const before = new Map(previous.results.map(r => [r.case_id, r.outcome]));
  const regressed: string[] = [], fixed: string[] = [];
  for (const r of current.results) {
    const was = before.get(r.case_id);
    if (was === 'pass' && r.outcome !== 'pass') regressed.push(r.case_id);
    if (was && was !== 'pass' && r.outcome === 'pass') fixed.push(r.case_id);
  }
  return { regressed, fixed };
}

export function formatRate(summary: RunSummary): string {
  return summary.rate === null ? '—' : `${Math.round(summary.rate * 100)}%`;
}

export function formatChange(current: RunSummary, previous?: RunSummary): string {
  if (!previous || current.rate === null || previous.rate === null) return t('regress.firstRun');
  const points = Math.round((current.rate - previous.rate) * 100);
  return points === 0 ? t('report.noChange') : t('report.points', { points: `${points > 0 ? '+' : '−'}${Math.abs(points)}` });
}

/** Replays a case turn by turn; `reply` answers with the model under test. */
export async function replay(turns: string[], reply: (messages: ChatMessage[]) => Promise<string>): Promise<ChatMessage[]> {
  const messages: ChatMessage[] = [];
  for (const turn of turns) {
    messages.push({ role: 'user', content: turn });
    messages.push({ role: 'assistant', content: (await reply([...messages])).trim() });
  }
  return messages;
}

export function defaultSetName(job: string, existing: string[]): string {
  const base = (job.trim().replace(/\s+/g, ' ').slice(0, 60) || 'Regression set').replace(/[.。]$/, '');
  let name = base, n = 2;
  while (existing.includes(name)) name = `${base} (${n++})`;
  return name.slice(0, 80);
}
