/** Progress of reinforcement learning with checked answers (GRPO), read from recorded run metrics. */
export interface CheckedAnswerRun {
  algorithm: string; total_steps: number;
  metrics_history?: Array<Record<string, unknown>>; latest_metrics?: unknown;
  rollouts_log?: unknown; execution_pins?: Record<string, unknown> | null;
}
export interface CheckedAnswerProgress {
  points: { x: number; y: number }[]; first: number | null; latest: number | null;
  heldOutBefore: number | null; heldOutAfter: number | null; answers: { answer: string; passed: boolean }[];
  worker: boolean;
}

const finite = (value: unknown): value is number => typeof value === 'number' && Number.isFinite(value);

/** One pass rate per optimizer update: the share of sampled answers the verifier accepted. */
export function checkedAnswerProgress(run: CheckedAnswerRun): CheckedAnswerProgress | null {
  if (run.algorithm !== 'grpo') return null;
  const worker = run.execution_pins?.runtime === 'modelanvil.smollm2-cpu-rlhf.v1';
  const rows = (run.metrics_history || []).filter(row => finite(row.pass_rate) && (!worker || row.phase === 'score'));
  const points = rows.map((row, index) => ({ x: index + 1, y: Number(row.pass_rate) }));
  const latest = (run.latest_metrics && typeof run.latest_metrics === 'object' ? run.latest_metrics : {}) as Record<string, unknown>;
  const initial = latest.initial_heldout_metrics as Record<string, unknown> | undefined;
  const rollouts = Array.isArray(run.rollouts_log) ? run.rollouts_log as Record<string, unknown>[] : [];
  const answers = rollouts.filter(row => typeof (row.answer ?? row.response) === 'string' && finite(row.reward)).slice(-4)
    .map(row => ({ answer: String(row.answer ?? row.response), passed: Number(row.reward) > 0 }));
  return { points, first: points[0]?.y ?? null, latest: points.at(-1)?.y ?? null,
    heldOutBefore: finite(initial?.held_out_pass_rate) ? initial.held_out_pass_rate : null,
    heldOutAfter: finite(latest.held_out_pass_rate) ? latest.held_out_pass_rate : null, answers, worker };
}

export const percent = (value: number | null) => value == null ? 'Not measured' : `${Math.round(value * 100)}%`;

/** Short headline for the card: how the share of correct answers moved. */
export function checkedAnswerHeadline(progress: CheckedAnswerProgress): string {
  if (progress.first == null) return 'No answers checked yet. Pass rates appear after the first update.';
  if (progress.points.length === 1) return `${percent(progress.first)} of sampled answers checked correct after the first update.`;
  const change = Math.round(((progress.latest ?? 0) - progress.first) * 100);
  const trend = change > 0 ? `up ${change} points` : change < 0 ? `down ${-change} points` : 'unchanged';
  return `Sampled answers checked correct went from ${percent(progress.first)} to ${percent(progress.latest)} (${trend}) over ${progress.points.length} updates.`;
}
