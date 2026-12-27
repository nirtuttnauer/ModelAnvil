/** Model builds: one spec carried from teacher-written examples to a scored, deployed model without clicks. */
import { apiRequest } from './client.ts';
import type { ModelSpec } from './model-spec.ts';

export type BuildStatus = 'queued' | 'running' | 'waiting' | 'completed' | 'failed' | 'cancelled';
export type BuildStepState = 'pending' | 'running' | 'waiting' | 'done' | 'skipped' | 'failed';
export type BuildStep = { id: string; title: string; state: BuildStepState; note: string; started_at: string | null; finished_at: string | null };
/** The four outcomes of the shared rule (modelanvil/core/decision_report.py). The server decides; the app only shows it. */
export type BuildVerdict = 'better' | 'worse' | 'no_clear_difference' | 'too_few_cases';
export type ScoreRange = { lower: number; upper: number };
export type TestAuthor = 'teacher' | 'person' | 'both' | 'unknown';
export type BuildCase = { input: string; expected: string; target: string; base_answer?: string; trained_answer?: string; base_passed?: boolean; trained_passed?: boolean };
export type BuildSummary = {
  build_id: string; name: string; status: BuildStatus; step: string; steps: BuildStep[]; review: 'me' | 'skip'; deploy_policy: 'if_better' | 'never';
  error: string; created_at: string; started_at: string | null; finished_at: string | null; approved_at: string | null;
  /** Seconds the build worked, and seconds it was asleep, waiting or stopped. Null for builds from before this was counted. */
  worked_seconds?: number | null; waited_seconds?: number | null;
  spec: ModelSpec; written: number; kept: number; verdict: BuildVerdict | null; evaluation: BuildEvaluation | null; deployment: string | null; training_run: string; dataset_revision: number | null;
};
export type BuildEvaluation = { outcome: BuildVerdict; cases: number; base_passed: number; trained_passed: number; wins: number; losses: number; p_value?: number; reason?: string; base_score: number | null; trained_score: number | null;
  base_range?: ScoreRange | null; trained_range?: ScoreRange | null; test_author?: TestAuthor; test_authors?: { teacher: number; person: number } | null };
export type BuildDetail = BuildSummary & {
  teacher_model: string; test_cases: BuildCase[];
  /** Set when no runner has touched a build that needs one (see pipeline.stalled). */
  stalled?: boolean;
  /** Whether the computer that builds is kept awake (see pipeline.awake_state). Null when nobody knows. */
  awake?: 'on' | 'unsupported' | 'released' | null;
  result: { evaluation?: BuildEvaluation;
    /** What was tight on the computer when the build started or was carried on. */
    start_warnings?: string[];
    /** Replies and extraction: both models' answers for a person to compare, without a verdict. */
    preview?: { cases: number; reason: string };
    /** How long the trained model's answers took, when the description asked for a speed. */
    speed?: { requested_ms: number; median_ms: number; answers: number; computer: string; device: string };
    cases?: BuildCase[]; deployment?: string; used_anyway?: BuildVerdict; trained_model?: string; base_model?: string; training_loss?: number | null; training_steps?: number };
};

export const ACTIVE_BUILD: BuildStatus[] = ['queued', 'running', 'waiting'];
export const isActive = (status: BuildStatus) => ACTIVE_BUILD.includes(status);

export function startBuild(token: string, spec: ModelSpec, options: { review: 'me' | 'skip'; deploy: 'if_better' | 'never'; teacher_model?: string; accept_differences?: string[] }) {
  return apiRequest<BuildDetail>('/api/v1/model-builds/', token, { method: 'POST', body: JSON.stringify({ spec, ...options }) });
}
export type TeacherChoice = { id: string; name: string; owned_by?: string };
/** Chat models that can write a build's examples: not a trained model or a deployment. */
export function listTeachers(token: string, signal?: AbortSignal) {
  return apiRequest<{ data: (TeacherChoice & { training_run_id?: string | null; deployment?: unknown })[] }>('/api/v1/inference/models/', token, { signal })
    .then(result => result.data.filter(model => !model.training_run_id && !model.deployment));
}
export function listBuilds(token: string, signal?: AbortSignal) {
  return apiRequest<{ results: BuildSummary[] }>('/api/v1/model-builds/', token, { signal }).then(data => data.results);
}
export function readBuild(token: string, id: string, signal?: AbortSignal) {
  return apiRequest<BuildDetail>(`/api/v1/model-builds/${encodeURIComponent(id)}/`, token, { signal });
}
export function approveBuild(token: string, id: string) {
  return apiRequest<BuildDetail>(`/api/v1/model-builds/${encodeURIComponent(id)}/approve/`, token, { method: 'POST', body: '{}' });
}
export function cancelBuild(token: string, id: string) {
  return apiRequest<BuildDetail>(`/api/v1/model-builds/${encodeURIComponent(id)}/cancel/`, token, { method: 'POST', body: '{}' });
}
/** Carry a failed build on from the step that failed. */
export function resumeBuild(token: string, id: string) {
  return apiRequest<BuildDetail>(`/api/v1/model-builds/${encodeURIComponent(id)}/resume/`, token, { method: 'POST', body: '{}' });
}

/** Serve a finished build that was held back. Naming the outcome confirms the person saw it. */
export function deployBuildAnyway(token: string, id: string, outcome: BuildVerdict) {
  return apiRequest<BuildDetail>(`/api/v1/model-builds/${encodeURIComponent(id)}/deploy/`, token, { method: 'POST', body: JSON.stringify({ outcome }) });
}

/** Finished steps out of all steps, counting skipped ones, for the progress bar. */
export function buildProgress(steps: BuildStep[]): { done: number; total: number } {
  return { done: steps.filter(step => step.state === 'done' || step.state === 'skipped').length, total: steps.length };
}

/** "0.8" -> "80%"; null stays empty. */
export function percent(value: number | null | undefined): string {
  return typeof value === 'number' && Number.isFinite(value) ? `${Math.round(value * 100)}%` : '';
}

/** Working and waiting time to show, in whole minutes once they reach one, or null for a build that never counted them. */
export function buildTimes(build: Pick<BuildSummary, 'worked_seconds' | 'waited_seconds'>): { worked: number; waited: number } | null {
  if (typeof build.worked_seconds !== 'number') return null;
  const whole = (seconds: number) => (seconds < 60 ? seconds : Math.round(seconds / 60) * 60) * 1000;
  // A few seconds between two checks is not a wait worth reading about.
  const waited = build.waited_seconds ?? 0;
  return { worked: whole(build.worked_seconds), waited: waited < 60 ? 0 : whole(waited) };
}

/** Minutes between two timestamps, at least 1, or null when either is missing. */
export function elapsedMinutes(start: string | null, end: string | null, now = Date.now()): number | null {
  if (!start) return null;
  const from = Date.parse(start), to = end ? Date.parse(end) : now;
  return Number.isFinite(from) && Number.isFinite(to) ? Math.max(1, Math.round((to - from) / 60000)) : null;
}

/** Link that opens a build on Fine-tune > Configure. */
export const buildHash = (id: string) => `#training?tab=configure&build=${encodeURIComponent(id)}`;

const DAY = 24 * 60 * 60 * 1000;
const NEEDS_YOU: BuildStatus[] = ['waiting', 'failed'];

/**
 * The morning scorecard: builds still going, plus those that ended in the last day.
 * Builds that need someone (waiting for approval, stopped) come first, then the newest.
 */
export function overnightBuilds(builds: BuildSummary[], now = Date.now()): BuildSummary[] {
  const recent = builds.filter(build => isActive(build.status) || (build.status !== 'cancelled' && now - Date.parse(build.finished_at || build.created_at) <= DAY));
  const rank = (build: BuildSummary) => NEEDS_YOU.includes(build.status) ? 0 : 1;
  const time = (build: BuildSummary) => Date.parse(build.finished_at || build.started_at || build.created_at) || 0;
  return recent.sort((a, b) => rank(a) - rank(b) || time(b) - time(a));
}

/** What the scorecard row says under a build's name. */
export type BuildLine =
  | { kind: 'approve' } | { kind: 'failed'; error: string } | { kind: 'step'; done: number; total: number; title: string }
  | { kind: 'verdict'; verdict: BuildVerdict; trained: number; base: number; cases: number; deployment: string | null }
  | { kind: 'finished' };

export function buildLine(build: BuildSummary): BuildLine {
  if (build.status === 'waiting') return { kind: 'approve' };
  if (build.status === 'failed') return { kind: 'failed', error: build.error };
  if (isActive(build.status)) {
    const { done, total } = buildProgress(build.steps);
    return { kind: 'step', done, total, title: build.steps.find(step => step.id === build.step)?.title || build.step };
  }
  const evaluation = build.evaluation;
  if (evaluation) return { kind: 'verdict', verdict: evaluation.outcome, trained: evaluation.trained_passed, base: evaluation.base_passed, cases: evaluation.cases, deployment: build.deployment };
  return { kind: 'finished' };
}
