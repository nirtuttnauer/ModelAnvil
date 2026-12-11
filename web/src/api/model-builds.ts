/** Model builds: one spec carried from teacher-written examples to a scored, deployed model without clicks. */
import { apiRequest } from './client.ts';
import type { ModelSpec } from './model-spec.ts';

export type BuildStatus = 'queued' | 'running' | 'waiting' | 'completed' | 'failed' | 'cancelled';
export type BuildStepState = 'pending' | 'running' | 'waiting' | 'done' | 'skipped' | 'failed';
export type BuildStep = { id: string; title: string; state: BuildStepState; note: string; started_at: string | null; finished_at: string | null };
export type BuildVerdict = 'better' | 'worse' | 'unclear';
export type BuildCase = { input: string; expected: string; target: string; base_answer?: string; trained_answer?: string; base_passed?: boolean; trained_passed?: boolean };
export type BuildSummary = {
  build_id: string; name: string; status: BuildStatus; step: string; steps: BuildStep[]; review: 'me' | 'skip'; deploy_policy: 'if_better' | 'never';
  error: string; created_at: string; started_at: string | null; finished_at: string | null; approved_at: string | null;
  spec: ModelSpec; written: number; kept: number; verdict: BuildVerdict | null; deployment: string | null; training_run: string; dataset_revision: number | null;
};
export type BuildEvaluation = { outcome: BuildVerdict; cases: number; base_passed: number; trained_passed: number; wins: number; losses: number; base_score: number | null; trained_score: number | null };
export type BuildDetail = BuildSummary & {
  teacher_model: string; test_cases: BuildCase[];
  result: { evaluation?: BuildEvaluation; cases?: BuildCase[]; deployment?: string; trained_model?: string; base_model?: string; training_loss?: number | null; training_steps?: number };
};

export const ACTIVE_BUILD: BuildStatus[] = ['queued', 'running', 'waiting'];
export const isActive = (status: BuildStatus) => ACTIVE_BUILD.includes(status);

export function startBuild(token: string, spec: ModelSpec, options: { review: 'me' | 'skip'; deploy: 'if_better' | 'never' }) {
  return apiRequest<BuildDetail>('/api/v1/model-builds/', token, { method: 'POST', body: JSON.stringify({ spec, ...options }) });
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

/** Finished steps out of all steps, counting skipped ones, for the progress bar. */
export function buildProgress(steps: BuildStep[]): { done: number; total: number } {
  return { done: steps.filter(step => step.state === 'done' || step.state === 'skipped').length, total: steps.length };
}

/** "0.8" -> "80%"; null stays empty. */
export function percent(value: number | null | undefined): string {
  return typeof value === 'number' && Number.isFinite(value) ? `${Math.round(value * 100)}%` : '';
}

/** Minutes between two timestamps, at least 1, or null when either is missing. */
export function elapsedMinutes(start: string | null, end: string | null, now = Date.now()): number | null {
  if (!start) return null;
  const from = Date.parse(start), to = end ? Date.parse(end) : now;
  return Number.isFinite(from) && Number.isFinite(to) ? Math.max(1, Math.round((to - from) / 60000)) : null;
}
