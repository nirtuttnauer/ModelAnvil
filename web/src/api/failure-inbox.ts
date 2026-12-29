import type { BuiltVersionName } from './model-names.ts';
// The failure inbox: bad answers from your models, each one click away from a training fix or a regression test.
import { apiRequest } from './client.ts';
import { t } from '../i18n/index.ts';
import type { ChatMessage } from './inference.ts';

export type FailureStatus = 'new' | 'trained' | 'tested' | 'dismissed';
export type FailureSource = 'app' | 'chat' | 'auto';
export const REASONS = ['wrong', 'unhelpful', 'unsafe', 'off_topic', 'format', 'too_long', 'truncated', 'empty', 'repeating', 'other'] as const;
export type FailureReason = typeof REASONS[number];
/** Reasons a person picks; the rest are found automatically. */
export const PICKABLE_REASONS: FailureReason[] = ['wrong', 'unhelpful', 'unsafe', 'off_topic', 'format', 'too_long', 'other'];

export interface Failure {
  failure_id: string; deployment_name: string; model_version_id: string | null; model_name: string; built_version?: BuiltVersionName | null; completion_id: string | null;
  verified: boolean; source: FailureSource; reason: FailureReason; note: string; messages: ChatMessage[]; reply: string;
  /** For a model that sorts: its labels, and the one it gave (null when the reply is none of them). Null for models that write. */
  answers: { labels: string[]; given: string | null } | null;
  status: FailureStatus; outcome: { example_id?: string; test_set_id?: string; test_set_name?: string; case_id?: string };
  created_at: string; updated_at: string; expires_at: string;
}
export interface FailureSummary {
  counts: Record<FailureStatus, number>; reasons: Partial<Record<FailureReason, number>>;
  deployments: Array<{ name: string; counts: Record<FailureStatus, number> }>; last_7_days: number; limit: number;
}
export interface FailureReport {
  deployment?: string; model?: string; completion_id?: string; messages: ChatMessage[]; reply: string;
  reason?: FailureReason; note?: string; source?: 'app' | 'chat';
}

const PATH = '/api/v1/failures/';

export const loadSummary = (token: string, signal?: AbortSignal) => apiRequest<FailureSummary>(`${PATH}summary/`, token, { signal });
export function loadFailures(token: string, status: FailureStatus | 'resolved', signal?: AbortSignal) {
  // The API filters one status at a time; resolved rows are the three end states merged, newest first.
  const statuses: FailureStatus[] = status === 'resolved' ? ['trained', 'tested', 'dismissed'] : [status];
  return Promise.all(statuses.map(value => apiRequest<{ results: Failure[] }>(`${PATH}?status=${value}`, token, { signal })))
    .then(pages => pages.flatMap(page => page.results).sort((a, b) => b.updated_at.localeCompare(a.updated_at)));
}
export const readFailure = (token: string, id: string, signal?: AbortSignal) => apiRequest<Failure>(`${PATH}${encodeURIComponent(id)}/`, token, { signal });
export const reportFailure = (token: string, report: FailureReport) =>
  apiRequest<Failure>(PATH, token, { method: 'POST', body: JSON.stringify(report) });
export const trainOnFix = (token: string, id: string, reply: string) =>
  apiRequest<Failure>(`${PATH}${id}/train/`, token, { method: 'POST', body: JSON.stringify({ reply }) });
export const addAsTest = (token: string, id: string, target: { test_set_id: string } | { new_set_name: string }, kind: 'help' | 'decline') =>
  apiRequest<Failure>(`${PATH}${id}/test/`, token, { method: 'POST', body: JSON.stringify({ ...target, kind }) });
export const dismissFailure = (token: string, id: string) => apiRequest<Failure>(`${PATH}${id}/dismiss/`, token, { method: 'POST' });
export const setCatchFailures = (token: string, deployment: string, enabled: boolean) =>
  apiRequest<unknown>(`/api/v1/deployments/${encodeURIComponent(deployment)}/catch-failures/`, token, { method: 'POST', body: JSON.stringify({ enabled }) });

const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

/** The report Chat sends for a reply: the conversation up to the reply, and the model when it is a ModelAnvil model. */
export function chatReport(history: ChatMessage[], reply: string, modelId: string | undefined, reason: FailureReason, note: string): FailureReport {
  const messages = history.filter(m => m.content.trim());
  return { source: 'chat', messages, reply, reason, note: note.trim().slice(0, 500), ...(modelId && UUID.test(modelId) ? { model: modelId } : {}) };
}

/** Where a failure came from, as the inbox says it. */
export function sourceLabel(failure: Pick<Failure, 'source' | 'deployment_name' | 'model_name'>): string {
  const name = failure.deployment_name || failure.model_name || t('failure.model');
  if (failure.source === 'auto') return t('failure.auto', { name });
  if (failure.source === 'chat') return t('failure.chat', { name });
  return t('failure.app', { name });
}

/** The default name for a new test set built from one deployment's failures. */
export function defaultSetName(failure: Pick<Failure, 'deployment_name' | 'model_name'>): string {
  const base = failure.deployment_name || failure.model_name || t('failure.inbox');
  return t('failure.set', { name: base }).slice(0, 80);
}

/** A good default: unsafe or off-topic questions should be declined, the rest answered well. */
export function defaultKind(reason: FailureReason): 'help' | 'decline' {
  return reason === 'unsafe' || reason === 'off_topic' ? 'decline' : 'help';
}

/** The share of failures that ended up improving the model, as a whole percent, or null with nothing resolved. */
export function fixRate(counts: Record<FailureStatus, number>): number | null {
  const resolved = counts.trained + counts.tested + counts.dismissed;
  return resolved ? Math.round(((counts.trained + counts.tested) / resolved) * 100) : null;
}

/** Python snippet an app uses to report a bad answer, with the completion id so the report is verified. */
export function reportSnippet(baseUrl: string, deployment: string): string {
  const api = baseUrl.replace(/\/inference\/?$/, '');
  return [
    'import requests',
    '',
    `# reply = client.chat.completions.create(model="${deployment}", messages=messages)`,
    '# When your user marks the answer as bad:',
    `requests.post("${api}/failures/", headers={"Authorization": "Bearer <your-modelanvil-api-key>"}, json={`,
    `    "deployment": "${deployment}", "completion_id": reply.id,`,
    '    "messages": messages, "reply": reply.choices[0].message.content,',
    '    "reason": "wrong", "note": "What the user said was wrong",',
    '})',
  ].join('\n');
}

// Experimental: deployments that retrain on their fixes and promote only on a passed gate.
export type CycleStatus = 'preparing' | 'training' | 'evaluating' | 'canary' | 'promoted' | 'held' | 'failed';
export interface ImprovementCycle {
  cycle_id: string; trigger: 'schedule' | 'manual'; status: CycleStatus; fixes: number; example_count: number; reason: string;
  gate: { outcome?: string; candidate_accuracy?: number | null; baseline_accuracy?: number | null };
  previous_version_id: string | null; candidate_version_id: string | null; training_run_id: string | null; evaluation_run_id: string | null;
  created_at: string; finished_at: string | null;
}
export interface SelfImprovementPolicy { enabled: boolean; cadence: 'nightly' | 'weekly'; hour_utc: number; min_fixes: number }
export interface SelfImprovement {
  available: boolean; flag: string; policy: SelfImprovementPolicy | null; next_run: string | null; pending_fixes: number;
  has_recipe: boolean; cycles: ImprovementCycle[]; promoted: number;
}

const selfPath = (name: string) => `/api/v1/deployments/${encodeURIComponent(name)}/self-improvement/`;
export const loadSelfImprovement = (token: string, name: string, signal?: AbortSignal) => apiRequest<SelfImprovement>(selfPath(name), token, { signal });
export const saveSelfImprovement = (token: string, name: string, policy: SelfImprovementPolicy) =>
  apiRequest<SelfImprovement>(selfPath(name), token, { method: 'POST', body: JSON.stringify(policy) });
export const runSelfImprovement = (token: string, name: string) => apiRequest<SelfImprovement>(`${selfPath(name)}run/`, token, { method: 'POST' });

export const ACTIVE_CYCLE: CycleStatus[] = ['preparing', 'training', 'evaluating', 'canary'];

/** A UTC hour shown in the viewer's own time, such as "2:00 AM". */
export function localHour(hourUtc: number, locale?: string, now = new Date()): string {
  const at = new Date(Date.UTC(now.getUTCFullYear(), now.getUTCMonth(), now.getUTCDate(), hourUtc));
  return at.toLocaleTimeString(locale, { hour: 'numeric', minute: '2-digit' });
}

/** Accuracy change of a gated cycle, such as "81% → 93%", or '' when the gate had no numbers. */
export function accuracyChange(gate: ImprovementCycle['gate']): string {
  const pct = (value: number | null | undefined) => typeof value === 'number' ? `${Math.round(value * 100)}%` : null;
  const before = pct(gate.baseline_accuracy), after = pct(gate.candidate_accuracy);
  return before && after ? `${before} → ${after}` : '';
}
