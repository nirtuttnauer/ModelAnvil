/** Improving a model: its corrections, the plan of its next version, and the choice of what goes live. */
import { apiRequest } from './client.ts';
import type { BuildCase, BuildDetail, BuildVerdict } from './model-builds.ts';
import type { SpecStep, SpecTask, TeacherOption } from './model-spec.ts';

/** waiting: left out of the next version. chosen: in the next version. building: in the one that is being built. used: a version learned it. */
export type FixState = 'waiting' | 'chosen' | 'building' | 'used';
export type ModelFix = { id: string; message: string; answer: string; turns: number; state: FixState; version: number | null; report_id: string | null; created_at: string };
export type SavedExample = { id: string; from: string; message: string; answer: string; created_at: string };
export type ModelFixes = { fixes: ModelFix[]; counts: Record<FixState, number>;
  /** Saved examples that belong to no model: how many under each name, and the newest one by one. */
  unassigned: { groups: { name: string; count: number }[]; examples: SavedExample[] } };
export type RefusedExample = { id: string; message: string; reason: string };

/** Where a row comes from: an earlier version, or a correction. */
export type RowSource = { kind: 'version'; version: number } | { kind: 'fix'; id: string };
export type PlanRow = { message: string; answer: string; source: RowSource };
/** Whose answer stays when a correction contradicts an earlier row. `both` is only possible when the messages differ a little. */
export type Settling = 'correction' | 'earlier' | 'both';
export type Conflict = { fix: string; input: string; answer: string; same: boolean; choice: Settling | null; earlier: { input: string; answer: string; source: RowSource }[] };
export type NextPlan = {
  digest: string; version: number; base: { build_id: string; version: number }; compared: { kind: 'live' | 'previous'; version: number | null };
  job: { task: SpecTask; labels: string[]; language: string }; test: { version: number; name: string; cases: number }; base_model: string;
  rows: { before: number; kept: number; fixes: number; more: number; total: number }; fixes: number; few_fixes: boolean;
  added: { id: string; message: string; answer: string }[]; replaced: (PlanRow & { by: string })[]; left_out: (PlanRow & { reason: string })[];
  conflicts: Conflict[]; open_conflicts: number; minutes: { low: number; high: number; measured: boolean } | null; ready: boolean; steps: SpecStep[]; more_rows_choices: number[];
  /** Who can write extra rows; empty while none are asked for. */ teachers: TeacherOption[];
};
export type PlanChoices = { settled: Record<string, Settling>; more_rows: number; teacher_model?: string };

const model = (id: string, rest: string) => `/api/v1/built-models/${encodeURIComponent(id)}/${rest}`;
const build = (id: string, rest: string) => `/api/v1/model-builds/${encodeURIComponent(id)}/${rest}`;
const send = (method: string, body: unknown = {}) => ({ method, body: JSON.stringify(body) });

export const readFixes = (token: string, id: string, signal?: AbortSignal) => apiRequest<ModelFixes>(model(id, 'fixes/'), token, { signal });
export const chooseFix = (token: string, id: string, fix: string, chosen: boolean) => apiRequest<ModelFixes>(model(id, `fixes/${fix}/`), token, send('PATCH', { chosen }));
export const removeFix = (token: string, id: string, fix: string) => apiRequest<ModelFixes>(model(id, `fixes/${fix}/`), token, { method: 'DELETE' });
/** Give saved examples to a model. What it can't learn comes back in `refused` and stays without a model. */
export const assignFixes = (token: string, id: string, which: { examples: string[] } | { from: string }) =>
  apiRequest<ModelFixes & { added: number; refused: RefusedExample[] }>(model(id, 'fixes/'), token, send('POST', which));

export const previewNext = (token: string, id: string, choices: PlanChoices, signal?: AbortSignal) =>
  apiRequest<NextPlan>(model(id, 'next-version/preview/'), token, { ...send('POST', choices), signal });
/** Start exactly the plan with this digest; the server refuses one that changed. */
export const startNext = (token: string, id: string, choices: PlanChoices, digest: string) =>
  apiRequest<BuildDetail>(model(id, 'next-version/'), token, send('POST', { ...choices, digest }));

/** Make a finished version live. Naming the outcome shows that the person saw it. */
export const makeLive = (token: string, id: string, outcome: BuildVerdict | 'not_scored') => apiRequest<BuildDetail>(build(id, 'use/'), token, send('POST', { outcome }));
export const keepVersion = (token: string, id: string) => apiRequest<BuildDetail>(build(id, 'keep/'), token, send('POST'));
export const compareAgain = (token: string, id: string) => apiRequest<BuildDetail>(build(id, 'compare/'), token, send('POST'));

/** The cases only the new version got right, and those only the other one did. */
export function changedCases(cases: BuildCase[]): { gained: BuildCase[]; lost: BuildCase[] } {
  return { gained: cases.filter(item => item.trained_passed && item.compared_passed === false), lost: cases.filter(item => item.compared_passed && item.trained_passed === false) };
}

/** What a person must do before "make it live": nothing for a better version, read a warning for the rest, and tick a box for a worse one. */
export const liveNeeds = (outcome: BuildVerdict | 'not_scored'): 'nothing' | 'confirm' | 'agree' => outcome === 'better' ? 'nothing' : outcome === 'worse' ? 'agree' : 'confirm';

/** The Inbox with one report open, also when it was handled. */
export const reportHash = (id: string) => `#inbox?report=${encodeURIComponent(id)}`;
export const reportInHash = (hash: string) => /^#inbox\?/.test(hash) ? new URLSearchParams(hash.split('?')[1]).get('report') ?? '' : '';
