/** Model builds: one spec carried from teacher-written examples to a scored, deployed model without clicks. */
import { apiRequest } from './client.ts';
import type { ModelSpec, SpecPlan, TeacherOption } from './model-spec.ts';

export type BuildStatus = 'queued' | 'running' | 'waiting' | 'completed' | 'failed' | 'cancelled';
export type BuildStepState = 'pending' | 'running' | 'waiting' | 'done' | 'skipped' | 'failed';
export type BuildStep = { id: string; title: string; state: BuildStepState; note: string; started_at: string | null; finished_at: string | null };
/** The four outcomes of the shared rule (modelanvil/core/decision_report.py). The server decides; the app only shows it. */
export type BuildVerdict = 'better' | 'worse' | 'no_clear_difference' | 'too_few_cases';
export type ScoreRange = { lower: number; upper: number };
export type TestAuthor = 'teacher' | 'person' | 'both' | 'unknown';
/** Who did something to a case, and when. */
export type CaseStamp = { by: string; at: string };
export type BuildCase = { id: string; input: string; expected: string; target: string; author?: 'teacher' | 'person';
  /** The first text and answer of a case a person changed. */ original?: { input: string; expected: string; author?: 'teacher' | 'person' };
  checked?: CaseStamp; changed?: CaseStamp; added?: CaseStamp; removed?: CaseStamp; base_answer?: string; compared_answer?: string; trained_answer?: string; base_passed?: boolean; compared_passed?: boolean; trained_passed?: boolean };
/** A correction this version trained on, asked again afterwards. It never counts in the blind test. */
export type LearnedFix = { id: string; input: string; answer: string; trained_answer?: string; trained_passed?: boolean };
/** What a person can still decide about a finished next version. */
export type VersionChoice = { name: string; live: boolean; live_version: number | null; something_live: boolean; compare_again: boolean;
  kept: { version: number | null; by: { name?: string }; at: string } | null; stopped: string | null };
/** An approved blind test, fixed so several builds can be scored on the same questions. */
export type TestVersion = { id: string; name: string; model: string; version: number; cases: number; task: string; metric: string; labels: string[]; digest: string;
  approved_by: { name?: string; agent?: string }; approved_at: string | null; /** How many models it has scored. */ used: number; add_fresh_cases: boolean };
export type BuildSummary = {
  build_id: string; name: string; /** The model this build is a version of. */ model: { id: string; name: string; version: number }; status: BuildStatus; step: string; steps: BuildStep[]; review: 'me' | 'skip'; deploy_policy: 'if_better' | 'never';
  error: string; created_at: string; started_at: string | null; finished_at: string | null; approved_at: string | null;
  /** Seconds the build worked, and seconds it was asleep, waiting or stopped. Null for builds from before this was counted. */
  worked_seconds?: number | null; waited_seconds?: number | null;
  /** The fixed test this build is scored on, once approved. */ test_version?: TestVersion | null;
  /** Who approved the blind test, and the connected agent they did it through. Empty when nobody did, or for older builds. */ approved_by?: { name?: string; agent?: string };
  spec: ModelSpec; written: number; kept: number; verdict: BuildVerdict | null; evaluation: BuildEvaluation | null; /** The name it once went live under. Another version may be live there now: see ``standing``. */ deployment: string | null; /** Only in lists, for finished builds. */ standing?: BuildStanding | null; training_run: string; dataset_revision: number | null;
  source?: ExampleSource | null; split?: RowSplit | null;
  /** It is being deleted right now. */ deleting?: boolean;
};
/** What happened to every row of the person's examples: `train`, `test` and `dropped` add up to `file_rows`; `teacher` rows come on top.
 * With `fixed_test` the build is scored on an approved test, so no row is set aside. */
export type RowSplit = { file_rows: number; train: number; test: number; teacher: number; fixed_test?: boolean; dropped: Partial<Record<DropReason, number>> };
export type DropReason = 'no_answer' | 'conversation' | 'unknown_label' | 'too_long' | 'contradiction' | 'copy' | 'reserved' | 'removed_before' | 'repeats_test';
/** The exact dataset version a build was started from. */
export type ExampleSource = { dataset_id: string; dataset_name: string; revision_id: string; revision_no: number };
export type BuildEvaluation = { outcome: BuildVerdict; cases: number; base_passed: number; trained_passed: number; wins: number; losses: number; p_value?: number; reason?: string; base_score: number | null; trained_score: number | null;
  /** What the outcome is about: the base model, or for a next version the one it would replace. `wins` and `losses` are against it. */
  against?: 'base' | 'live' | 'previous'; against_version?: number | null; compared_passed?: number; compared_score?: number | null; compared_range?: ScoreRange | null;
  base_range?: ScoreRange | null; trained_range?: ScoreRange | null; test_author?: TestAuthor; test_authors?: { teacher: number; person: number } | null };
/** One connected model asked for one purpose. Calls include the failed and repeated ones. */
export type SentCalls = { provider: string; host: string; model: string; upstream_model: string; purpose: 'writing' | 'checking' | 'testing';
  kinds: ('description' | 'rules' | 'labels' | 'examples')[]; calls: number; failed: number; retries: number; first_at: string; last_at: string };
export type SentRecord = { state: 'not_recorded' | 'nothing' | 'sent'; calls: SentCalls[]; downloads: { name: string; revision: string; host: string }[] };
export type BuildDetail = BuildSummary & {
  /** Set once a next version is finished; a person chooses whether it goes live. */ decision?: VersionChoice | null;
  /** The plan as it was when the build started. */ plan?: Partial<SpecPlan>;
  teacher_model: string;
  /** Who the person let write the examples; `not_recorded` for builds from before this was saved, `nobody` when the person's own rows were enough. */
  teacher_choice?: { where: 'not_recorded' | 'nobody' } | (Omit<TeacherOption, 'id'> & { model: string });
  /** What the build sent outside this computer, without the text; `not_recorded` for builds from before this was kept. */
  sent?: SentRecord;
  test_cases: BuildCase[];
  /** Taken out of the test by a person; each can be put back until the test is approved. */
  removed_cases?: BuildCase[];
  /** Set when no runner has touched a build that needs one (see pipeline.stalled). */
  stalled?: boolean;
  /** Whether the computer that builds is kept awake (see pipeline.awake_state). Null when nobody knows. */
  awake?: 'on' | 'unsupported' | 'released' | null;
  /** When the blind test is expected to be ready for a person; null once it is, or in builds that write it later. */
  test_ready_at?: string | null;
  result: { evaluation?: BuildEvaluation;
    /** What was tight on the computer when the build started or was carried on. */
    start_warnings?: string[];
    /** Replies and extraction: both models' answers for a person to compare, without a verdict. */
    preview?: { cases: number; reason: string };
    /** How long the trained model's answers took, when the description asked for a speed. */
    speed?: { requested_ms: number; median_ms: number; answers: number; computer: string; device: string };
    /** Set for a next version: what it is compared with. */ compared?: { kind: 'live' | 'previous'; model: string; version: number | null };
    learned?: { asked: number; right: number | null; cases: LearnedFix[] };
    used?: { by: { name?: string }; at: string; outcome: BuildVerdict | null; instead_of: number | null };
    cases?: BuildCase[]; deployment?: string; used_anyway?: BuildVerdict; trained_model?: string; base_model?: string; training_loss?: number | null; training_steps?: number };
};

/** Whether an outcome is about the version this one would replace, and not about the base model. */
export const isNext = (evaluation: Pick<BuildEvaluation, 'against'>) => !!evaluation.against && evaluation.against !== 'base';

/** The words for an outcome in a list, where only the names of the two sides differ. */
export const outcomeKey = ({ outcome, against }: Pick<BuildEvaluation, 'outcome' | 'against'>) =>
  isNext({ against }) && (outcome === 'better' || outcome === 'worse') ? `improve.line.${outcome}` as const : `build.verdict.${outcome}` as const;

export const ACTIVE_BUILD: BuildStatus[] = ['queued', 'running', 'waiting'];
export const isActive = (status: BuildStatus) => ACTIVE_BUILD.includes(status);

export function startBuild(token: string, spec: ModelSpec, options: { review: 'me' | 'skip'; deploy: 'if_better' | 'never'; teacher_model?: string; accept_differences?: string[]; dataset_revision?: string | number; test_version?: string; /** Make the next version of this model instead of a new one. */ model?: string }) {
  return apiRequest<BuildDetail>('/api/v1/model-builds/', token, { method: 'POST', body: JSON.stringify({ spec, ...options }) });
}
export function listTestVersions(token: string, signal?: AbortSignal) {
  return apiRequest<{ results: TestVersion[] }>('/api/v1/model-builds/test-versions/', token, { signal }).then(data => data.results);
}
/** The tests that fit a job: the same kind, scored the same way, with the same labels. The server refuses the others. */
export function fittingTests(tests: TestVersion[], spec: ModelSpec): TestVersion[] {
  const key = (labels: string[]) => labels.map(label => label.toLowerCase()).sort().join('\n');
  return tests.filter(test => test.task === spec.task && test.metric === spec.metric && key(test.labels) === key(spec.labels));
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
/** Fewest cases that can show which model is better (modelanvil/core/decision_report.py). */
export const DECISIVE_CASES = 30;
const casePath = (id: string, caseId = '') => `/api/v1/model-builds/${encodeURIComponent(id)}/test-cases/${caseId && `${encodeURIComponent(caseId)}/`}`;
/** Correct a case of a waiting blind test, or mark it as checked. Every call saves one change. */
export function changeTestCase(token: string, id: string, caseId: string, change: { input?: string; expected?: string; checked?: boolean }) {
  return apiRequest<BuildDetail>(casePath(id, caseId), token, { method: 'PATCH', body: JSON.stringify(change) });
}
export function addTestCase(token: string, id: string, input: string, expected: string) {
  return apiRequest<BuildDetail>(casePath(id), token, { method: 'POST', body: JSON.stringify({ input, expected }) });
}
export function removeTestCase(token: string, id: string, caseId: string) {
  return apiRequest<BuildDetail>(casePath(id, caseId), token, { method: 'DELETE' });
}
export function putBackTestCase(token: string, id: string, caseId: string) {
  return apiRequest<BuildDetail>(casePath(id, caseId), token, { method: 'PATCH', body: JSON.stringify({ removed: false }) });
}
export const caseNumber = (item: { id: string }) => item.id.replace(/^c/, '');
export const checkedCases = (cases: BuildCase[]) => cases.filter(item => item.checked).length;
/** The id of the case ``step`` rows away, or undefined past either end. */
export const neighbour = (cases: { id: string }[], id: string, step: 1 | -1) => cases[cases.findIndex(item => item.id === id) + step]?.id;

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

/** Link that opens a build on the page of its model. The page looks the model up and keeps its own address (api/built-models.ts). */
export const buildHash = (id: string) => `#model?build=${encodeURIComponent(id)}`;
/** Older links opened a build on Fine-tune or on Overview: the address that opens it now, or null for any other link. */
export function movedBuildLink(hash: string): string | null {
  const id = /^#(training|overview)\?/.test(hash) ? new URLSearchParams(hash.slice(hash.indexOf('?') + 1)).get('build') : null;
  return id ? buildHash(id) : null;
}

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

/** Where a finished version stands now. ``name`` is what apps call, when it is live. */
export type BuildStanding = { state: 'live' | 'waiting' | 'kept_other' | 'was_live' | 'not_live'; name: string | null };

/** What the scorecard row says under a build's name. */
export type BuildLine =
  | { kind: 'approve' } | { kind: 'failed'; error: string } | { kind: 'step'; done: number; total: number; title: string }
  | { kind: 'verdict'; verdict: BuildVerdict; trained: number; base: number; cases: number; standing: BuildStanding; /** A next version, scored against the one it would replace. */ next: boolean }
  | { kind: 'finished' };

export function buildLine(build: BuildSummary): BuildLine {
  if (build.status === 'waiting') return { kind: 'approve' };
  if (build.status === 'failed') return { kind: 'failed', error: build.error };
  if (isActive(build.status)) {
    const { done, total } = buildProgress(build.steps);
    return { kind: 'step', done, total, title: build.steps.find(step => step.id === build.step)?.title || build.step };
  }
  const evaluation = build.evaluation;
  if (evaluation) return { kind: 'verdict', verdict: evaluation.outcome, trained: evaluation.trained_passed, base: evaluation.compared_passed ?? evaluation.base_passed, cases: evaluation.cases, standing: build.standing ?? { state: 'not_live', name: null }, next: isNext(evaluation) };
  return { kind: 'finished' };
}

/** One thing a deletion removes or keeps. The server sends kinds and names; the words are the app's. */
export type DeletionItem = { kind: 'build' | 'examples' | 'training' | 'model' | 'test' | 'source'; name: string; rows?: number; steps?: number; cases?: number };
export type KeptItem = DeletionItem & { reason: 'in_use' | 'yours'; used_by: { kind: string; name: string }[] };
export type DeletionPreview = { state: null; removed: DeletionItem[]; kept: KeptItem[]; serving: string[]; trying: string[]; bytes: number; files: number; answers: number; evaluations: number;
  /** Later versions that hold a copy of this one's training rows. */ taught: number[]; shared_copies: number; working: boolean; with_source: boolean; digest: string };
export type DeletionProgress = { state: 'stopping' | 'files' | 'done' | 'refused'; files_left: number; error: boolean; summary: { files?: number; names?: string[] } };
const deletionPath = (id: string) => `/api/v1/model-builds/${encodeURIComponent(id)}/deletion/`;
/** What deleting a build would remove and keep, or how far a deletion that was started is. */
export function readDeletion(token: string, id: string, source = false, signal?: AbortSignal) {
  return apiRequest<DeletionPreview | DeletionProgress>(`${deletionPath(id)}${source ? '?source=1' : ''}`, token, { signal });
}
/** Delete for good what the list with this digest showed. The server answers 409 when the list has changed since. */
export function deleteBuild(token: string, id: string, digest: string, source: boolean) {
  return apiRequest<DeletionProgress>(deletionPath(id), token, { method: 'POST', body: JSON.stringify({ digest, source }) });
}
