import type { ModelTerms } from './model-spec.ts';
import type { BuildVerdict, ScoreRange, TestAuthor } from './model-builds.ts';
import { ApiRequestError, apiPath, apiRequest, authHeaders, getActiveProjectId } from './client.ts';

/** A signed model passport (schema modelanvil.passport/v2; v1 had no build_test), as the API returns it. */
export interface PassportModelRef {
  id: string; name: string; /** What people called it when the passport was issued. Older passports have none. */ display_name?: string; version: number; architecture: string | null; parameters: number | null;
  license: string | null; source_repo: string | null;
}
/** Whether people know this model by another name than the technical one in the file. */
export const renamed = (model: { name: string; display_name?: string | null }) => !!model.display_name && model.display_name !== model.name;
export interface PassportSource { kind: string; name: string; revision: string | null; items: number | null; license: string | null; digest: string | null }
/** Who wrote the training rows (modelanvil/data/row_sources.py). Missing or null: the data does not say. */
export interface RowSources {
  version: number; rows: Record<'teacher' | 'person' | 'uploaded' | 'corrected' | 'not_recorded', number>;
  teachers: { id: string; where?: 'this_computer' | 'outside' | 'not_recorded'; name?: string; provider?: string; model?: string; terms?: ModelTerms; rows: number;
    /** Rows it wrote whose answer a person then changed. */ corrected?: number }[];
}
export interface PassportMetric { key: string; slice: string; value: number | null; cases?: number; interval?: Record<string, unknown> | null }
export interface PassportEvaluation {
  run_id: string; suite: string | null; suite_version: number | null; scorer: string | null; baseline: string | null; completed_at: string | null;
  metrics: PassportMetric[]; baseline_metrics: PassportMetric[]; comparable_with_baseline: boolean;
  coverage: { completed: number; missing: number | null; failed: number; total: number | null };
}
export interface PassportBenchmark {
  kind: 'training' | 'inference'; device: string; backend: string | null; runtime: string | null;
  unit: 'examples_per_second' | 'tokens_per_second'; value: number | null; latency_p50_s?: number | null; latency_p95_s?: number | null; samples: number;
}
export interface PassportLineageStep { model: string | null; model_id: string | null; trained_by_run: string | null; method: string; dataset: string | null; completed_at: string | null; source_repo?: string | null }
export interface PassportFailure { case_id: string; slice: string; score: number | null; reason: string | null; input?: string; expected?: string; got?: string }
/** The blind test of the build that made the model. Null means no build tested it, never that it did badly. */
export interface PassportBuildTest {
  build_id: string; metric: string | null; outcome: BuildVerdict; cases: number; minimum_cases: number; wins: number; losses: number; p_value: number;
  model: PassportTestSide; base: PassportTestSide; test_author: TestAuthor; test_authors: { teacher: number; person: number } | null;
  cases_digest: string | null; completed_at: string | null; failures?: { input: string; expected: string; got: string }[];
}
export interface PassportTestSide { passed: number; score: number | null; range: ScoreRange | null; instructions: string | null }
export interface Passport {
  schema: 'modelanvil.passport/v1' | 'modelanvil.passport/v2';
  issued_at: string;
  issuer: { product: string; version: string; algorithm: string; key_id: string; public_key: string };
  model: PassportModelRef & { description: string | null; intended_tasks: string[]; state: string };
  base_model: PassportModelRef | null;
  lineage: PassportLineageStep[];
  data: { dataset: string; revision: number; rows: number | null; manifest_digest: string | null; sources: PassportSource[]; licenses: string[]; licenses_declared: boolean; row_sources?: RowSources | null } | null;
  training: { run_id: string; method: string; runtime: string | null; device: { backend: string | null; name: string | null } | null; steps: number; verdict: string | null; duration_seconds: number | null; cost: { amount: number; currency: string } | null; [key: string]: unknown };
  build_test?: PassportBuildTest | null;
  evaluations: PassportEvaluation[];
  device_benchmarks: PassportBenchmark[];
  known_failures: PassportFailure[];
  includes_examples: boolean;
  digest: string;
  signature: { algorithm: 'ed25519'; key_id: string; public_key: string; value: string };
}
export interface PassportCheck {
  valid: boolean; digest_matches: boolean; signature_valid: boolean; issued_here: boolean; key_id: string | null; reason: string;
  model?: { name: string; version: number }; issued_at?: string;
  /** This installation signed with that key until then. */
  identity_replaced_at?: string;
}

export function passportPath(runId: string, query: Record<string, string> = {}): string {
  const search = new URLSearchParams(query).toString();
  return `/api/v1/training-runs/${encodeURIComponent(runId)}/passport/${search ? `?${search}` : ''}`;
}

export function getPassport(runId: string, token: string, signal?: AbortSignal): Promise<Passport> {
  return apiRequest<Passport>(passportPath(runId), token, { signal });
}

export function checkPassport(passport: unknown, token: string): Promise<PassportCheck> {
  return apiRequest<PassportCheck>('/api/v1/passports/verify/', token, { method: 'POST', body: JSON.stringify({ passport }) });
}

/** Stems a file name the same way the API's Content-Disposition does. */
export function passportFileName(passport: Pick<Passport, 'model'>, suffix: 'json' | 'md'): string {
  const stem = `${passport.model.name}-r${passport.model.version}`.replace(/[^A-Za-z0-9._-]+/g, '-').replace(/^[-.]+|[-.]+$/g, '') || 'model';
  return `${stem}.passport.${suffix}`;
}

/** Fetch the downloadable passport (JSON or the Markdown card) with the workspace's authorization. */
export async function fetchPassportFile(runId: string, token: string, format: 'json' | 'md', examples: boolean): Promise<Blob> {
  const query: Record<string, string> = { download: '1' };
  if (format === 'md') query.as = 'markdown';
  if (examples) query.examples = '1';
  const headers = authHeaders(token);
  const project = getActiveProjectId();
  if (project) headers.set('X-Project-ID', project);
  const response = await fetch(apiPath(passportPath(runId, query)), { headers, redirect: 'error' });
  if (!response.ok) throw new ApiRequestError(`Download failed (HTTP ${response.status}).`, response.status);
  return response.blob();
}

export function saveBlob(blob: Blob, name: string): void {
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url; anchor.download = name; anchor.click();
  URL.revokeObjectURL(url);
}

/** The headline score of an evaluation: the first "all" metric, with the baseline's matching value. */
export function headlineScore(evaluation: PassportEvaluation): { key: string; value: number | null; baseline: number | null } | null {
  const metric = evaluation.metrics.find(m => m.slice === 'all') ?? evaluation.metrics[0];
  if (!metric) return null;
  const base = evaluation.baseline_metrics.find(m => m.key === metric.key && m.slice === metric.slice);
  return { key: metric.key, value: metric.value, baseline: base?.value ?? null };
}

/** Lineage reads oldest to newest in the card, the reverse of the API's order. */
export function lineageChain(passport: Pick<Passport, 'lineage'>): PassportLineageStep[] {
  return [...passport.lineage].reverse();
}

/** One model shared in the organization's private exchange (experimental). */
export interface ExchangeListing {
  id: string;
  model: { id: string; name: string; display_name?: string | null; version: number };
  summary: string;
  project: { id: string; name: string };
  mine: boolean;
  adopted_here: boolean;
  adoptions: number;
  listed_at: string;
  training_run: string | null;
  digest: string;
  signature: { valid: boolean; issued_here: boolean; key_id: string | null };
  issued_at: string | null;
  highlights: {
    base_model: string | null; parameters: number | null; method: string | null; dataset: string | null;
    licenses: string[]; licenses_declared: boolean;
    score: { suite: string | null; key: string; value: number | null; baseline: number | null } | null;
    speed: { kind: string; device: string; unit: string; value: number | null } | null;
    generations: number; known_failures: number;
  };
  /** Present only when public models are on (experimental). */
  public?: PublicState;
}
export interface ExchangeState { enabled: boolean; public_enabled?: boolean; listings: ExchangeListing[] }
export type ExchangeAction = 'adopt' | 'release' | 'withdraw';

/** ModelAnvil re-running one score a public model claims. */
export interface ScoreCheck {
  suite: string | null; evaluation: string; metric: string | null; claimed: number | null; observed: number | null;
  status: 'queued' | 'reproduced' | 'expired' | 'differs' | 'failed' | 'unavailable';
  reason: string | null; checked_at: string | null; fresh_until: string | null;
}
export type PublicVerdict = 'checked' | 'partly_checked' | 'checking' | 'differs' | 'unchecked';
export interface PublicState { published_at: string | null; verdict: PublicVerdict | null; score_checks: ScoreCheck[]; url: string | null }
export type PublicAction = 'publish' | 'unpublish' | 'recheck';

export function changePublic(id: string, action: PublicAction, token: string): Promise<ExchangeListing> {
  return apiRequest(`/api/v1/exchange/public/${encodeURIComponent(id)}/${action}/`, token, { method: 'POST', body: '{}' });
}

/** Badge tone for a public model's verdict: only scores ModelAnvil reproduced itself read as good news. */
export function verdictTone(verdict: PublicVerdict | null): 'success' | 'info' | 'error' | 'caution' | 'neutral' {
  return verdict === 'checked' ? 'success' : verdict === 'checking' ? 'info' : verdict === 'differs' ? 'error'
    : verdict === 'partly_checked' ? 'caution' : 'neutral';
}

/** The human-readable public card for a published model. */
export function publicCardUrl(state: Pick<PublicState, 'url'>): string | null {
  return state.url ? `${state.url}?as=markdown` : null;
}

export function getExchange(token: string, signal?: AbortSignal): Promise<ExchangeState> {
  return apiRequest<ExchangeState>('/api/v1/exchange/', token, { signal });
}

export function shareModel(runId: string, summary: string, token: string): Promise<ExchangeListing> {
  return apiRequest<ExchangeListing>('/api/v1/exchange/listings/', token, { method: 'POST', body: JSON.stringify({ training_run: runId, summary }) });
}

export function changeListing(id: string, action: ExchangeAction, token: string): Promise<Partial<ExchangeListing> & { withdrawn?: boolean; released?: boolean }> {
  return apiRequest(`/api/v1/exchange/listings/${encodeURIComponent(id)}/${action}/`, token, { method: 'POST', body: '{}' });
}

/** Listings the person can act on first: models other projects shared and this one does not use yet, then in use, then their own. */
export function orderListings(listings: ExchangeListing[]): ExchangeListing[] {
  const rank = (item: ExchangeListing) => item.mine ? 2 : item.adopted_here ? 1 : 0;
  return [...listings].sort((a, b) => rank(a) - rank(b) || b.listed_at.localeCompare(a.listed_at));
}
