import { ApiRequestError, apiPath, apiRequest, authHeaders, getActiveProjectId } from './client.ts';

/** A signed model passport (schema modelanvil.passport/v1), as the API returns it. */
export interface PassportModelRef {
  id: string; name: string; version: number; architecture: string | null; parameters: number | null;
  license: string | null; source_repo: string | null;
}
export interface PassportSource { kind: string; name: string; revision: string | null; items: number | null; license: string | null; digest: string | null }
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
export interface Passport {
  schema: 'modelanvil.passport/v1';
  issued_at: string;
  issuer: { product: string; version: string; algorithm: string; key_id: string; public_key: string };
  model: PassportModelRef & { description: string | null; intended_tasks: string[]; state: string };
  base_model: PassportModelRef | null;
  lineage: PassportLineageStep[];
  data: { dataset: string; revision: number; rows: number | null; manifest_digest: string | null; sources: PassportSource[]; licenses: string[]; licenses_declared: boolean } | null;
  training: { run_id: string; method: string; runtime: string | null; device: { backend: string | null; name: string | null } | null; steps: number; verdict: string | null; duration_seconds: number | null; cost: { amount: number; currency: string } | null; [key: string]: unknown };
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
