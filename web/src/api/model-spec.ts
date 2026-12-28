/** Describe a model in words: the spec the server reads from it, and the plan that builds it. Changes nothing. */
import { apiRequest } from './client.ts';
import type { ExamplesReport } from './build-examples.ts';

export type SpecTask = 'classification' | 'extraction' | 'guardrail' | 'chat';
export type SpecDevice = 'phone' | 'browser' | 'laptop' | 'server';
export type SpecMetric = 'label' | 'json_match' | 'token_f1';
export type ModelSpec = {
  name: string; description: string;
  /** null until the person says which job it is. */
  task: SpecTask | null; labels: string[]; language: string;
  /** What the description asked for, or null. They never change which model is trained or where it runs. */
  parameters: number | null; device: SpecDevice | null; latency_ms: number | null;
  metric: SpecMetric | null; examples: 12 | 24 | 48;
  /** Blind cases, written on top of the training examples. */ test_cases: 30 | 60 | 100;
};
export type SpecField = keyof ModelSpec;
export type SpecAssumption = { field: SpecField; reason: string };
export type SpecStep = { id: 'test' | 'write' | 'hold_out' | 'approve' | 'train' | 'evaluate' | 'package' | 'deploy'; title: string; detail: string; automatic: boolean };
/** One thing the description asked for, beside what the build will do. */
export type SpecRequest =
  | { code: 'model_size'; status: 'met' | 'different'; requested: number; actual: number; text: string }
  | { code: 'device'; status: 'met' | 'different'; requested: SpecDevice; actual: 'this_computer'; text: string }
  | LabelDifference
  | { code: 'response_time'; status: 'not_measured'; requested: number; actual: null; text: string };
/** The description and the person's examples name different labels. `actual` identifies this exact difference. */
export type LabelDifference = { code: 'labels'; status: 'different'; requested: string[]; actual: string; text: string;
  only_in_examples: { label: string; count: number }[]; only_in_description: string[] };
export type LanguageEvidence = { language: string; level: 'tested' | 'weak' | 'not_tested'; note: string; message_characters: number | null };
export type SpecPlan = {
  base_model: { name: string; parameters: number };
  /** Previews show answers side by side: no verdict, and the build never deploys them. */
  support: { level: 'supported' | 'preview'; reason: string };
  comparison: SpecRequest[]; language: LanguageEvidence;
  /** Who writes the examples, or null until someone chose. outside: the description and the examples leave this computer. */
  teacher?: { id: string; name: string; outside: boolean; provider?: string } | null;
  advice: { method: 'full' | 'lora' | 'qlora'; epochs: number; steps: number; learning_rate: number; minutes: [number, number]; backend: string;
    fits: { status: 'fits' | 'tight' | 'too_large' } & Record<string, unknown>; warnings: string[] } | null;
  /** What the teacher writes, and about how long it takes ([low, high] minutes; measured = from this project's earlier builds). */
  writing?: { examples: number; training: number; test: number; minutes: [number, number]; measured: boolean;
    /** The part before a person can check the blind test. */ test_minutes?: [number, number] };
  steps: SpecStep[]; warnings: string[];
  teacher_brief: { mode: 'assistant' | 'guardrail'; task: string; rules: string; count: number };
};
/** One answer to "who writes the examples?" (modelanvil/builds/teachers.py). */
export type TeacherOption = { id: string; where: 'this_computer' | 'outside'; name: string; provider?: string; host?: string;
  /** What leaves this computer. */ receives: TeacherReceives[];
  terms?: ModelTerms; /** On the answer "this computer": the terms of each model here, by its id. */ model_terms?: Record<string, ModelTerms> };
/** What is known about a model's terms (modelanvil/runners/model_terms.py). Unknown never means "no limits". */
export type ModelTerms = { reviewed: boolean; changed?: boolean; /** The license is only what was recorded when the model was added here. */ declared?: boolean; license: string; license_link: string; link: string; checked_on: string | null;
  open: TermsAnswer; learns_from_prompts: TermsAnswer; limits_training: TermsAnswer };
export type TermsAnswer = 'yes' | 'no' | 'unknown';
export type TeacherReceives = 'description' | 'rules' | 'labels' | 'examples';
export type SpecDraft = { spec: ModelSpec; teachers?: TeacherOption[]; assumptions: SpecAssumption[]; plan: SpecPlan | null; compute: { available: boolean; device: string | null };
  /** Jobs the server offers as a preview only (SUPPORTED_JOBS in modelanvil/runners/model_spec.py is the one setting). */ preview_jobs?: SpecTask[];
  /** What the server found in the person's own examples, when the build starts from them. */ examples?: ExamplesReport | null };

/** `teacher_model` for a build that keeps everything here. */
export const THIS_COMPUTER = 'this_computer';
export const SPEC_TASKS: SpecTask[] = ['classification', 'extraction', 'guardrail', 'chat'];
export const TASK_METRIC: Record<SpecTask, SpecMetric> = { classification: 'label', guardrail: 'label', extraction: 'json_match', chat: 'token_f1' };
export const SPEC_EXAMPLES = [12, 24, 48] as const;
export const SPEC_TEST_CASES = [30, 60, 100] as const;
/** Example descriptions offered as chips wherever a model can be described (keys of describe.example.*). */
export const DESCRIPTION_EXAMPLES = ['tickets', 'reviews', 'refund'] as const;

/** Where a description written elsewhere is drafted: the Describe card on Training reads it from the address, drafts it once and drops it. */
/** Where a new model starts: one sentence about its job. */
export const BUILD_MODEL_HASH = '#training?describe=';
export function describeHash(description: string): string {
  return `#training?describe=${encodeURIComponent(description.trim())}`;
}

export function draftSpec(token: string, body: ({ description: string } | { spec: ModelSpec }) & { teacher_model?: string; deploy?: 'if_better' | 'never'; dataset_revision?: string | number; test_version?: string }, signal?: AbortSignal) {
  return apiRequest<SpecDraft>('/api/v1/model-specs/draft/', token, { method: 'POST', body: JSON.stringify(body), signal });
}

/** 135000000 -> "135M", 1500000000 -> "1.5B". */
export function formatSize(parameters: number): string {
  if (parameters >= 1e9) return `${Number((parameters / 1e9).toFixed(1))}B`;
  return `${Math.round(parameters / 1e6)}M`;
}

/** Requests the build will not meet. It starts only once the person has accepted them. */
export function differences(plan: SpecPlan | null | undefined): SpecRequest[] {
  return (plan?.comparison || []).filter(item => item.status === 'different');
}

/** What the API needs to hear back for each accepted difference: its code and what the build does instead. */
export const acceptedDifferences = (plan: SpecPlan | null | undefined) => differences(plan).map(item => `${item.code}:${item.actual}`);

/** Identifies a set of differences, so accepting one set never accepts a later, different one. */
export function differencesKey(plan: SpecPlan | null | undefined): string {
  return differences(plan).map(item => `${item.code}:${item.requested}:${item.actual}`).join('|');
}

/** "billing, bugs ,, other" -> ["billing", "bugs", "other"]; duplicates dropped, order kept. */
export function parseLabels(text: string): string[] {
  const seen = new Set<string>();
  return text.split(/[,\n]/).map(part => part.trim()).filter(part => part && !seen.has(part.toLowerCase()) && seen.add(part.toLowerCase()));
}

/** Fields the server had to guess, for marking them in the form. */
export function guessedFields(assumptions: SpecAssumption[]): Set<SpecField> {
  return new Set(assumptions.map(item => item.field));
}

/** "2 to 8 minutes" style range from the advisor's [optimistic, conservative] minutes. */
export function minutesRange([low, high]: [number, number]): { low: number; high: number; unit: 'minutes' | 'hours' } {
  const unit = high >= 120 ? 'hours' : 'minutes', size = unit === 'hours' ? 60 : 1;
  // Two ends that round to the same number would read "1 to 1", so the upper end is always at least one more.
  const from = Math.max(1, Math.round(low / size));
  return { low: from, high: Math.max(from + 1, Math.round(high / size)), unit };
}

/** How long a person stays at the computer before they can approve the blind test, rounded up to be on the safe side. */
export function stayTime(minutes: [number, number]): { count: number; unit: 'minutes' | 'hours' } {
  const high = Math.max(1, Math.ceil(minutes[1]));
  return high >= 120 ? { count: Math.ceil(high / 60), unit: 'hours' } : { count: high, unit: 'minutes' };
}
