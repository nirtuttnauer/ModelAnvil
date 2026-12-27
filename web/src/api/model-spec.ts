/** Describe a model in words: the spec the server reads from it, and the plan that builds it. Changes nothing. */
import { apiRequest } from './client.ts';

export type SpecTask = 'classification' | 'extraction' | 'guardrail' | 'chat';
export type SpecDevice = 'phone' | 'browser' | 'laptop' | 'server';
export type SpecMetric = 'label' | 'json_match' | 'token_f1';
export type ModelSpec = {
  name: string; description: string; task: SpecTask; labels: string[]; language: string; parameters: number;
  device: SpecDevice; latency_ms: number | null; metric: SpecMetric; examples: 12 | 24 | 48;
  /** Blind cases, written on top of the training examples. */ test_cases: 30 | 60 | 100;
};
export type SpecField = keyof ModelSpec;
export type SpecAssumption = { field: SpecField; reason: string };
export type SpecStep = { id: 'write' | 'hold_out' | 'approve' | 'train' | 'evaluate' | 'package' | 'deploy'; title: string; detail: string; automatic: boolean };
export type SpecPlan = {
  base_model: { name: string; parameters: number };
  /** The size table's pick for this spec, when it differs from the model this computer trains. */
  suggested_model: { name: string; parameters: number } | null;
  advice: { method: 'full' | 'lora' | 'qlora'; epochs: number; steps: number; learning_rate: number; minutes: [number, number]; backend: string;
    fits: { status: 'fits' | 'tight' | 'too_large' } & Record<string, unknown>; warnings: string[] } | null;
  /** What the teacher writes, and about how long it takes ([low, high] minutes; measured = from this project's earlier builds). */
  writing?: { examples: number; training: number; test: number; minutes: [number, number]; measured: boolean };
  steps: SpecStep[]; warnings: string[];
  teacher_brief: { mode: 'assistant' | 'guardrail'; task: string; rules: string; count: number };
};
export type SpecDraft = { spec: ModelSpec; assumptions: SpecAssumption[]; plan: SpecPlan; compute: { available: boolean; device: string | null } };

export const SPEC_TASKS: SpecTask[] = ['classification', 'extraction', 'guardrail', 'chat'];
export const SPEC_DEVICES: SpecDevice[] = ['phone', 'browser', 'laptop', 'server'];
export const SPEC_SIZES = [135e6, 360e6, 500e6, 1.5e9, 3e9, 7e9];
export const SPEC_EXAMPLES = [12, 24, 48] as const;
export const SPEC_TEST_CASES = [30, 60, 100] as const;
/** Example descriptions offered as chips wherever a model can be described (keys of describe.example.*). */
export const DESCRIPTION_EXAMPLES = ['triage', 'extract', 'guard'] as const;

/** Where a description written elsewhere is drafted: the Describe card on Training reads it from the address, drafts it once and drops it. */
export function describeHash(description: string): string {
  return `#training?describe=${encodeURIComponent(description.trim())}`;
}

export function draftSpec(token: string, body: { description: string } | { spec: ModelSpec }, signal?: AbortSignal) {
  return apiRequest<SpecDraft>('/api/v1/model-specs/draft/', token, { method: 'POST', body: JSON.stringify(body), signal });
}

/** 135000000 -> "135M", 1500000000 -> "1.5B". */
export function formatSize(parameters: number): string {
  if (parameters >= 1e9) return `${Number((parameters / 1e9).toFixed(1))}B`;
  return `${Math.round(parameters / 1e6)}M`;
}

/** Size choices always include the spec's own size, sorted. */
export function sizeChoices(current: number): number[] {
  return [...new Set([...SPEC_SIZES, current])].sort((a, b) => a - b);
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
  if (high >= 120) return { low: Math.max(1, Math.round(low / 60)), high: Math.max(1, Math.round(high / 60)), unit: 'hours' };
  return { low: Math.max(1, Math.round(low)), high: Math.max(1, Math.round(high)), unit: 'minutes' };
}
