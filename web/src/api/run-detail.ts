import type { BuiltVersionName } from './model-names.ts';
import type { RunKind } from './runs';

export interface Bounded<T> {
  total: number;
  truncated: boolean;
  rows: T[];
}

export interface Checkpoint {
  checkpoint_id: string;
  step: number;
  state_digest: string;
  is_valid: boolean;
  contract_digest: string | null;
  weights_sha256: string | null;
  created_at: string;
}

export interface ResumeCandidate {
  available: boolean;
  reason: string;
  checkpoint_id: string | null;
  step: number | null;
  state_digest: string | null;
  contract_digest: string | null;
}

export interface Attempt {
  attempt_id: string;
  job_id: string;
  worker: string | null;
  worker_status: string | null;
  status: string;
  progress: number;
  error: string;
  lease_expires_at: string | null;
  started_at: string;
  completed_at: string | null;
  has_result: boolean;
}

export interface RunDetail {
  kind: RunKind;
  id: string;
  name: string;
  project: string | null;
  execution_mode: string;
  observed: {
    state: string;
    job_state: string | null;
    current_step: number | null;
    total_steps: number | null;
    progress: number | null;
    latest_loss: number | null;
    attempts: string | null;
    created_at: string;
    started_at: string | null;
    completed_at: string | null;
    updated_at: string;
  };
  desired: { action: string; acknowledged: boolean; note: string };
  ownership: {
    state: string;
    worker: string | null;
    worker_status: string | null;
    lease_expires_at: string | null;
    reason: string;
  };
  inputs: Record<string, unknown>;
  metrics: Bounded<Record<string, unknown>> & { latest_loss: number | null };
  checkpoints: (Bounded<Checkpoint> & { resume_candidate: ResumeCandidate }) | null;
  /** Training runs only: plain-language report computed from recorded values. */
  report?: TrainingReport;
  usage: {
    reservations: Array<{
      reservation_id: string;
      policy_name: string;
      unit: string;
      state: string;
      estimated_amount: string;
      settled_amount: string | null;
    }>;
    events: Array<{ usage_id: string; quantity: string; unit: string; occurred_at: string }>;
    events_truncated: boolean;
  };
  links: Record<string, string | string[] | null>;
  evidence: { level: string; source: string } | null;
  actions: {
    cancel: {
      available: boolean;
      requested: boolean;
      acknowledged: boolean;
      endpoint: string | null;
      blocked_by: string[];
    };
    resume: {
      available: boolean;
      endpoint?: string;
      recovery_run_id?: string | null;
      blocked_by: string[];
      permission: { role: string | null; required: string; satisfied: boolean };
      checkpoint?: ResumeCandidate;
      budget?: { state: string; reservable: boolean; reason: string };
      operator_path?: string;
      preserves_history: string;
    };
  };
  generated_at: string;
}

export type TrainingVerdict = 'in_progress' | 'not_enough_data' | 'failed' | 'diverged' | 'stopped_early' | 'overfitting' | 'barely_learned' | 'still_improving' | 'healthy';

export interface TrainingReport {
  verdict: TrainingVerdict;
  best_step: number | null;
  best_validation_loss: number | null;
  final_validation_loss: number | null;
  baseline_validation_loss: number | null;
  validation_improvement: number | null;
  training_loss_start: number | null;
  training_loss_end: number | null;
  training_improvement: number | null;
  tail_improvement: number | null;
  overfit_rise: number | null;
  duration_seconds: number | null;
  tokens_per_second: number | null;
  output_model: { id: string; name: string; version: number; built_version?: BuiltVersionName | null } | null;
  /** The newest comparison of the trained model with its starting model, when one was run. */
  evaluation?: {
    run_id: string; status: string; candidate_name: string | null; baseline_name: string | null; candidate_built_version?: BuiltVersionName | null; baseline_built_version?: BuiltVersionName | null; suite_name: string | null;
    metrics: { key: string; slice_name: string; value: number | null; sample_count: number; uncertainty_interval?: unknown }[];
    baseline_metrics: { key: string; slice_name: string; value: number | null; sample_count: number; uncertainty_interval?: unknown }[];
    comparison: { compatible: boolean; reason: string };
    case_coverage: { completed: number; missing: number | null; failed: number; total: number | null };
    /** The shared outcome, decided by the server. */
    result?: { outcome: 'better' | 'worse' | 'no_clear_difference' | 'too_few_cases' | null; cases: number; wins: number | null; losses: number | null; p_value: number | null; reason: string;
      slices: { slice: string; outcome: 'better' | 'worse' | 'no_clear_difference' | 'too_few_cases' }[] };
  } | null;
  recipe: {
    method: string;
    base_model: { id: string; name: string; version: number; built_version?: BuiltVersionName | null } | null;
    source_repo: string | null;
    dataset: { id: string; name: string; revision: number; rows: number | null } | null;
    examples: { train: number | null; validation: number | null; test: number | null };
    steps: number;
    epochs: number | null;
    learning_rate: number | null;
    adapter_rank: number | null;
    trainable_parameters: number | null;
    early_stopping: boolean;
    distillation: boolean;
    seed: number;
  };
}

export function linkId(value: string | string[] | null | undefined) {
  return Array.isArray(value) ? value[0] ?? '' : (value ?? '');
}
