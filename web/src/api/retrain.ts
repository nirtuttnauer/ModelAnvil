import type { TrainingConfiguration } from './training-workspace.ts';
import type { TrainingVerdict } from './run-detail.ts';

/** What to change for the next run, chosen from how the previous one went. */
export type RetrainFix = 'more_steps' | 'early_stopping' | 'lora' | 'lower_learning_rate' | 'same';

export interface RetrainSource {
  run_id: string; recipe_type: string; total_steps: number; tokenizer_version: number;
  base_model_version: number | null; dataset_revision: number | null;
  hyperparameters?: Record<string, unknown>;
  outcome?: { verdict: TrainingVerdict } | null;
}

export const MAX_STEPS = 3000;

/**
 * The next run's settings: the same model, examples and method, plus one change that addresses the verdict.
 * Only settings the form already offers are changed, and every change stays inside the form's limits.
 */
export function retrainSuggestion(run: RetrainSource): { fix: RetrainFix; changes: Partial<TrainingConfiguration> } {
  const same: Partial<TrainingConfiguration> = {
    recipe: run.recipe_type, base: run.base_model_version === null ? '' : String(run.base_model_version),
    tokenizer: String(run.tokenizer_version), selectedDataset: run.dataset_revision === null ? '' : String(run.dataset_revision),
    preset: 'custom', steps: String(Math.min(MAX_STEPS, Math.max(1, run.total_steps))),
  };
  const doubled = String(Math.min(MAX_STEPS, Math.max(2, run.total_steps * 2)));
  const rate = typeof run.hyperparameters?.learning_rate === 'number' ? run.hyperparameters.learning_rate : null;
  switch (run.outcome?.verdict) {
    case 'still_improving':
      return run.total_steps >= MAX_STEPS ? { fix: 'same', changes: same } : { fix: 'more_steps', changes: { ...same, steps: doubled } };
    case 'overfitting':
      return { fix: 'early_stopping', changes: { ...same, earlyStop: 'on', earlyPatience: '2' } };
    case 'barely_learned':
      return run.recipe_type === 'full_sft' && run.base_model_version !== null
        ? { fix: 'lora', changes: { ...same, recipe: 'lora_adapter' } }
        : { fix: 'more_steps', changes: { ...same, steps: doubled } };
    case 'diverged':
      return rate ? { fix: 'lower_learning_rate', changes: { ...same, learningRate: String(rate / 2) } } : { fix: 'same', changes: same };
    default:
      return { fix: 'same', changes: same };
  }
}

/** Fine-tune link that opens the configure tab set up from a finished run. */
export function retrainHash(runId: string): string {
  return `#training?tab=configure&retrain=${encodeURIComponent(runId)}`;
}
