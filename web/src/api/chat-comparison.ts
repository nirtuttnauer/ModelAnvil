import type { ChatMessage, LocalModel } from './inference.ts';

export function trainedChatModels(models: LocalModel[]): LocalModel[] {
  return models.filter(model => !!model.training_run_id || !!model.base_model_id);
}
export function matchedBaseModel(model: LocalModel | undefined, models: LocalModel[]): LocalModel | undefined {
  return model?.base_model_id && model.base_model_id !== model.id ? models.find(base => base.id === model.base_model_id) : undefined;
}
export interface ModelProvenance { fineTuned: boolean; baseModelId?: string; baseModel?: LocalModel; trainingRunId?: string }
/** Recorded lineage for a Playground model: the exact base version and the training run, when the API reports them. */
export function modelProvenance(model: LocalModel | undefined, models: LocalModel[]): ModelProvenance {
  const baseModelId = model?.base_model_id && model.base_model_id !== model.id ? model.base_model_id : undefined;
  return { fineTuned: !!model?.training_run_id || !!baseModelId, baseModelId,
    baseModel: baseModelId ? models.find(base => base.id === baseModelId) : undefined,
    trainingRunId: model?.training_run_id || undefined };
}
export function comparisonInput(history: ChatMessage[], freshContext: boolean): ChatMessage[] {
  if (!freshContext) return history;
  const last = [...history].reverse().find(message => message.role === 'user');
  return last ? [last] : [];
}
/**
 * Messages sent to the model for one generation. Plain text (the default for models without a
 * chat template) accepts exactly one user prompt, so it keeps the latest prompt and drops the
 * system instructions a chat template would render.
 */
export function promptMessages(history: ChatMessage[], options: { freshContext?: boolean; plain?: boolean; system?: string } = {}): ChatMessage[] {
  const kept = comparisonInput(history, !!options.freshContext || !!options.plain);
  return options.system?.trim() && !options.plain ? [{ role: 'system', content: options.system }, ...kept] : kept;
}
export function sharedOutputLimit(first: LocalModel | undefined, second: LocalModel | undefined): number {
  return Math.min(first?.max_tokens || 256, second?.max_tokens || 256,
    Math.max(1, (first?.context_limit || 2048) - 8), Math.max(1, (second?.context_limit || 2048) - 8));
}
