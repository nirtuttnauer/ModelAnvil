/** Experimental training of any imported Hugging Face model (hyperparameters.training, POST /training-runs/memory-plan/). */
import type { ModelVersion } from './training.ts';

export const SCALE_ARCHITECTURE = 'modelanvil.safetensors.v1';
export const SCALE_MAX_STEPS = 200_000;

export type ScalePrecision = 'bf16' | 'fp16' | 'fp32';
export interface ScaleLora { r: number; alpha: number; dropout: number; target_modules: 'all-linear' | string[]; rslora?: boolean; dora?: boolean }
export interface ScaleSettings {
  learning_rate?: number; weight_decay?: number; warmup_steps?: number; scheduler?: 'cosine' | 'linear' | 'constant';
  precision?: ScalePrecision; micro_batch_size?: number; gradient_accumulation_steps?: number; sequence_length?: number;
  packing?: boolean; gradient_checkpointing?: boolean; chunked_loss?: boolean; optimizer?: 'adamw' | 'adamw_8bit';
  max_grad_norm?: number; devices?: number; strategy?: 'single' | 'ddp' | 'fsdp'; checkpoint_every?: number;
  lora?: ScaleLora;
}
export type MemoryStatus = 'fits' | 'tight' | 'too_large';
export interface MemoryPlan {
  total_bytes: number; trainable_parameters: number; total_parameters: number;
  parts: Record<'weights' | 'gradients' | 'optimizer' | 'activations' | 'overhead', number>;
  fit: { usable_bytes: number; device_bytes: number; headroom_bytes: number; status: MemoryStatus };
  advice: Array<{ change: string; total_bytes: number; settings: ScaleSettings & { method?: 'full' | 'lora' | 'qlora' } }>;
  settings: Required<Omit<ScaleSettings, 'lora'>> & { lora: ScaleLora | null; method: 'full' | 'lora' | 'qlora' };
  tokens_per_step: number; tokens_per_second: number; effective_batch_size: number;
  model: { parameters: number; layers: number; hidden_size: number; vocabulary: number; context: number; model_type: string };
  hardware: { backend: string; memory_bytes: number; name: string };
}

/** Imported Hugging Face models train on the any-model runtime when the server reports it as eligible. */
export function isScaleModel(model: ModelVersion | undefined): boolean {
  return !!model && model.architecture_ref === SCALE_ARCHITECTURE && !!model.capabilities?.train?.eligible;
}

export function parseScaleSettings(raw: string): ScaleSettings {
  if (!raw) return {};
  try {
    const value = JSON.parse(raw);
    return value && typeof value === 'object' && !Array.isArray(value) ? value as ScaleSettings : {};
  } catch { return {}; }
}

/** Merge one change; nested LoRA settings merge field by field. */
export function updateScaleSettings(current: ScaleSettings, change: ScaleSettings): ScaleSettings {
  const next = { ...current, ...change };
  if (change.lora) next.lora = { ...(current.lora || { r: 16, alpha: 32, dropout: 0, target_modules: 'all-linear' }), ...change.lora };
  if (change.devices !== undefined) next.strategy = change.devices > 1 ? (current.strategy && current.strategy !== 'single' ? current.strategy : 'ddp') : 'single';
  return next;
}

/** Tokens a run will read: micro batch × accumulation × devices × sequence per optimizer step. */
export function tokensPerStep(settings: Pick<ScaleSettings, 'micro_batch_size' | 'gradient_accumulation_steps' | 'devices' | 'sequence_length'>): number {
  return (settings.micro_batch_size ?? 1) * (settings.gradient_accumulation_steps ?? 8) * (settings.devices ?? 1) * (settings.sequence_length ?? 2048);
}

export function formatTokens(count: number): string {
  if (count >= 1e6) return `${Number((count / 1e6).toFixed(1))}M`;
  if (count >= 1e3) return `${Number((count / 1e3).toFixed(count >= 1e4 ? 0 : 1))}K`;
  return `${Math.round(count)}`;
}

/** Hours or minutes for steps × tokens at the planner's throughput estimate. */
export function runDuration(steps: number, plan: Pick<MemoryPlan, 'tokens_per_step' | 'tokens_per_second'>): number | null {
  if (!steps || !plan.tokens_per_second) return null;
  return Math.ceil(steps * plan.tokens_per_step / plan.tokens_per_second / 60);
}
