/** Recommended training settings for the chosen model, dataset and machine (POST /training-runs/advice/). */
import type { HardwareWorker } from './model-hardware.ts';
import { t } from '../i18n/index.ts';

export type AdviceGoal = 'fast' | 'balanced' | 'quality';
export type AdviceTask = 'chat' | 'classification' | 'completion';
export type AdviceMethod = 'full' | 'lora' | 'qlora';
export type MemoryFit = { usable_bytes: number; device_bytes: number; headroom_bytes: number; status: 'fits' | 'tight' | 'too_large' };
export interface TrainingAdvice {
  model: { parameters: number; layers: number; hidden_size: number; name: string | null; built_version?: import('./model-names.ts').BuiltVersionName | null; shape_source?: 'config' | 'estimated';
    vocabulary?: number; kv_heads?: number; context?: number; model_type?: string };
  hardware: { backend: string; memory_bytes: number | null; name: string; basis: 'reported' | 'api_host' };
  dataset: { examples: number; mean_tokens: number; p95_tokens: number; max_tokens: number };
  goal: AdviceGoal; task: AdviceTask;
  plan: {
    method: AdviceMethod; precision: string; lora: { r: number; alpha: number; dropout: number; target_modules: string[] } | null;
    learning_rate: number; scheduler: string; warmup_steps: number; weight_decay: number; epochs: number;
    sequence_length: number; packing: boolean; micro_batch_size: number; gradient_accumulation_steps: number;
    effective_batch_size: number; gradient_checkpointing: boolean; optimizer: string; max_grad_norm: number; steps: number;
    devices?: number; strategy?: 'single' | 'ddp' | 'fsdp'; chunked_loss?: boolean;
  };
  memory: { total_bytes: number; trainable_parameters: number; parts: Record<'weights' | 'gradients' | 'optimizer' | 'activations' | 'overhead', number>; fit: MemoryFit | null };
  minutes: [number, number] | null;
  reasons: Record<string, string>;
  warnings: string[];
  sweep: { learning_rate: number[] };
  apply: { recipe_type: 'full_sft' | 'lora_adapter' | 'qlora_adapter'; total_steps: number | null; learning_rate: number;
    hyperparameters?: { training: import('./scale-training.ts').ScaleSettings } };
  runtime?: 'scale' | 'pinned';
}
export type AdviceHardware = { backend: string; memory_bytes: number; name: string; devices?: number };

// Getters so each lookup reads the active language.
export const METHOD_LABELS: Record<AdviceMethod, string> = {
  get full() { return t('advice.method.full'); }, get lora() { return t('train.method.lora'); }, get qlora() { return t('advice.method.qlora'); },
};
export const BACKEND_LABELS: Record<string, string> = { cuda: 'NVIDIA GPU', rocm: 'AMD GPU', mps: 'Apple GPU', xpu: 'Intel GPU', cpu: 'CPU' };
export const FIT_LABELS: Record<MemoryFit['status'], string> = {
  get fits() { return t('advice.fit.fits'); }, get tight() { return t('advice.fit.tight'); }, get too_large() { return t('advice.fit.tooLarge'); },
};

/** Pick the strongest connected worker as the target. Apple GPUs share system memory, so host memory counts for them. */
export function adviceHardware(workers: HardwareWorker[]): AdviceHardware | null {
  const options = workers.filter(worker => worker.connection_state === 'connected' && ['available', 'busy'].includes(worker.status)).map(worker => {
    const caps = worker.capabilities;
    const raw = (caps.gpu_backend || caps.accelerator || '').toLowerCase();
    const backend = ['cuda', 'rocm', 'mps', 'xpu'].find(name => raw.includes(name)) || (raw.includes('metal') || raw.includes('mlx') ? 'mps' : 'cpu');
    const memory = backend === 'mps' || backend === 'cpu' ? caps.memory_bytes : caps.gpu_memory_bytes;
    const devices = typeof caps.gpu_count === 'number' && caps.gpu_count > 1 ? caps.gpu_count : undefined;
    return typeof memory === 'number' && memory > 0 ? { backend, memory_bytes: memory, name: worker.name, ...(devices ? { devices } : {}) } : null;
  }).filter((value): value is AdviceHardware => !!value);
  const rank = (value: AdviceHardware) => (value.backend === 'cpu' ? 0 : 1) * 1e15 + value.memory_bytes;
  return options.sort((a, b) => rank(b) - rank(a))[0] ?? null;
}

export function formatParameters(count: number): string {
  if (count >= 1e9) return `${Number((count / 1e9).toFixed(1))}B`;
  if (count >= 1e6) return `${Math.round(count / 1e6)}M`;
  return `${Math.round(count / 1e3)}K`;
}

export function formatGiB(bytes: number): string {
  return `${(bytes / 1024 ** 3).toFixed(bytes < 10 * 1024 ** 3 ? 1 : 0)} GB`;
}

export function formatRate(value: number): string {
  const [mantissa, exponent] = value.toExponential().split('e');
  return `${Number(Number(mantissa).toFixed(2))}e${exponent.replace('+', '')}`;
}

export function formatMinutes(range: [number, number] | null): string {
  if (!range) return t('advice.time.addDataset');
  const one = (value: number) => value < 60 ? t('advice.time.minutes', { value: `${value}` }) : t('advice.time.hours', { value: `${Number((value / 60).toFixed(value < 600 ? 1 : 0))}` });
  return range[0] === range[1] ? t('advice.time.about', { time: one(range[0]) }) : t('advice.time.range', { from: one(range[0]), to: one(range[1]) });
}

/** Memory bars in a fixed order, as shares of the device's usable memory (or of the estimate when memory is unknown). */
export function memoryBars(advice: TrainingAdvice): Array<{ key: string; label: string; bytes: number; share: number }> {
  const labels = { weights: t('advice.memory.weights'), gradients: t('advice.memory.gradients'), optimizer: t('advice.memory.optimizer'), activations: t('advice.memory.activations'), overhead: t('advice.memory.runtime') };
  const scale = Math.max(advice.memory.fit?.usable_bytes ?? 0, advice.memory.total_bytes, 1);
  return (Object.keys(labels) as Array<keyof typeof labels>).map(key => ({ key, label: labels[key], bytes: advice.memory.parts[key], share: advice.memory.parts[key] / scale }));
}

/** What “Use these settings” changes in this workspace: the method, the step count and, where the runtime allows it, the learning rate. */
export function adviceChanges(advice: TrainingAdvice, current: { recipe: string; steps: number; learningRate: string; training?: string }, allowLearningRate: boolean) {
  const changes: Array<{ field: 'recipe' | 'steps' | 'learningRate' | 'training'; label: string; value: string }> = [];
  if (current.recipe !== advice.apply.recipe_type) changes.push({ field: 'recipe', label: t('train.details.method'), value: advice.apply.recipe_type });
  if (advice.apply.total_steps && advice.apply.total_steps !== current.steps) changes.push({ field: 'steps', label: t('train.summary.steps'), value: String(advice.apply.total_steps) });
  if (allowLearningRate && Number(current.learningRate) !== advice.apply.learning_rate) changes.push({ field: 'learningRate', label: t('train.form.learningRate'), value: String(advice.apply.learning_rate) });
  // The any-model runtime takes the whole plan: batches, sequence length, packing, precision and adapter shape.
  const training = advice.apply.hyperparameters?.training;
  if (training && current.training !== undefined && JSON.stringify(training) !== current.training) changes.push({ field: 'training', label: t('scale.title'), value: JSON.stringify(training) });
  return changes;
}
