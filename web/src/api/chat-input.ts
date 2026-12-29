import { t } from '../i18n/index.ts';

export function modelDisplayName(name: string): string {
  const managed = /^Managed (SmolLM2-(?:135M|1\.7B)-Instruct) · [a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}$/.exec(name);
  if (managed) return managed[1].replace('-Instruct', ' Instruct');
  const guided = /^smollm2-gpu-sft-([a-f0-9]{8})-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}$/.exec(name);
  return guided ? `SmolLM2 fine-tune · ${guided[1]}` : name;
}

export function referenceInputError(model: { format: string; tokenizer_kind?: string; context_limit?: number } | undefined, messages: { role: string; content: string }[], maxTokens: number, temperature: number, format: string): string | null {
  if (model?.format === 'vision') {
    if (messages.length !== 1 || messages[0].role !== 'user' || messages[0].content.length > 512) return t('play.limit.vision');
    if (temperature !== 0 || format !== 'model' || !Number.isInteger(maxTokens) || maxTokens < 1 || maxTokens > 16) return t('play.limit.visionSettings');
  }
  if (model?.format !== 'cpu-reference') return null;
  if (messages.length !== 1 || messages[0].role !== 'user') return t('play.limit.reference');
  if (temperature !== 0 || format === 'chatml' || !Number.isInteger(maxTokens) || maxTokens < 1 || maxTokens > 32) return t('play.limit.referenceSettings');
  if (!model.tokenizer_kind || !model.context_limit) return null;
  const inputTokens = (model.tokenizer_kind === 'byte-v1' ? new TextEncoder().encode(messages[0].content).length : [...messages[0].content].length) + 2;
  return inputTokens + maxTokens > model.context_limit ? t('play.limit.context', { input: inputTokens, output: maxTokens, limit: model.context_limit }) : null;
}

/** The device and prompt format a model accepts by default. External providers run only on their own device with native formatting. */
export function modelDefaults(model: { format: string; devices?: string[]; chat_template?: string } | undefined): { device: string; promptFormat: 'model' | 'plain' } {
  if (model?.format === 'external') return { device: 'external', promptFormat: 'model' };
  const devices = model?.devices?.length ? model.devices : ['cpu'];
  // GGUF runs on the Apple GPU when the engine has Metal: prompts read 5-7x faster than on the CPU.
  const gpu = model?.format === 'gguf' && devices.includes('mps:0') ? 'mps:0' : undefined;
  const device = model?.format === 'mlx' ? 'mlx:0' : gpu ?? (devices.includes('cpu') ? 'cpu' : devices[0]);
  return { device, promptFormat: model?.chat_template ? 'model' : 'plain' };
}
