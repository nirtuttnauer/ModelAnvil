/** Temperature for an untemplated base model when the person has not chosen one. Greedy decoding repeats itself here. */
export const DEFAULT_COMPLETION_TEMPERATURE = 0.7;

/** A model without a chat template continues text instead of following chat turns. Vision processors and external providers format their own input. */
export function isBaseCompletionModel(model: { chat_template?: string; format?: string } | undefined): boolean {
  return !!model && model.format !== 'external' && model.format !== 'vision' && !model.chat_template?.trim();
}

/** Greedy decoding is required for references and vision; untemplated base models start with sampling instead. */
export function defaultTemperature(model: { chat_template?: string; format?: string } | undefined): number {
  if (model?.format === 'cpu-reference' || model?.format === 'vision') return 0;
  return isBaseCompletionModel(model) ? DEFAULT_COMPLETION_TEMPERATURE : 0;
}

/** Starter passages for a base completion model, which continues text instead of answering questions. */
export function completionSuggestions(model: { chat_template?: string; format?: string } | undefined): string[] {
  return isBaseCompletionModel(model) ? ['Once upon a time', '## Design principles\n', 'The button component '] : [];
}

/** What the empty Playground offers: continuations for base models, short tasks for chat models. */
export function promptSuggestions(model: { chat_template?: string; format?: string } | undefined): string[] {
  if (!model) return [];
  return isBaseCompletionModel(model) ? completionSuggestions(model)
    : ['Explain fine-tuning to a new teammate in two sentences.', 'Write a friendly one-line welcome message for our app.', 'Give me three names for a coffee shop run by robots.'];
}

export function modelDisplayName(name: string): string {
  const managed = /^Managed (SmolLM2-(?:135M|1\.7B)-Instruct) · [a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}$/.exec(name);
  if (managed) return managed[1].replace('-Instruct', ' Instruct');
  const guided = /^smollm2-gpu-sft-([a-f0-9]{8})-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}$/.exec(name);
  return guided ? `SmolLM2 fine-tune · ${guided[1]}` : name;
}

export function referenceInputError(model: { format: string; tokenizer_kind?: string; context_limit?: number } | undefined, messages: { role: string; content: string }[], maxTokens: number, temperature: number, format: string): string | null {
  if (model?.format === 'vision') {
    if (messages.length !== 1 || messages[0].role !== 'user' || messages[0].content.length > 512) return 'Ask one visual question up to 512 characters without a system prompt.';
    if (temperature !== 0 || format !== 'model' || !Number.isInteger(maxTokens) || maxTokens < 1 || maxTokens > 16) return 'Vision chat uses the native processor, greedy decoding and 1–16 output tokens.';
  }
  if (model?.format !== 'cpu-reference') return null;
  if (messages.length !== 1 || messages[0].role !== 'user') return 'This CPU reference accepts one user prompt. Start a new conversation without a system prompt.';
  if (temperature !== 0 || format === 'chatml' || !Number.isInteger(maxTokens) || maxTokens < 1 || maxTokens > 32) return 'CPU references support greedy decoding, plain text and 1–32 output tokens.';
  if (!model.tokenizer_kind || !model.context_limit) return null;
  const inputTokens = (model.tokenizer_kind === 'byte-v1' ? new TextEncoder().encode(messages[0].content).length : [...messages[0].content].length) + 2;
  return inputTokens + maxTokens > model.context_limit ? `Prompt uses ${inputTokens} tokens; reserve ${maxTokens} output tokens within the ${model.context_limit}-token context.` : null;
}

/** The device and prompt format a model accepts by default. External providers run only on their own device with native formatting. */
export function modelDefaults(model: { format: string; devices?: string[]; chat_template?: string } | undefined): { device: string; promptFormat: 'model' | 'plain' } {
  if (model?.format === 'external') return { device: 'external', promptFormat: 'model' };
  const devices = model?.devices?.length ? model.devices : ['cpu'];
  // GGUF runs on the Apple GPU when the engine has Metal: prompts read 5-7x faster than on the CPU.
  const gpu = model?.format === 'gguf' && devices.includes('mps:0') ? 'mps:0' : undefined;
  const device = model?.format === 'mlx' ? 'mlx:0' : gpu ?? (devices.includes('cpu') ? 'cpu' : devices[0]);
  return { device, promptFormat: model?.chat_template?.trim() ? 'model' : 'plain' };
}

/** One compact line under the composer naming the active model and what it is. */
export function composerModelSummary(model: { name?: string; chat_template?: string; format?: string } | undefined, device: string | undefined): string | null {
  if (!model?.name) return null;
  const kind = isBaseCompletionModel(model) ? 'base completion' : 'chat';
  return [model.name, kind, device].filter(Boolean).join(' · ');
}
