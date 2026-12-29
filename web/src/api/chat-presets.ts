import { t } from '../i18n/index.ts';

export interface PresetSettings { system_prompt: string; temperature: number; max_tokens: number; seed: number; prompt_format: string }
export interface ChatPreset extends PresetSettings { preset_id: string; name: string; description: string }

export const STARTER_PRESETS: (PresetSettings & { name: string; description: string })[] = [
  { name: 'Precise', description: 'Greedy decoding for repeatable answers', system_prompt: '', temperature: 0, max_tokens: 128, seed: 42, prompt_format: 'model' },
  { name: 'Creative', description: 'Higher temperature for varied ideas', system_prompt: '', temperature: 0.9, max_tokens: 256, seed: 42, prompt_format: 'model' },
];

export function matchesPreset(preset: PresetSettings, current: PresetSettings): boolean {
  return preset.system_prompt === current.system_prompt && Math.abs(preset.temperature - current.temperature) < 1e-9
    && preset.max_tokens === current.max_tokens && preset.seed === current.seed && preset.prompt_format === current.prompt_format;
}

/** Fit a preset to the selected model's limits so applying it never produces an invalid request. */
export function fitPreset(preset: PresetSettings, model: { format?: string; max_tokens?: number } | undefined): PresetSettings {
  const limit = model?.max_tokens || 256;
  const fitted = { ...preset, max_tokens: Math.max(1, Math.min(preset.max_tokens, limit)) };
  if (model?.format === 'cpu-reference') return { ...fitted, temperature: 0, prompt_format: fitted.prompt_format === 'chatml' ? 'plain' : fitted.prompt_format };
  return fitted;
}

export function presetSummary(preset: PresetSettings): string {
  const parts = [t('play.set.temperatureValue', { value: preset.temperature }), t('play.tokens', { count: preset.max_tokens })];
  if (preset.system_prompt.trim()) parts.unshift(t('play.set.system'));
  return parts.join(' · ');
}
