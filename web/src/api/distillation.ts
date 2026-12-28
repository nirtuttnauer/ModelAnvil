import type { BuiltVersionName } from './model-names.ts';
/** Learning from a bigger teacher model while fine-tuning a small one (experimental). */
import { t } from '../i18n/index.ts';
export type DistillationRole = 'teacher' | 'student' | null;
export interface DistillationModel { id: number; model_name: string; built_version?: BuiltVersionName | null; revision_no: number; capabilities?: { distillation?: DistillationRole } }
export interface DistillationSettings { teacher: string; temperature: string; alpha: string; recipe: string; mode: string }

export const DISTILLATION_RECIPES = ['full_sft', 'lora_adapter'];
export const temperatureOptions = () => [
  { value: '1', label: `1 · ${t('distill.temp.sharp')}` },
  { value: '2', label: `2 · ${t('distill.temp.recommended')}` },
  { value: '4', label: `4 · ${t('distill.temp.soft')}` },
];
export const ALPHA_VALUES = ['0.3', '0.5', '0.8'] as const;
export type Alpha = typeof ALPHA_VALUES[number];
export const alphaOptions = (): { value: Alpha; label: string }[] => [
  { value: '0.3', label: t('distill.alpha.mine') },
  { value: '0.5', label: t('distill.alpha.balanced') },
  { value: '0.8', label: t('distill.alpha.teacher') },
];

export function distillationRole(model: DistillationModel | undefined): DistillationRole {
  return model?.capabilities?.distillation ?? null;
}

export function teacherModels<T extends DistillationModel>(models: T[]): T[] {
  return models.filter(model => distillationRole(model) === 'teacher');
}

/** Why the controls are unavailable, or null when the selected model can learn from a teacher. */
export function distillationBlocker(student: DistillationModel | undefined, teachers: DistillationModel[], recipe: string): string | null {
  if (distillationRole(student) !== 'student') return t('distill.blocker.student');
  if (!DISTILLATION_RECIPES.includes(recipe)) return t('distill.blocker.recipe');
  if (!teachers.length) return t('distill.blocker.teacher');
  return null;
}

/** The hyperparameters entry sent with the run, or null when distillation is off. */
export function distillationHyperparameters(settings: DistillationSettings): { distillation: { teacher_model_version: number; temperature: number; alpha: number } } | null {
  if (settings.mode !== 'worker' || !settings.teacher || !DISTILLATION_RECIPES.includes(settings.recipe)) return null;
  return { distillation: { teacher_model_version: Number(settings.teacher), temperature: Number(settings.temperature || 2), alpha: Number(settings.alpha || 0.5) } };
}

/** Plain-language summary of what each step will do. */
export function distillationSummary(temperature: string, alpha: string): string {
  const teacher = Math.round(Number(alpha) * 100);
  return t('distill.summary', { teacher: `${teacher}`, examples: `${100 - teacher}`, temperature: `${Number(temperature)}` });
}

/** Pins recorded on a run that learned from a teacher. */
export function runDistillation(runtime: unknown): { temperature: number; alpha: number; teacher: string } | null {
  const pins = (runtime as { pins?: { distillation?: { temperature: number; alpha: number; teacher_source?: { repo_id?: string } } } } | null)?.pins;
  const value = pins?.distillation;
  if (!value) return null;
  return { temperature: value.temperature, alpha: value.alpha, teacher: value.teacher_source?.repo_id?.split('/').pop() || t('distill.teacherModel') };
}
