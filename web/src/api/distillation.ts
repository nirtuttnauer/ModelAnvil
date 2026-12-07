/** Learning from a bigger teacher model while fine-tuning a small one (experimental). */
export type DistillationRole = 'teacher' | 'student' | null;
export interface DistillationModel { id: number; model_name: string; revision_no: number; capabilities?: { distillation?: DistillationRole } }
export interface DistillationSettings { teacher: string; temperature: string; alpha: string; recipe: string; mode: string }

export const DISTILLATION_RECIPES = ['full_sft', 'lora_adapter'];
export const TEMPERATURE_OPTIONS = [
  { value: '1', label: '1 · Sharp: copy the top answer' },
  { value: '2', label: '2 · Recommended' },
  { value: '4', label: '4 · Soft: learn the near-misses too' },
];
export const ALPHA_OPTIONS = [
  { value: '0.3', label: 'Mostly my examples' },
  { value: '0.5', label: 'Balanced' },
  { value: '0.8', label: 'Mostly the teacher' },
] as const;

export function distillationRole(model: DistillationModel | undefined): DistillationRole {
  return model?.capabilities?.distillation ?? null;
}

export function teacherModels<T extends DistillationModel>(models: T[]): T[] {
  return models.filter(model => distillationRole(model) === 'teacher');
}

/** Why the controls are unavailable, or null when the selected model can learn from a teacher. */
export function distillationBlocker(student: DistillationModel | undefined, teachers: DistillationModel[], recipe: string): string | null {
  if (distillationRole(student) !== 'student') return 'Choose the 135M model to train; the 1.7B model can then teach it.';
  if (!DISTILLATION_RECIPES.includes(recipe)) return 'Learning from a teacher works with full or LoRA fine-tuning.';
  if (!teachers.length) return 'Import SmolLM2 1.7B Instruct in Models to use it as a teacher.';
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
  return `Each step blends ${teacher}% matching the teacher's full answer distribution with ${100 - teacher}% learning your examples directly, at temperature ${Number(temperature)}.`;
}

/** Pins recorded on a run that learned from a teacher. */
export function runDistillation(runtime: unknown): { temperature: number; alpha: number; teacher: string } | null {
  const pins = (runtime as { pins?: { distillation?: { temperature: number; alpha: number; teacher_source?: { repo_id?: string } } } } | null)?.pins;
  const value = pins?.distillation;
  if (!value) return null;
  return { temperature: value.temperature, alpha: value.alpha, teacher: value.teacher_source?.repo_id?.split('/').pop() || 'Teacher model' };
}
