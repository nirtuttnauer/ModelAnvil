import type { LocalModel } from './inference.ts';
import { t } from '../i18n/index.ts';

/** First-run milestones, kept on this device only. Times are epoch milliseconds. */
export interface FirstRunRecord {
  startedAt: number;
  computerAt?: number;
  modelAt?: number;
  replyAt?: number;
  fineTuneAt?: number;
  dismissed?: boolean;
}

export type FirstRunStep = 'computer' | 'model' | 'chat' | 'tune';
export const FIRST_RUN_STEPS: readonly FirstRunStep[] = ['computer', 'model', 'chat', 'tune'];
type Milestone = 'computerAt' | 'modelAt' | 'replyAt' | 'fineTuneAt';

export function firstRunKey(project: string | null): string {
  return `modelanvil_first_run_${project || 'workspace'}`;
}

export function readFirstRun(raw: string | null, now: number): FirstRunRecord {
  try {
    const value = raw ? JSON.parse(raw) : null;
    if (value && typeof value === 'object' && Number.isFinite(value.startedAt) && value.startedAt > 0) {
      const record: FirstRunRecord = { startedAt: value.startedAt };
      for (const key of ['computerAt', 'modelAt', 'replyAt', 'fineTuneAt'] as const) {
        if (Number.isFinite(value[key]) && value[key] >= value.startedAt) record[key] = value[key];
      }
      if (value.dismissed === true) record.dismissed = true;
      return record;
    }
  } catch { /* A damaged record restarts the clock rather than blocking setup. */ }
  return { startedAt: now };
}

/** The first time a milestone is reached wins; later visits never move it. */
export function markFirstRun(record: FirstRunRecord, milestone: Milestone, now: number): FirstRunRecord {
  return record[milestone] ? record : { ...record, [milestone]: Math.max(now, record.startedAt) };
}

/** Chat-ready models: eligible for text chat on at least one device. */
export function chatModels(models: LocalModel[]): LocalModel[] {
  return models.filter(model => !model.deployment && (model.devices?.length ?? 0) > 0 && (model.modalities ?? ['text']).includes('text'));
}

/** The step to show open: the first one whose prerequisite is missing. Fine-tuning is optional. */
export function currentStep(state: { computerReady: boolean; hasModel: boolean; replied: boolean }): FirstRunStep {
  if (!state.computerReady && !state.hasModel) return 'computer';
  if (!state.hasModel) return 'model';
  if (!state.replied) return 'chat';
  return 'tune';
}

export function stepIndex(step: FirstRunStep): number {
  return FIRST_RUN_STEPS.indexOf(step);
}

/** "48 s", "2 min 41 s", "1 h 5 min", with no-break spaces so a number never wraps away from its unit. */
export function formatDuration(milliseconds: number): string {
  const seconds = Math.max(0, Math.round(milliseconds / 1000));
  const s = t('start.unit.s'), min = t('start.unit.min'), h = t('start.unit.h');
  if (seconds < 60) return `${seconds}\u00a0${s}`;
  const minutes = Math.floor(seconds / 60);
  if (minutes < 60) return seconds % 60 ? `${minutes}\u00a0${min}\u00a0${seconds % 60}\u00a0${s}` : `${minutes}\u00a0${min}`;
  const hours = Math.floor(minutes / 60);
  return minutes % 60 ? `${hours}\u00a0${h}\u00a0${minutes % 60}\u00a0${min}` : `${hours}\u00a0${h}`;
}

/** A running clock for the header: "0:42", "12:05", "1:02:09". */
export function formatClock(milliseconds: number): string {
  const total = Math.max(0, Math.floor(milliseconds / 1000));
  const h = Math.floor(total / 3600), m = Math.floor(total / 60) % 60, s = total % 60;
  const pad = (n: number) => String(n).padStart(2, '0');
  return h ? `${h}:${pad(m)}:${pad(s)}` : `${m}:${pad(s)}`;
}

export function deviceLabel(device: string | null | undefined): string {
  if (!device) return t('start.notDetected');
  const kind = device.split(':')[0];
  if (kind === 'cuda') return 'NVIDIA GPU';
  if (kind === 'mps') return 'Apple Silicon GPU';
  if (kind === 'mlx') return 'Apple Silicon GPU (MLX)';
  if (kind === 'rocm' || kind === 'hip') return 'AMD GPU';
  if (kind === 'xpu') return 'Intel GPU';
  if (kind === 'cpu') return t('start.cpuOnly');
  return device;
}

export function memoryLabel(bytes: number | null | undefined): string {
  if (!bytes || !Number.isFinite(bytes) || bytes <= 0) return t('common.notReported');
  const gib = bytes / 1024 ** 3;
  return `${gib >= 10 ? Math.round(gib) : gib.toFixed(1)} GB`;
}

export function parameterLabel(parameters: number): string {
  if (parameters >= 1e9) return t('start.paramsB', { n: (parameters / 1e9).toFixed(parameters % 1e9 ? 1 : 0) });
  return t('start.paramsM', { n: String(Math.round(parameters / 1e6)) });
}

/** Short prompts that a small instruction model answers well. */
export const STARTER_PROMPTS: readonly string[] = [
  'Explain fine-tuning to a new teammate in two sentences.',
  'Write a friendly one-line welcome message for our app.',
  'Give me three names for a coffee shop run by robots.',
];

/** Prefer a device that has passed a load test, then a GPU, then the first listed. */
export function preferredDevice(model: LocalModel): string {
  const devices = model.devices ?? ['cpu'];
  const tested = model.load_tested_devices ?? [];
  return devices.find(d => tested.includes(d) && d !== 'cpu') ?? devices.find(d => tested.includes(d))
    ?? devices.find(d => d !== 'cpu') ?? devices[0] ?? 'cpu';
}

/** True once the guide reached a first reply or was hidden; the shell and Overview stop offering it then. */
export function firstRunFinished(project: string | null, storage: Pick<Storage, 'getItem'> = localStorage): boolean {
  try {
    const record = readFirstRun(storage.getItem(firstRunKey(project)), Date.now());
    return Boolean(record.replyAt || record.dismissed);
  } catch { return false; }
}

/** Retires the guide once the project shows its first reply or a finished training run elsewhere. Returns true when it changed. */
export function retireFirstRun(project: string | null, storage: Pick<Storage, 'getItem' | 'setItem'> = localStorage): boolean {
  try {
    const key = firstRunKey(project);
    const record = readFirstRun(storage.getItem(key), Date.now());
    if (record.replyAt || record.dismissed) return false;
    storage.setItem(key, JSON.stringify({ ...record, dismissed: true }));
    if (typeof window !== 'undefined') window.dispatchEvent(new Event('modelanvil:first-run'));
    return true;
  } catch { return false; }
}

/** How far the first-run journey has come, for the hero's progress line. */
export function firstRunProgress(state: { computerReady: boolean; hasModel: boolean; replied: boolean; tuned: boolean }): { completed: number; total: number; percent: number } {
  const completed = [state.computerReady, state.hasModel, state.replied, state.tuned].filter(Boolean).length;
  const total = FIRST_RUN_STEPS.length;
  return { completed, total, percent: Math.round((100 * completed) / total) };
}
