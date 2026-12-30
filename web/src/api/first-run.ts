import type { LocalModel } from './inference.ts';
import type { DesktopRuntime } from './guided-training.ts';
import type { BuildDetail, BuildStatus, BuildSummary } from './model-builds.ts';
import { t } from '../i18n/index.ts';

/** The guide's steps, in order. It ends when a build has started. */
export type GuideStep = 'computer' | 'model' | 'start' | 'build';
export const GUIDE_STEPS: readonly GuideStep[] = ['computer', 'model', 'start', 'build'];
/** Where someone is on the way to a first model. Each state has one main action (docs/engineering/frontend-workspace.md). */
export type GuideState = 'no_runtime' | 'no_model' | 'no_build' | 'waiting' | 'running' | 'stopped' | 'finished';
const STEP_OF: Record<GuideState, GuideStep> = { no_runtime: 'computer', no_model: 'model', no_build: 'start', waiting: 'build', running: 'build', stopped: 'build', finished: 'build' };

/** The build the guide is about: one that needs a person, then one still going, then the one that ended last. */
export function guideBuild<B extends Pick<BuildSummary, 'status' | 'created_at'>>(builds: B[]): B | null {
  const rank: Partial<Record<BuildStatus, number>> = { waiting: 0, running: 1, queued: 2 };
  return builds.filter(build => build.status !== 'cancelled')
    .sort((a, b) => (rank[a.status] ?? 3) - (rank[b.status] ?? 3) || Date.parse(b.created_at) - Date.parse(a.created_at))[0] ?? null;
}

/**
 * Read from the server's own records, so a refresh, a restart or another browser shows the same step.
 * With `again`, someone asked for a new model, so the start is open whatever was built before.
 */
export function guideState(found: { computerReady: boolean; canWrite: boolean; builds: Pick<BuildSummary, 'status' | 'created_at'>[]; again?: boolean }): { step: GuideStep; state: GuideState } {
  const at = (state: GuideState) => ({ step: STEP_OF[state], state });
  if (found.again) return at('no_build');
  const build = guideBuild(found.builds);
  if (build) return at(build.status === 'waiting' ? 'waiting' : build.status === 'failed' ? 'stopped' : build.status === 'completed' ? 'finished' : 'running');
  if (!found.computerReady) return at('no_runtime');
  return at(found.canWrite ? 'no_build' : 'no_model');
}

/** When a build started now should have its result, or null when the plan gave no times or that moment has passed. */
export function resultReadyAt(build: Pick<BuildDetail, 'created_at' | 'plan'>, now = Date.now()): number | null {
  const writing = build.plan?.writing?.minutes[1] ?? 0, training = build.plan?.advice?.minutes[1];
  if (!training) return null;
  const at = Date.parse(build.created_at) + (writing + training) * 60_000;
  return Number.isFinite(at) && at > now ? at : null;
}

/** The one thing kept on this device: that this person hid the guide on Home. */
const dismissKey = (project: string | null) => `modelanvil_first_run_${project || 'workspace'}`;
export function guideDismissed(project: string | null, storage: Pick<Storage, 'getItem'> = localStorage): boolean {
  try { return JSON.parse(storage.getItem(dismissKey(project)) ?? 'null')?.dismissed === true; } catch { return false; }
}
export function dismissGuide(project: string | null, dismissed: boolean, storage: Pick<Storage, 'setItem' | 'removeItem'> = localStorage): void {
  try { if (dismissed) storage.setItem(dismissKey(project), JSON.stringify({ dismissed: true })); else storage.removeItem(dismissKey(project)); } catch { /* storage full or blocked */ }
}

/** Chat-ready models: eligible for text chat on at least one device. */
export function chatModels(models: LocalModel[]): LocalModel[] {
  return models.filter(model => !model.deployment && (model.devices?.length ?? 0) > 0 && (model.modalities ?? ['text']).includes('text'));
}

/**
 * Whether a model can write examples or suggest labels: a chat model on this computer, or a connected one.
 * A model that was built or trained here learned one narrow job, such as sorting tickets, so it does not count.
 */
export function canWrite(model: LocalModel): boolean {
  return model.owned_by === 'external-provider' || (!model.made_here && !model.built_version && !model.training_run_id && chatModels([model]).length > 0);
}
export function hasWriter(models: LocalModel[]): boolean { return models.some(canWrite); }

export const stepIndex = (step: GuideStep) => GUIDE_STEPS.indexOf(step);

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

/** Whether the desktop app may offer its training install here: only where a complete build is recorded, or a tester turned it on. */
export function offersTraining(runtime: DesktopRuntime | undefined): runtime is DesktopRuntime {
  return runtime?.support === 'ready' && runtime.state !== 'installed';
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
