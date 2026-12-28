import { runHash } from './runs.ts';
import { buildHash, isActive, type BuildSummary } from './model-builds.ts';
import { BUILD_MODEL_HASH } from './model-spec.ts';
import { t } from '../i18n/index.ts';

export interface ImprovementTraining {
  run_id: string; status: string; created_at?: string; output_model_version?: number | null;
  base_model_version?: number | null;
  guided_evaluation?: { eligible: boolean; reason: string };
}
export interface ImprovementEvaluation {
  run_id: string; status: string; created_at?: string; candidate_model_version: number;
  baseline_model_version?: number | null; job?: string | null;
  improvement_decision?: { outcome: 'accept' | 'reject' } | null;
}

export interface OverviewEvaluation extends ImprovementEvaluation {
  execution_evidence?: { level: string; source: string };
  metrics: { key: string; value: number; sample_count: number; slice_name: string }[];
}

export function evaluationHash(trainingRun: string): string {
  return `#evaluation?training_run=${encodeURIComponent(trainingRun)}`;
}

export function evaluationSelection(hash: string): { trainingRun: string; evaluationRun: string; suiteVersion: string } {
  const query = new URLSearchParams(hash.split('?')[1]);
  const identifier = (key: string) => {
    const value = query.get(key) || '';
    return /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i.test(value) ? value : '';
  };
  return { trainingRun: identifier('training_run'), evaluationRun: identifier('run'), suiteVersion: identifier('suite_version') };
}

export interface ExperimentAction { title: string; description: string; label: string; href: string; stage: string; /** Set when the step is about a build. */ build?: string }
const newest = <T extends { created_at?: string }>(items: T[]) => [...items].sort((a, b) =>
  (Date.parse(b.created_at || '') || 0) - (Date.parse(a.created_at || '') || 0));

type BuildRecord = Pick<BuildSummary, 'build_id' | 'name' | 'status' | 'created_at' | 'training_run'>;

/** A build checks and compares by itself, so its next step is on its own page and never an Advanced one. */
export function nextBuildAction(build: BuildRecord): ExperimentAction {
  const state = build.status === 'waiting' ? 'waiting' : isActive(build.status) ? 'running' : build.status === 'completed' ? 'done' : 'failed';
  return { title: t(`home.build.${state}.title`, { name: build.name }), description: t(`home.build.${state}.description`), label: t(`home.build.${state}.label`),
    href: buildHash(build.build_id), stage: { waiting: 'Prepare', running: 'Train', failed: 'Train', done: 'Decide' }[state], build: build.build_id };
}

/** Resume the latest experiment using persisted records, never training loss. */
export function nextExperimentAction(training: ImprovementTraining[], evaluations: ImprovementEvaluation[], builds: BuildRecord[] = []): ExperimentAction {
  const made = new Set(builds.map(item => item.training_run).filter(Boolean));
  const run = newest(training.filter(item => !made.has(item.run_id)))[0];
  const build = newest(builds.filter(item => item.status !== 'cancelled'))[0];
  if (build && (!run || Date.parse(build.created_at) >= (Date.parse(run.created_at || '') || 0))) return nextBuildAction(build);
  if (!run) return { title: t('next.first.title'), description: t('next.first.description'), label: t('next.first.label'), href: BUILD_MODEL_HASH, stage: 'Prepare' };
  if (['pending', 'running'].includes(run.status)) return { title: t('next.running.title'), description: t('next.running.description'), label: t('next.running.label'), href: runHash('training', run.run_id, '#overview'), stage: 'Train' };
  if (['failed', 'cancelled'].includes(run.status)) return { title: t('next.interrupted.title'), description: t('next.interrupted.description'), label: t('next.interrupted.label'), href: runHash('training', run.run_id, '#overview'), stage: 'Train' };
  if (run.status !== 'completed' || !run.output_model_version || !run.base_model_version) return { title: t('next.continue.title'), description: t('next.continue.description'), label: t('next.continue.label'), href: runHash('training', run.run_id, '#overview'), stage: 'Train' };
  const evaluation = newest(evaluations.filter(item => item.candidate_model_version === run.output_model_version && item.baseline_model_version === run.base_model_version))[0];
  if (!evaluation) return run.guided_evaluation?.eligible !== true
    ? { title: t('next.support.title'), description: run.guided_evaluation?.reason || t('next.support.description'), label: t('next.support.label'), href: '#evaluation', stage: 'Compare' }
    : { title: t('next.compare.title'), description: t('next.compare.description'), label: t('next.compare.label'), href: evaluationHash(run.run_id), stage: 'Compare' };
  const href = `#evaluation?run=${encodeURIComponent(evaluation.run_id)}`;
  if (evaluation.improvement_decision?.outcome === 'accept') return { title: t('next.accepted.title'), description: t('next.accepted.description'), label: t('next.accepted.label'), href, stage: 'Export' };
  if (evaluation.improvement_decision?.outcome === 'reject') return { title: t('next.rejected.title'), description: t('next.rejected.description'), label: t('next.rejected.label'), href, stage: 'Improve' };
  if (evaluation.status === 'completed') return { title: t('next.decide.title'), description: t('next.decide.description'), label: t('next.decide.label'), href, stage: 'Decide' };
  if (evaluation.job && ['pending', 'running'].includes(evaluation.status)) return { title: t('next.comparing.title'), description: t('next.comparing.description'), label: t('next.comparing.label'), href: runHash('evaluation', evaluation.run_id, '#overview'), stage: 'Compare' };
  return { title: t('next.other.title'), description: t('next.other.description'), label: t('next.other.label'), href, stage: 'Compare' };
}
