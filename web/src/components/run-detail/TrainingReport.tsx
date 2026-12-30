import { shownModel, shownRevision } from '../../api/model-names';
import { Cpu, Database, Layers, Package, SlidersHorizontal, ChevronRight, AlertTriangle, CheckCircle2, Hourglass, MessageSquare, Rocket, RotateCcw, Scissors, TrendingDown, TrendingUp, ClipboardCheck, XCircle, ArrowRight, type LucideIcon } from 'lucide-react';
import { Card, LinkButton, Section, Stat, StatRow } from '../ui';
import { LineChart } from '../shared/Charts';
import { formatDuration } from '../../api/first-run';
import { resourceHash } from '../../api/resource-routes';
import { retrainHash } from '../../api/retrain';
import type { MessageKey } from '../../i18n';
import { getLocale, t } from '../../i18n';
import type { RunDetail, TrainingReport as Report, TrainingVerdict } from '../../api/run-detail';
import { VERDICT_TONE, loss, lossSeries, percent, rate } from './training-report-data';
import { EvaluationVerdict } from '../evaluation/EvaluationVerdict';
import { summarizeEvaluation } from '../evaluation/evaluation-summary';
import './training-report.css';
import { madeName } from '../../api/made-names';

const FIXABLE: TrainingVerdict[] = ['still_improving', 'overfitting', 'barely_learned', 'diverged'];

const ICON: Record<TrainingVerdict, LucideIcon> = {
  healthy: CheckCircle2, stopped_early: Scissors, still_improving: TrendingDown, overfitting: TrendingUp, barely_learned: AlertTriangle,
  diverged: AlertTriangle, failed: XCircle, in_progress: Hourglass, not_enough_data: Hourglass,
};

function RecipeRow({ icon: Icon, label, value, detail, href }: { icon: LucideIcon; label: string; value: string; detail?: string; href?: string }) {
  const body = <><span className="training-recipe-icon" aria-hidden="true"><Icon size={16} /></span>
    <span className="training-recipe-text"><span className="training-recipe-label">{label}</span><span className="training-recipe-value">{value}</span>{detail && <span className="training-recipe-detail">{detail}</span>}</span>
    {href && <ChevronRight className="training-recipe-go" size={16} aria-hidden="true" />}</>;
  return <li>{href ? <a className="training-recipe-row" href={href}>{body}</a> : <div className="training-recipe-row">{body}</div>}</li>;
}

/** The top of a training run's page: the verdict, the numbers behind it, the recipe and what to do next. */
export function TrainingReport({ detail, report }: { detail: RunDetail; report: Report }) {
  const tone = VERDICT_TONE[report.verdict] ?? 'neutral';
  const Icon = ICON[report.verdict] ?? Hourglass;
  const recipe = report.recipe;
  const values = { step: report.best_step ?? '—', rise: percent(report.overfit_rise) };
  const series = lossSeries(detail.metrics.rows);
  const finished = !['in_progress', 'failed'].includes(report.verdict);
  const output = report.output_model;
  const method = t(`report.method.${recipe.method}` as MessageKey) || recipe.method;
  const fixable = FIXABLE.includes(report.verdict) && !!recipe.dataset;
  const retrain = recipe.dataset ? <LinkButton variant={fixable || !output ? 'primary' : 'quiet'} href={retrainHash(detail.id)}><RotateCcw size={16} aria-hidden="true" />{t(fixable ? 'report.trainAgainFix' : 'report.trainAgain')}</LinkButton> : null;
  const showMarker = report.best_step !== null && series.validation.length > 1 && finished;

  return <Section title={t('report.title')} className="training-report" aria-live="polite">
    <Card as="div" padded className="training-verdict" data-verdict-tone={tone}>
      <span className="training-verdict-icon" aria-hidden="true"><Icon size={22} /></span>
      <div className="training-verdict-body">
        <h3>{t(`report.verdict.${report.verdict}` as MessageKey, values)}</h3>
        <p>{t(`report.verdict.${report.verdict}.body` as MessageKey, values)}</p>
        {finished && <p className="muted">{t('report.aboutTraining')}</p>}
        {(retrain || output) && <nav className="training-report-next" aria-label={t('report.next')}>
          {fixable && retrain}
          {output && <LinkButton variant={fixable ? 'secondary' : 'primary'} href={`#chat?model_version=${encodeURIComponent(output.id)}&compare_base=1`}><MessageSquare size={16} aria-hidden="true" />{t('report.tryIt')}</LinkButton>}
          {output && <LinkButton href={`#evaluation?training_run=${encodeURIComponent(detail.id)}`}><ClipboardCheck size={16} aria-hidden="true" />{t('report.evaluate')}</LinkButton>}
          {output && <LinkButton href={`#training?tab=current-run&run=${encodeURIComponent(detail.id)}`}><Rocket size={16} aria-hidden="true" />{t('report.deploy')}</LinkButton>}
          {!fixable && retrain}
        </nav>}
      </div>
    </Card>

    <StatRow className="training-report-stats">
      <Stat label={t('report.validationLoss')} value={report.best_validation_loss === null ? t('report.noValidation') : loss(report.best_validation_loss)}
        hint={report.validation_improvement !== null && report.validation_improvement > 0 ? t('report.validationBetter', { percent: percent(report.validation_improvement) }) : undefined}
        tone={report.verdict === 'overfitting' ? 'caution' : undefined} />
      <Stat label={t('report.trainingLoss')} value={loss(report.training_loss_end)}
        hint={report.training_loss_start !== null && report.training_improvement !== null && report.training_improvement > 0 ? t('report.trainingFrom', { start: loss(report.training_loss_start), percent: percent(report.training_improvement) }) : undefined} />
      <Stat label={t('report.bestCheckpoint')} value={report.best_step === null ? t('common.notReported') : t('report.step', { step: report.best_step })}
        hint={t('report.ofSteps', { total: recipe.steps })} />
      <Stat label={t('report.time')} value={report.duration_seconds === null ? t('common.notReported') : formatDuration(report.duration_seconds * 1000)}
        hint={report.tokens_per_second === null ? undefined : t('report.speed', { speed: Math.round(report.tokens_per_second).toLocaleString(getLocale()) })} />
    </StatRow>

    {output && <TrainingHelped report={report} detailId={detail.id} />}

    <div className="training-report-grid">
      <Card as="div" padded className="training-report-curve">
        <h3>{t('report.curve')}</h3>
        <p className="muted">{t('report.curveHint')}</p>
        <LineChart series={[
          { name: t('train.gpu.trainingLoss'), points: series.training },
          { name: t('train.gpu.validationLoss'), points: series.validation },
        ].filter(item => item.points.length)} yLabel={t('train.current.loss')} xLabel={t('run.step')}
          marker={showMarker ? { x: report.best_step as number, label: t('report.bestMarker', { step: report.best_step as number }) } : undefined} />
      </Card>

      <div className="training-report-side">
        <Card as="div" padded>
          <h3>{t('report.recipe')}</h3>
          <ul className="training-recipe">
            <RecipeRow icon={Cpu} label={t('report.baseModel')} href={recipe.base_model ? resourceHash('model-version', recipe.base_model.id) : undefined}
              value={recipe.base_model ? shownModel(recipe.base_model) : (recipe.source_repo ?? t('common.notReported'))} detail={recipe.base_model && !recipe.base_model.built_version ? `v${recipe.base_model.version}` : undefined} />
            <RecipeRow icon={Database} label={t('report.data')} href={recipe.dataset ? resourceHash('dataset-revision', recipe.dataset.id) : undefined}
              value={recipe.dataset ? madeName(recipe.dataset.name) : t('common.notReported')}
              detail={recipe.dataset ? [t('report.revisionNumber', { revision: recipe.dataset.revision }), recipe.examples.train !== null ? t('report.split', { train: recipe.examples.train, validation: recipe.examples.validation ?? 0 }) : null].filter(Boolean).join(' · ') : undefined} />
            <RecipeRow icon={Layers} label={t('report.method')} value={method} detail={recipe.adapter_rank ? t('report.rank', { rank: recipe.adapter_rank }) : undefined} />
            <RecipeRow icon={SlidersHorizontal} label={t('report.settings')} value={t('report.stepsOnly', { steps: recipe.steps })}
              detail={[recipe.learning_rate === null ? null : t('report.rateOnly', { rate: rate(recipe.learning_rate) }), recipe.early_stopping ? t('report.earlyStopping') : null, recipe.distillation ? t('report.distillation') : null].filter(Boolean).join(' · ') || undefined} />
            {output && <RecipeRow icon={Package} label={t('report.output')} href={resourceHash('model-version', output.id)} value={shownModel(output)} detail={output.built_version ? output.name : `v${output.version}`} />}
          </ul>
        </Card>
      </div>
    </div>
  </Section>;
}

/** Loss says the model learned its examples; this says whether it now answers better than where it started. */
function TrainingHelped({ report, detailId }: { report: Report; detailId: string }) {
  const evaluation = report.evaluation;
  const measure = `#evaluation?training_run=${encodeURIComponent(detailId)}`;
  if (!evaluation) return <Card as="div" padded className="training-helped-empty">
    <div><h3>{t('evs.title')}</h3><p className="muted">{t('evs.notMeasured.body')}</p></div>
    <LinkButton variant="secondary" href={measure}><ClipboardCheck size={16} aria-hidden="true" />{t('evs.measure')}</LinkButton>
  </Card>;
  const summary = summarizeEvaluation({ status: evaluation.status, metrics: evaluation.metrics, baseline: evaluation.baseline_metrics,
    compatible: evaluation.comparison.compatible, coverage: evaluation.case_coverage, result: evaluation.result ?? null });
  const output = report.output_model;
  return <div className="training-helped">
    <h3 className="training-helped-title">{t('evs.title')}</h3>
    <EvaluationVerdict compact headingLevel={4} summary={summary}
      candidateName={shownModel({ name: evaluation.candidate_name, built_version: evaluation.candidate_built_version }) || (output ? shownRevision(output) : t('eval.candidate'))}
      baselineName={shownModel({ name: evaluation.baseline_name, built_version: evaluation.baseline_built_version }) || t('eval.baseline')}
      actions={<LinkButton size="sm" variant="quiet" href={`#evaluation?run=${encodeURIComponent(evaluation.run_id)}`}>{t('evs.openComparison')}<ArrowRight size={14} aria-hidden="true" /></LinkButton>} />
  </div>;
}
