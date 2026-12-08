import { AlertTriangle, CheckCircle2, Hourglass, MessageSquare, Rocket, RotateCcw, Scissors, TrendingDown, TrendingUp, ClipboardCheck, XCircle, type LucideIcon } from 'lucide-react';
import { Card, KeyValueList, LinkButton, Section, Stat, StatRow, type Tone } from '../ui';
import { LineChart } from '../Charts';
import { formatDuration } from '../../api/first-run';
import { resourceHash } from '../../api/resource-routes';
import type { MessageKey } from '../../i18n';
import { getLocale, t } from '../../i18n';
import type { RunDetail, TrainingReport as Report, TrainingVerdict } from '../../api/run-detail';
import { loss, lossSeries, percent, rate } from './training-report-data';
import './training-report.css';

const VERDICT: Record<TrainingVerdict, { tone: Tone; icon: LucideIcon }> = {
  healthy: { tone: 'success', icon: CheckCircle2 },
  stopped_early: { tone: 'success', icon: Scissors },
  still_improving: { tone: 'info', icon: TrendingDown },
  overfitting: { tone: 'caution', icon: TrendingUp },
  barely_learned: { tone: 'caution', icon: AlertTriangle },
  diverged: { tone: 'error', icon: AlertTriangle },
  failed: { tone: 'error', icon: XCircle },
  in_progress: { tone: 'running', icon: Hourglass },
  not_enough_data: { tone: 'neutral', icon: Hourglass },
};

/** The top of a training run's page: the verdict, the numbers behind it, the recipe and what to do next. */
export function TrainingReport({ detail, report }: { detail: RunDetail; report: Report }) {
  const { tone, icon: Icon } = VERDICT[report.verdict] ?? VERDICT.not_enough_data;
  const recipe = report.recipe;
  const values = { step: report.best_step ?? '—', rise: percent(report.overfit_rise) };
  const series = lossSeries(detail.metrics.rows);
  const finished = !['in_progress', 'failed'].includes(report.verdict);
  const output = report.output_model;
  const method = t(`report.method.${recipe.method}` as MessageKey) || recipe.method;
  const showMarker = report.best_step !== null && series.validation.length > 1 && finished;

  return <Section title={t('report.title')} className="training-report" aria-live="polite">
    <Card as="div" padded className="training-verdict" data-verdict-tone={tone}>
      <span className="training-verdict-icon" aria-hidden="true"><Icon size={22} /></span>
      <div>
        <h3>{t(`report.verdict.${report.verdict}` as MessageKey, values)}</h3>
        <p>{t(`report.verdict.${report.verdict}.body` as MessageKey, values)}</p>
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
          <KeyValueList labels="narrow" items={[
            { label: t('report.baseModel'), value: recipe.base_model ? <a href={resourceHash('model-version', recipe.base_model.id)}>{t('report.version', { name: recipe.base_model.name, version: recipe.base_model.version })}</a> : (recipe.source_repo ?? t('common.notReported')) },
            { label: t('report.data'), value: recipe.dataset ? <>
              <a href={resourceHash('dataset-revision', recipe.dataset.id)}>{t('report.dataValue', { name: recipe.dataset.name, revision: recipe.dataset.revision })}</a>
              {recipe.examples.train !== null && <small className="training-report-sub">{t('report.split', { train: recipe.examples.train, validation: recipe.examples.validation ?? 0 })}</small>}
            </> : t('common.notReported') },
            { label: t('report.method'), value: recipe.adapter_rank ? `${method} · ${t('report.rank', { rank: recipe.adapter_rank })}` : method },
            { label: t('report.settings'), value: recipe.learning_rate === null ? t('report.stepsOnly', { steps: recipe.steps }) : t('report.settingsValue', { steps: recipe.steps, rate: rate(recipe.learning_rate) }) },
            ...(recipe.early_stopping || recipe.distillation ? [{ label: t('report.extras'), value: [recipe.early_stopping && t('report.earlyStopping'), recipe.distillation && t('report.distillation')].filter(Boolean).join(' · ') }] : []),
            ...(output ? [{ label: t('report.output'), value: <a href={resourceHash('model-version', output.id)}>{t('report.version', { name: output.name, version: output.version })}</a> }] : []),
          ]} />
        </Card>
        <Card as="aside" padded aria-label={t('report.next')} className="training-report-next">
          <h3>{t('report.next')}</h3>
          {output && <LinkButton variant="primary" href={`#chat?model_version=${encodeURIComponent(output.id)}&compare_base=1`}><MessageSquare size={16} aria-hidden="true" />{t('report.tryIt')}</LinkButton>}
          {output && <LinkButton href={`#evaluation?training_run=${encodeURIComponent(detail.id)}`}><ClipboardCheck size={16} aria-hidden="true" />{t('report.evaluate')}</LinkButton>}
          {output && <LinkButton href={`#training?tab=current-run&run=${encodeURIComponent(detail.id)}`}><Rocket size={16} aria-hidden="true" />{t('report.deploy')}</LinkButton>}
          {recipe.dataset && <LinkButton variant={output ? 'quiet' : 'primary'} href={`#training?dataset_revision=${encodeURIComponent(recipe.dataset.id)}`}><RotateCcw size={16} aria-hidden="true" />{t('report.trainAgain')}</LinkButton>}
        </Card>
      </div>
    </div>
  </Section>;
}
