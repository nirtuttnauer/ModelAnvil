import { Disclosure, LinkButton, Notice, Section } from '../ui';
import { ChartEmpty, LineChart } from '../shared/Charts';
import { ModelExport } from '../models/ModelExport';
import { TrainingRunProgress } from './TrainingRunProgress';
import { RunDetailsPanel } from './RunDetailsPanel';
import { GpuTelemetry } from './GpuTelemetry';
import { InsideTraining } from './InsideTraining';
import { evaluationHash } from '../../api/improvement';
import { trainingLossSeries } from '../../api/training-progress';
import type { ModelVersion, Tokenizer, TrainingRun } from '../../api/training';
import { GuidedDecision } from '../evaluation/GuidedDecision';
import { useState } from 'react';
import { finishHeadline, smarterReveal } from '../../api/delight';
import { useFun } from '../delight/useFun';
import { Embers, FinishKicker, LossReveal, useCelebrateOnce } from '../delight/Celebration';
import { t } from '../../i18n';

const number = (value: number) => value.toLocaleString(undefined, { maximumSignificantDigits: 4 });

/** Stage and health first, then the four numbers that decide wait-or-cancel, the loss curve, and details folded away. */
export function CurrentRun({ run, label, refreshedAt, progressError, onRefresh, onCancel, busy, token, tokenizers, models }: {
  run: TrainingRun; label: string; refreshedAt: number; progressError: string | null; onRefresh(): void; onCancel(runId: string): void; busy: boolean;
  token: string; tokenizers: Tokenizer[]; models: ModelVersion[];
}) {
  const series = trainingLossSeries(run.metrics_log);
  const trained = run.status === 'completed' && !!run.output_model_version_uuid;
  const summary = run.quality_summary;
  const runtimePin = run.runtime?.pins?.runtime || '';
  const [decisionOpen, setDecisionOpen] = useState(false);
  const { fun } = useFun();
  const reveal = smarterReveal(summary);
  const celebrating = useCelebrateOnce(run.run_id, trained && !!reveal?.improved);
  return <div className="training-current">
    <TrainingRunProgress key={`progress-${run.run_id}`} run={run} label={label} refreshedAt={refreshedAt} refreshError={progressError} onRefresh={onRefresh} onCancel={() => onCancel(run.run_id)} cancelBusy={busy} />
    {(summary || trained) && <Notice tone="success" className="training-candidate celebrate-card" data-fun-glow={fun && trained && reveal?.improved ? '' : undefined} data-celebrating={celebrating ? '' : undefined}>
      {celebrating && <Embers />}
      <div>
        {fun && trained && reveal?.improved && <FinishKicker />}
        <strong className="finish-headline">{finishHeadline(trained, reveal, fun)}</strong>
        {reveal && <LossReveal reveal={reveal} examples={summary?.validation_examples} />}
        {summary && (summary.validation_loss != null && summary.baseline_loss != null
          ? <>{!reveal && <p>{t('train.current.lossChange', { before: number(summary.baseline_loss), after: number(summary.validation_loss) })}</p>}<p>{t(summary.validation_loss < summary.baseline_loss ? 'train.current.improved' : 'train.current.notImproved', { count: summary.validation_examples })} {t('train.current.checkpoint', { step: summary.selected_step, total: run.total_steps })}</p></>
          : <p>{t('train.current.noValidation')} {t('train.current.checkpoint', { step: summary.selected_step, total: run.total_steps })}</p>)}
      </div>
      {trained && <div data-ui="actions">
        {run.guided_evaluation?.eligible && run.base_model_version && <LinkButton variant="primary" href={evaluationHash(run.run_id)}>{t('train.current.compare')}</LinkButton>}
        <LinkButton href={`#chat?model_version=${encodeURIComponent(run.output_model_version_uuid!)}`}>{t('train.current.try')}</LinkButton>
        {run.base_model_version && <LinkButton href={`#chat?model_version=${encodeURIComponent(run.output_model_version_uuid!)}&compare_base=1`}>{t('train.current.tryBoth')}</LinkButton>}
      </div>}
    </Notice>}
    {run.status === 'completed' && <ModelExport key={`export-${run.run_id}`} runId={run.run_id} options={run.export_options || []} token={token} evidence={run.execution_evidence} checkpointStep={summary?.selected_step ?? run.total_steps} synthetic={run.runtime?.execution_mode === 'simulation'} />}
    {run.status === 'completed' && !/^modelanvil\.(smolvlm-|speecht5-)/.test(runtimePin) && <Disclosure summary={t('train.current.decide')} variant="card" open={decisionOpen} onToggle={event => setDecisionOpen(event.currentTarget.open)}>{decisionOpen && <GuidedDecision key={`${token}:${run.run_id}`} token={token} runId={run.run_id} />}</Disclosure>}
    <InsideTraining key={`inside-${run.run_id}`} token={token} runId={run.run_id} live={['pending', 'running'].includes(run.status)} />
    <Section title={t('train.current.lossTitle')} level={2} description={`${label} · ${run.execution_evidence?.level || t('train.current.unknownEvidence')} · ${t('train.current.recorded')}`}>
      {series.length ? <LineChart key={run.run_id} series={series} xLabel={t('train.current.step')} yLabel={t('train.current.loss')} /> : <ChartEmpty message={run.status === 'pending' ? t('train.current.queued') : t('train.current.noLoss')} />}
    </Section>
    <Disclosure summary={t('train.current.details')} variant="card">
      <RunDetailsPanel run={run} label={label} tokenizers={tokenizers} models={models} token={token} variant="current" busy={busy} onCancel={onCancel}>
        <GpuTelemetry metrics={run.metrics_log} profile={run.runtime?.pins?.optimization} />
      </RunDetailsPanel>
    </Disclosure>
  </div>;
}
