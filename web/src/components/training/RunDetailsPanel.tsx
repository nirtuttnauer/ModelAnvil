import { shownModel } from '../../api/model-names';
import { Button, Disclosure, KeyValueList, LinkButton, Notice, StatusBadge } from '../ui';
import { Identifier, PathText } from '../shared/Identifier';
import { evaluationHash } from '../../api/improvement';
import { runHash } from '../../api/runs';
import { trainingMethodLabel, type ModelVersion, type Tokenizer, type TrainingRun } from '../../api/training';
import { InferenceCheck } from './InferenceCheck';
import { earlyStopSummary, type EarlyStopRecord } from '../../api/early-stopping';
import { runDistillation } from '../../api/distillation';
import { DeployModel } from '../deploy/DeployModel';
import { RunCost } from './RunCost';
import { t } from '../../i18n';

/** The facts behind one run: inputs, result, checkpoints and the inference check. */
export function RunDetailsPanel({ run, label, tokenizers, models, token, variant, busy, onCancel, onClose, children }: {
  run: TrainingRun; label: string; tokenizers: Tokenizer[]; models: ModelVersion[]; token: string; variant: 'history' | 'current';
  busy: boolean; onCancel(runId: string): void; onClose?(): void; children?: React.ReactNode;
}) {
  const output = models.find(m => m.model_version_id === run.output_model_version_uuid), base = models.find(m => m.id === run.base_model_version);
  const active = run.status === 'running' || run.status === 'pending';
  const trained = run.status === 'completed' && !!run.output_model_version_uuid;
  const summary = run.quality_summary;
  const earlyStop = (run.runtime as { early_stop?: EarlyStopRecord } | undefined)?.early_stop;
  const teacher = runDistillation(run.runtime);
  return <div className="training-run-details">
    {variant === 'history' && <div className="training-run-details-head">
      <div><h2>{label}</h2><StatusBadge status={run.status} /></div>
      <div data-ui="actions">
        {trained && run.guided_evaluation?.eligible && run.base_model_version && <LinkButton variant="primary" href={evaluationHash(run.run_id)}>{t('train.current.compare')}</LinkButton>}
        {trained && <LinkButton href={`#chat?model_version=${encodeURIComponent(run.output_model_version_uuid!)}`}>{t('train.current.try')}</LinkButton>}
        {trained && run.base_model_version && <LinkButton href={`#chat?model_version=${encodeURIComponent(run.output_model_version_uuid!)}&compare_base=1`}>{t('train.current.tryBoth')}</LinkButton>}
        {active && <Button type="button" disabled={busy} onClick={() => onCancel(run.run_id)}>{t('train.cancelRun')}</Button>}
        <LinkButton variant="quiet" href={runHash('training', run.run_id)}>{t('train.openRun')}</LinkButton>
        {onClose && <Button type="button" variant="quiet" onClick={onClose}>{t('train.closeDetails')}</Button>}
      </div>
    </div>}
    {earlyStop && <Notice tone="success" className="training-early-stop-note">{earlyStopSummary(earlyStop)}</Notice>}
    {run.economics && <RunCost key={run.run_id} economics={run.economics} pool={run.pool} token={token} />}
    {children}
    {trained && <DeployModel key={run.output_model_version_uuid} token={token} modelVersionId={run.output_model_version_uuid!}
      modelLabel={output?.built_version?.name || output?.model_name || label}
      plainPrompt={['modelanvil.cpu-character-sft.v1', 'modelanvil.general-transformer-sft.v1'].includes(run.runtime?.pins?.runtime || '')} />}
    {variant === 'history' && summary && <p>{t('train.current.checkpoint', { step: summary.selected_step, total: run.total_steps })}{summary.validation_loss != null && summary.baseline_loss != null ? ` ${t('train.details.lossChange', { before: summary.baseline_loss.toLocaleString(undefined, { maximumSignificantDigits: 4 }), after: summary.validation_loss.toLocaleString(undefined, { maximumSignificantDigits: 4 }), count: summary.validation_examples })}` : ` ${t('train.details.noValidation')}`}</p>}
    <KeyValueList columns={2} items={[
      { label: t('train.details.runId'), value: <Identifier value={run.run_id} label={t('train.details.runId')} display="code" /> },
      { label: t('train.details.method'), value: trainingMethodLabel(run.recipe_type) },
      ...(teacher ? [{ label: t('train.details.learnedFrom'), value: t('train.details.teacher', { teacher: teacher.teacher, temperature: teacher.temperature, share: Math.round(teacher.alpha * 100) }) }] : []),
      { label: t('train.details.baseModel'), value: run.base_model_version ? <>{base ? shownModel(base) : t('train.details.pinnedVersion')} <Identifier value={String(run.base_model_version)} label={t('train.details.baseModelId')} /></> : t('train.summary.randomInit') },
      { label: t('train.details.tokenizer'), value: <>{tokenizers.find(tok => tok.id === run.tokenizer_version)?.name || t('train.details.version')} <Identifier value={String(run.tokenizer_version)} label={t('train.details.tokenizerId')} /></> },
      { label: run.runtime?.execution_mode === 'worker' ? t('train.details.weights') : t('train.details.seed'), value: run.runtime?.execution_mode === 'worker' ? t('train.details.pinnedWeights') : String(run.initialization_seed) },
      ...(run.dataset_manifest_digest ? [{ label: t('train.details.datasetManifest'), value: <Identifier value={run.dataset_manifest_digest} label={t('train.form.manifestDigest')} display="code" /> }] : []),
      ...(run.job ? [{ label: t('train.details.job'), value: <Identifier value={run.job} label={t('train.details.jobId')} display="code" /> }] : []),
      { label: t('train.details.evidence'), value: run.execution_evidence ? <>{run.execution_evidence.level} · <PathText text={run.execution_evidence.source} /></> : t('common.notReported') },
    ]} />
    <div className="training-checkpoints">
      <h3>{t('train.details.checkpoints', { count: run.checkpoints.length })}{run.checkpoints.length > 5 ? ` ${t('train.details.latestFive')}` : ''}</h3>
      {run.checkpoints.length ? <ul>{run.checkpoints.slice(-5).map(c => <li key={c.checkpoint_id}>
        <strong>{t('train.details.step', { step: c.step })}</strong><StatusBadge status={c.is_valid ? 'valid' : 'invalid'} label={c.is_valid ? t('train.details.validSafetensors') : t('train.details.invalid')} />
        <span className="muted">{t('train.details.state')} <Identifier value={c.state_digest} label={t('train.details.stateDigest')} />{(c.weights_manifest?.weights_sha256 || c.weights_manifest?.weights?.weights_sha256) && <> · {t('train.details.weights')} <Identifier value={c.weights_manifest?.weights_sha256 || c.weights_manifest?.weights?.weights_sha256 || ''} label={t('train.infer.weights')} /></>}</span>
      </li>)}</ul> : <p className="muted">{t('train.details.noCheckpoints')}</p>}
    </div>
    <Disclosure summary={t('train.details.inferenceCheck')}><InferenceCheck key={run.run_id} runId={run.run_id} token={token} enabled={run.status === 'completed'} /></Disclosure>
  </div>;
}
