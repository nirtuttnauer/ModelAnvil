import { shownModel } from '../../api/model-names';
import { useEffect, useRef, useState } from 'react';
import { Gauge, Sparkles, TriangleAlert } from 'lucide-react';
import { Badge, Button, Disclosure, Notice, SegmentedControl, TextControl } from '../ui';
import { apiRequest, errorMessage } from '../../api/client';
import { trainingMethodLabel } from '../../api/training';
import {
  BACKEND_LABELS, FIT_LABELS, METHOD_LABELS, adviceChanges, formatGiB, formatMinutes, formatParameters, formatRate, memoryBars,
  type AdviceGoal, type AdviceHardware, type AdviceTask, type TrainingAdvice as Advice,
} from '../../api/training-advice';
import { t } from '../../i18n';

const goals = (): Array<{ value: AdviceGoal; label: string }> => [{ value: 'fast', label: t('advice.goal.fast') }, { value: 'balanced', label: t('advice.goal.balanced') }, { value: 'quality', label: t('advice.goal.quality') }];
const tasks = (): Array<{ value: AdviceTask; label: string }> => [{ value: 'chat', label: t('advice.task.chat') }, { value: 'classification', label: t('advice.task.classify') }, { value: 'completion', label: t('advice.task.complete') }];

/** Recommended settings for this model on this machine, with the reason behind every number. */
export function TrainingAdvice({ token, base, dataset, hardware, current, allowLearningRate, disabled, onApply }: {
  token: string; base: string; dataset: string; hardware: AdviceHardware | null;
  current: { recipe: string; steps: number; learningRate: string; training?: string }; allowLearningRate: boolean; disabled?: boolean;
  onApply(changes: { recipe?: string; steps?: string; learningRate?: string; training?: string }): void;
}) {
  const [goal, setGoal] = useState<AdviceGoal>('balanced');
  const [task, setTask] = useState<AdviceTask>('chat');
  const [parameters, setParameters] = useState('');
  const [advice, setAdvice] = useState<Advice | null>(null);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(false);
  const generation = useRef(0);
  const hardwareKey = hardware ? `${hardware.backend}:${hardware.memory_bytes}:${hardware.devices ?? 1}` : '';

  useEffect(() => {
    if (!token.trim() || !base) { setAdvice(null); return; }
    const id = ++generation.current;
    const timer = setTimeout(async () => {
      setLoading(true); setError('');
      try {
        const size = Number(parameters.replace(/[,_\s]/g, '')) * (/b$/i.test(parameters.trim()) ? 1e9 : /m$/i.test(parameters.trim()) ? 1e6 : 1);
        const body = { base_model_version: Number(base), goal, task, ...(dataset ? { dataset_revision: Number(dataset) } : {}),
          ...(hardware ? { hardware } : {}), ...(parameters && Number.isFinite(size) ? { parameters: Math.round(size) } : {}) };
        const result = await apiRequest<Advice>('/api/v1/training-runs/advice/', token, { method: 'POST', body: JSON.stringify(body) });
        if (id === generation.current) setAdvice(result);
      } catch (e) {
        if (id === generation.current) { setAdvice(null); setError(errorMessage(e)); }
      } finally { if (id === generation.current) setLoading(false); }
    }, 250);
    return () => clearTimeout(timer);
  }, [token, base, dataset, goal, task, hardwareKey, parameters]);

  const changes = advice ? adviceChanges(advice, current, allowLearningRate) : [];
  const needsSize = !advice && /parameter count/i.test(error);
  const plan = advice?.plan;
  const fit = advice?.memory.fit;

  return <section className="training-advice" aria-labelledby="training-advice-title" aria-busy={loading}>
    <header className="training-advice-head">
      <div className="training-advice-title">
        <span className="training-advice-icon" aria-hidden="true"><Sparkles size={18} /></span>
        <div>
          <h2 id="training-advice-title">{t('advice.title')}</h2>
          <p className="muted">{advice ? `${shownModel(advice.model) || t('advice.thisModel')} · ${t('advice.paramsOn', { params: formatParameters(advice.model.parameters), device: advice.hardware.name || BACKEND_LABELS[advice.hardware.backend] })}${advice.hardware.memory_bytes ? ` (${formatGiB(advice.hardware.memory_bytes)} ${BACKEND_LABELS[advice.hardware.backend] || advice.hardware.backend})` : ''}` : t('advice.intro')}</p>
        </div>
      </div>
      {fit && <Badge tone={fit.status === 'fits' ? 'success' : fit.status === 'tight' ? 'caution' : 'error'}>{FIT_LABELS[fit.status]}</Badge>}
    </header>
    <div className="training-advice-controls">
      <SegmentedControl<AdviceGoal> label={t('advice.goal')} value={goal} onChange={setGoal} options={goals()} />
      <SegmentedControl<AdviceTask> label={t('advice.task')} value={task} onChange={setTask} options={tasks()} />
    </div>
    {needsSize && <TextControl label={t('advice.modelSize')} hint={t('advice.modelSizeHint')} value={parameters} onChange={event => setParameters(event.target.value)} />}
    {error && !needsSize && <Notice tone="error" role="alert">{error}</Notice>}
    {loading && !advice && <p className="muted" role="status">{t('advice.loading')}</p>}
    {advice && plan && <>
      <dl className="training-advice-grid">
        <div><dt>{t('train.details.method')}</dt><dd>{METHOD_LABELS[plan.method]}<p>{advice.reasons.method}</p></dd></div>
        <div><dt>{t('train.form.learningRate')}</dt><dd className="mono">{formatRate(plan.learning_rate)}<p>{advice.reasons.learning_rate}</p></dd></div>
        <div><dt>{t('advice.epochs')}</dt><dd>{plan.epochs}<p>{advice.reasons.epochs}</p></dd></div>
        <div><dt>{t('advice.batch')}</dt><dd>{plan.micro_batch_size} × {(plan.devices ?? 1) > 1 ? `${plan.devices} × ` : ''}{plan.gradient_accumulation_steps} = {plan.effective_batch_size}<p>{advice.reasons.batch}</p></dd></div>
        <div><dt>{t('advice.sequence')}</dt><dd>{t('advice.tokens', { count: plan.sequence_length })}{plan.packing ? ` · ${t('advice.packed')}` : ''}<p>{advice.reasons.sequence_length}</p></dd></div>
        <div><dt>{t('advice.time')}</dt><dd>{formatMinutes(advice.minutes)}<p>{advice.dataset.examples ? t('advice.datasetSize', { count: advice.dataset.examples, tokens: advice.dataset.mean_tokens }) : t('advice.addDataset')}</p></dd></div>
      </dl>
      <div className="training-advice-memory">
        <div className="training-advice-memory-head">
          <span><Gauge size={16} aria-hidden="true" /> {t('advice.memory')}</span>
          <strong>{fit ? t('advice.memoryOf', { used: formatGiB(advice.memory.total_bytes), usable: formatGiB(fit.usable_bytes) }) : t('advice.memoryEstimated', { used: formatGiB(advice.memory.total_bytes) })}</strong>
        </div>
        <div className="training-advice-bar" role="img" aria-label={fit ? t('advice.memoryOf', { used: formatGiB(advice.memory.total_bytes), usable: formatGiB(fit.usable_bytes) }) : t('advice.memoryEstimated', { used: formatGiB(advice.memory.total_bytes) })}>
          {memoryBars(advice).map(bar => <span key={bar.key} className={`training-advice-segment training-advice-${bar.key}`} style={{ inlineSize: `${Math.max(bar.share * 100, bar.bytes ? 0.6 : 0)}%` }} title={`${bar.label}: ${formatGiB(bar.bytes)}`} />)}
        </div>
        <ul className="training-advice-legend">{memoryBars(advice).map(bar => <li key={bar.key}><span className={`training-advice-swatch training-advice-${bar.key}`} aria-hidden="true" />{bar.label} <span className="muted">{formatGiB(bar.bytes)}</span></li>)}</ul>
      </div>
      {advice.warnings.map(warning => <Notice key={warning} tone="caution" role="status"><TriangleAlert size={16} aria-hidden="true" /> {warning}</Notice>)}
      <Disclosure summary={t('advice.allSettings')}>
        <dl className="training-advice-details">
          {plan.lora && <><dt>{t('advice.adapter')}</dt><dd>{t('advice.adapterValue', { rank: plan.lora.r, alpha: plan.lora.alpha, dropout: `${plan.lora.dropout}`, modules: plan.lora.target_modules.join(', ') })} {advice.reasons.lora}</dd></>}
          <dt>{t('advice.precision')}</dt><dd>{plan.precision.toUpperCase()}. {advice.reasons.precision}</dd>
          <dt>{t('advice.schedule')}</dt><dd>{t('advice.scheduleValue', { warmup: plan.warmup_steps, decay: `${plan.weight_decay}`, clip: `${plan.max_grad_norm}` })}</dd>
          <dt>{t('advice.optimizer')}</dt><dd>{plan.optimizer === 'adamw_8bit' ? t('advice.adamw8bit') : 'AdamW'}, {t('advice.optimizerSteps', { steps: plan.steps, batch: plan.effective_batch_size })}</dd>
          <dt>{t('advice.checkpointing')}</dt><dd>{advice.reasons.gradient_checkpointing}</dd>
          <dt>{t('advice.trainable')}</dt><dd>{t('advice.trainableValue', { trainable: formatParameters(advice.memory.trainable_parameters), total: formatParameters(advice.model.parameters) })}</dd>
          <dt>{t('advice.sweepRates')}</dt><dd className="mono">{advice.sweep.learning_rate.map(formatRate).join(', ')}</dd>
        </dl>
        <p className="muted">{advice.model.shape_source === 'config' ? `${t('scale.adviceShape')}. ` : ''}{advice.hardware.basis === 'api_host' ? `${t('advice.hostMemory')} ` : ''}{t('advice.estimates')}</p>
      </Disclosure>
      <footer className="training-advice-actions">
        <p className="muted">{changes.length ? t('advice.applies', { changes: changes.map(change => change.field === 'training' ? t('scale.title') : `${change.label}: ${change.field === 'recipe' ? trainingMethodLabel(change.value) : change.field === 'learningRate' ? formatRate(Number(change.value)) : change.value}`).join(', ') }) : t('advice.alreadyRecommended')}{allowLearningRate || current.training !== undefined && current.training !== '' ? '' : ` ${t('advice.pinned')}`}</p>
        <Button type="button" variant="primary" disabled={disabled || !changes.length} onClick={() => onApply(Object.fromEntries(changes.map(change => [change.field, change.value])))}>{t('advice.use')}</Button>
      </footer>
    </>}
  </section>;
}
