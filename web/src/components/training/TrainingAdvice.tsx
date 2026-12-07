import { useEffect, useRef, useState } from 'react';
import { Gauge, Sparkles, TriangleAlert } from 'lucide-react';
import { Badge, Button, Disclosure, Notice, SegmentedControl, TextControl } from '../ui';
import { apiRequest, errorMessage } from '../../api/client';
import { trainingMethodLabel } from '../../api/training';
import {
  BACKEND_LABELS, FIT_LABELS, METHOD_LABELS, adviceChanges, formatGiB, formatMinutes, formatParameters, formatRate, memoryBars,
  type AdviceGoal, type AdviceHardware, type AdviceTask, type TrainingAdvice as Advice,
} from '../../api/training-advice';

const GOALS: Array<{ value: AdviceGoal; label: string }> = [{ value: 'fast', label: 'Fast' }, { value: 'balanced', label: 'Balanced' }, { value: 'quality', label: 'Best quality' }];
const TASKS: Array<{ value: AdviceTask; label: string }> = [{ value: 'chat', label: 'Chat' }, { value: 'classification', label: 'Classify' }, { value: 'completion', label: 'Complete text' }];

/** Recommended settings for this model on this machine, with the reason behind every number. */
export function TrainingAdvice({ token, base, dataset, hardware, current, allowLearningRate, disabled, onApply }: {
  token: string; base: string; dataset: string; hardware: AdviceHardware | null;
  current: { recipe: string; steps: number; learningRate: string }; allowLearningRate: boolean; disabled?: boolean;
  onApply(changes: { recipe?: string; steps?: string; learningRate?: string }): void;
}) {
  const [goal, setGoal] = useState<AdviceGoal>('balanced');
  const [task, setTask] = useState<AdviceTask>('chat');
  const [parameters, setParameters] = useState('');
  const [advice, setAdvice] = useState<Advice | null>(null);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(false);
  const generation = useRef(0);
  const hardwareKey = hardware ? `${hardware.backend}:${hardware.memory_bytes}` : '';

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
          <h2 id="training-advice-title">Recommended setup</h2>
          <p className="muted">{advice ? `${advice.model.name || 'This model'} · ${formatParameters(advice.model.parameters)} parameters on ${advice.hardware.name || BACKEND_LABELS[advice.hardware.backend]}${advice.hardware.memory_bytes ? ` (${formatGiB(advice.hardware.memory_bytes)} ${BACKEND_LABELS[advice.hardware.backend] || advice.hardware.backend})` : ''}` : 'Picks the method, learning rate, batch size and length for your model and machine.'}</p>
        </div>
      </div>
      {fit && <Badge tone={fit.status === 'fits' ? 'success' : fit.status === 'tight' ? 'caution' : 'error'}>{FIT_LABELS[fit.status]}</Badge>}
    </header>
    <div className="training-advice-controls">
      <SegmentedControl<AdviceGoal> label="Goal" value={goal} onChange={setGoal} options={GOALS} />
      <SegmentedControl<AdviceTask> label="Task" value={task} onChange={setTask} options={TASKS} />
    </div>
    {needsSize && <TextControl label="Model size" hint="This model has not reported its parameter count. Enter it, for example 360M or 1.7B." value={parameters} onChange={event => setParameters(event.target.value)} />}
    {error && !needsSize && <Notice tone="error" role="alert">{error}</Notice>}
    {loading && !advice && <p className="muted" role="status">Working out the best settings…</p>}
    {advice && plan && <>
      <dl className="training-advice-grid">
        <div><dt>Method</dt><dd>{METHOD_LABELS[plan.method]}</dd><p>{advice.reasons.method}</p></div>
        <div><dt>Learning rate</dt><dd className="mono">{formatRate(plan.learning_rate)}</dd><p>{advice.reasons.learning_rate}</p></div>
        <div><dt>Passes over data</dt><dd>{plan.epochs}</dd><p>{advice.reasons.epochs}</p></div>
        <div><dt>Batch</dt><dd>{plan.micro_batch_size} × {plan.gradient_accumulation_steps} = {plan.effective_batch_size}</dd><p>{advice.reasons.batch}</p></div>
        <div><dt>Sequence length</dt><dd>{plan.sequence_length} tokens{plan.packing ? ' · packed' : ''}</dd><p>{advice.reasons.sequence_length}</p></div>
        <div><dt>Time</dt><dd>{formatMinutes(advice.minutes)}</dd><p>{advice.dataset.examples ? `${advice.dataset.examples.toLocaleString()} examples, about ${advice.dataset.mean_tokens} tokens each.` : 'Add a dataset to size the run.'}</p></div>
      </dl>
      <div className="training-advice-memory">
        <div className="training-advice-memory-head">
          <span><Gauge size={16} aria-hidden="true" /> Memory</span>
          <strong>{formatGiB(advice.memory.total_bytes)}{fit ? ` of ${formatGiB(fit.usable_bytes)} usable` : ' estimated'}</strong>
        </div>
        <div className="training-advice-bar" role="img" aria-label={`Estimated ${formatGiB(advice.memory.total_bytes)}${fit ? ` of ${formatGiB(fit.usable_bytes)} usable` : ''}`}>
          {memoryBars(advice).map(bar => <span key={bar.key} className={`training-advice-segment training-advice-${bar.key}`} style={{ inlineSize: `${Math.max(bar.share * 100, bar.bytes ? 0.6 : 0)}%` }} title={`${bar.label}: ${formatGiB(bar.bytes)}`} />)}
        </div>
        <ul className="training-advice-legend">{memoryBars(advice).map(bar => <li key={bar.key}><span className={`training-advice-swatch training-advice-${bar.key}`} aria-hidden="true" />{bar.label} <span className="muted">{formatGiB(bar.bytes)}</span></li>)}</ul>
      </div>
      {advice.warnings.map(warning => <Notice key={warning} tone="caution" role="status"><TriangleAlert size={16} aria-hidden="true" /> {warning}</Notice>)}
      <Disclosure summary="All settings and why">
        <dl className="training-advice-details">
          {plan.lora && <><dt>Adapter</dt><dd>Rank {plan.lora.r}, alpha {plan.lora.alpha}, dropout {plan.lora.dropout} on {plan.lora.target_modules.join(', ')}. {advice.reasons.lora}</dd></>}
          <dt>Precision</dt><dd>{plan.precision.toUpperCase()}. {advice.reasons.precision}</dd>
          <dt>Schedule</dt><dd>Cosine decay after {plan.warmup_steps} warm-up steps, weight decay {plan.weight_decay}, gradient clipping at {plan.max_grad_norm}.</dd>
          <dt>Optimizer</dt><dd>{plan.optimizer === 'adamw_8bit' ? 'AdamW with 8-bit states' : 'AdamW'}, {plan.steps.toLocaleString()} optimizer steps at batch {plan.effective_batch_size}.</dd>
          <dt>Gradient checkpointing</dt><dd>{advice.reasons.gradient_checkpointing}</dd>
          <dt>Trainable weights</dt><dd>{formatParameters(advice.memory.trainable_parameters)} of {formatParameters(advice.model.parameters)}.</dd>
          <dt>Learning rates to sweep</dt><dd className="mono">{advice.sweep.learning_rate.map(formatRate).join(', ')}</dd>
        </dl>
        <p className="muted">{advice.hardware.basis === 'api_host' ? 'No worker has reported its memory yet, so this uses the memory of the computer running ModelAnvil. ' : ''}Estimates are for planning. Preflight checks the real run before anything starts.</p>
      </Disclosure>
      <footer className="training-advice-actions">
        <p className="muted">{changes.length ? `Applies here: ${changes.map(change => `${change.label.toLowerCase()} ${change.field === 'recipe' ? trainingMethodLabel(change.value) : change.field === 'learningRate' ? formatRate(Number(change.value)) : change.value}`).join(', ')}.` : 'This run already uses the recommended method and length.'}{allowLearningRate ? '' : ' This model’s runtime pins its own learning rate and batch.'}</p>
        <Button type="button" variant="primary" disabled={disabled || !changes.length} onClick={() => onApply(Object.fromEntries(changes.map(change => [change.field, change.value])))}>Use these settings</Button>
      </footer>
    </>}
  </section>;
}
