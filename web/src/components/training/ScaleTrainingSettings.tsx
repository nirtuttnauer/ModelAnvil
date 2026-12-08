import { useEffect, useRef, useState } from 'react';
import { Cpu, Gauge, TriangleAlert } from 'lucide-react';
import { Badge, Button, Checkbox, Notice, SegmentedControl, Select, TextControl } from '../ui';
import { apiRequest, errorMessage } from '../../api/client';
import { formatGiB, formatParameters, type AdviceHardware } from '../../api/training-advice';
import { formatTokens, runDuration, updateScaleSettings, type MemoryPlan, type ScaleSettings } from '../../api/scale-training';
import { t } from '../../i18n';

const BAR_KEYS = ['weights', 'gradients', 'optimizer', 'activations', 'overhead'] as const;
const SEQUENCES = [256, 512, 1024, 2048, 4096, 8192, 16384, 32768];
const POWERS = [1, 2, 4, 8, 16, 32, 64];
const RANKS = [4, 8, 16, 32, 64, 128, 256];

function fitTone(status: MemoryPlan['fit']['status']) {
  return status === 'fits' ? 'success' : status === 'tight' ? 'caution' : 'error';
}

function duration(minutes: number | null) {
  if (minutes == null) return t('scale.time.unknown');
  return minutes < 90 ? t('advice.time.minutes', { value: `${minutes}` }) : t('advice.time.hours', { value: `${Number((minutes / 60).toFixed(minutes < 600 ? 1 : 0))}` });
}

/** Every setting of the experimental any-model runtime, with a live per-device memory plan. */
export function ScaleTrainingSettings({ token, base, recipe, steps, hardware, value, disabled, onChange, onRecipe }: {
  token: string; base: string; recipe: string; steps: number; hardware: (AdviceHardware & { devices?: number }) | null;
  value: ScaleSettings; disabled?: boolean; onChange(next: ScaleSettings): void; onRecipe(recipe: string): void;
}) {
  const [plan, setPlan] = useState<MemoryPlan | null>(null);
  const [error, setError] = useState('');
  const generation = useRef(0);
  const key = JSON.stringify([base, recipe, steps, value, hardware]);

  useEffect(() => {
    if (!token.trim() || !base) return;
    const id = ++generation.current;
    const timer = setTimeout(async () => {
      try {
        const result = await apiRequest<MemoryPlan>('/api/v1/training-runs/memory-plan/', token, { method: 'POST', body: JSON.stringify({
          base_model_version: Number(base), recipe_type: recipe, training: value, total_steps: steps || 100,
          ...(hardware ? { hardware: { backend: hardware.backend, memory_bytes: hardware.memory_bytes, name: hardware.name } } : {}) }) });
        if (id === generation.current) { setPlan(result); setError(''); }
      } catch (e) { if (id === generation.current) { setPlan(null); setError(errorMessage(e)); } }
    }, 250);
    return () => clearTimeout(timer);
  }, [token, key]);

  const settings = plan?.settings;
  const change = (next: ScaleSettings) => onChange(updateScaleSettings(value, next));
  const method = recipe === 'full_sft' ? 'full' : recipe === 'qlora_adapter' ? 'qlora' : 'lora';
  const context = plan?.model.context ?? 32768;
  const maxDevices = Math.max(1, hardware?.devices ?? 1);
  const fit = plan?.fit;
  const scale = plan ? Math.max(plan.fit.usable_bytes, plan.total_bytes, 1) : 1;
  const labels = { weights: t('advice.memory.weights'), gradients: t('advice.memory.gradients'), optimizer: t('advice.memory.optimizer'), activations: t('advice.memory.activations'), overhead: t('advice.memory.runtime') };
  const minutes = plan ? runDuration(steps, plan) : null;

  function applyAdvice() {
    if (!plan?.advice.length) return;
    let next = value;
    for (const item of plan.advice) {
      const { method: nextMethod, ...rest } = item.settings as ScaleSettings & { method?: string };
      if (nextMethod) onRecipe(nextMethod === 'full' ? 'full_sft' : nextMethod === 'qlora' ? 'qlora_adapter' : 'lora_adapter');
      next = updateScaleSettings(next, rest);
    }
    onChange(next);
  }

  return <section className="scale-settings" aria-labelledby="scale-settings-title">
    <header className="training-advice-head">
      <div className="training-advice-title">
        <span className="training-advice-icon" aria-hidden="true"><Cpu size={18} /></span>
        <div>
          <h2 id="scale-settings-title">{t('scale.title')} <Badge tone="info">{t('scale.experimental')}</Badge></h2>
          <p className="muted">{plan ? t('scale.shape', { type: plan.model.model_type, params: formatParameters(plan.model.parameters), layers: plan.model.layers,
            vocab: formatTokens(plan.model.vocabulary), context: formatTokens(plan.model.context) }) : t('scale.intro')}</p>
        </div>
      </div>
      {fit && <Badge tone={fitTone(fit.status)}>{fit.status === 'fits' ? t('advice.fit.fits') : fit.status === 'tight' ? t('advice.fit.tight') : t('advice.fit.tooLarge')}</Badge>}
    </header>
    <div className="scale-settings-grid">
      <SegmentedControl<string> label={t('scale.method')} value={recipe} onChange={onRecipe} options={[
        { value: 'full_sft', label: t('advice.method.full') }, { value: 'lora_adapter', label: 'LoRA' }, { value: 'qlora_adapter', label: 'QLoRA' }]} />
      <SegmentedControl<string> label={t('advice.precision')} value={settings?.precision ?? value.precision ?? 'bf16'} onChange={precision => change({ precision: precision as ScaleSettings['precision'] })}
        options={[{ value: 'bf16', label: 'BF16' }, { value: 'fp16', label: 'FP16' }, { value: 'fp32', label: 'FP32' }]} />
      <Select label={t('advice.sequence')} hint={t('scale.sequenceHint')} disabled={disabled} value={String(settings?.sequence_length ?? value.sequence_length ?? 2048)}
        onChange={event => change({ sequence_length: Number(event.target.value) })}
        options={SEQUENCES.filter(n => n <= context).map(n => ({ value: String(n), label: t('advice.tokens', { count: n }) }))} />
      <Select label={t('scale.microBatch')} hint={t('scale.microBatchHint')} disabled={disabled} value={String(settings?.micro_batch_size ?? value.micro_batch_size ?? 1)}
        onChange={event => change({ micro_batch_size: Number(event.target.value) })} options={POWERS.map(n => ({ value: String(n), label: String(n) }))} />
      <Select label={t('scale.accumulation')} hint={t('scale.accumulationHint')} disabled={disabled} value={String(settings?.gradient_accumulation_steps ?? value.gradient_accumulation_steps ?? 8)}
        onChange={event => change({ gradient_accumulation_steps: Number(event.target.value) })} options={POWERS.map(n => ({ value: String(n), label: String(n) }))} />
      <Select label={t('scale.devices')} hint={maxDevices > 1 ? t('scale.devicesHint') : t('scale.oneDevice')} disabled={disabled || maxDevices < 2} value={String(settings?.devices ?? value.devices ?? 1)}
        onChange={event => change({ devices: Number(event.target.value) })} options={Array.from({ length: maxDevices }, (_, i) => ({ value: String(i + 1), label: String(i + 1) }))} />
      {(settings?.devices ?? 1) > 1 && <SegmentedControl<string> label={t('scale.strategy')} value={settings?.strategy ?? 'ddp'} onChange={strategy => change({ strategy: strategy as ScaleSettings['strategy'] })}
        options={[{ value: 'ddp', label: t('scale.strategy.ddp') }, { value: 'fsdp', label: t('scale.strategy.fsdp') }]} />}
      {method !== 'full' && <Select label={t('scale.rank')} hint={t('scale.rankHint')} disabled={disabled} value={String(settings?.lora?.r ?? value.lora?.r ?? 16)}
        onChange={event => { const r = Number(event.target.value); change({ lora: { r, alpha: r * 2 } as ScaleSettings['lora'] }); }} options={RANKS.map(n => ({ value: String(n), label: String(n) }))} />}
      <TextControl label={t('train.form.learningRate')} disabled={disabled} inputMode="decimal" value={String(value.learning_rate ?? settings?.learning_rate ?? '')}
        onChange={event => { const rate = Number(event.target.value); change({ learning_rate: Number.isFinite(rate) && rate > 0 ? rate : undefined }); }} />
      <Select label={t('advice.schedule')} disabled={disabled} value={settings?.scheduler ?? value.scheduler ?? 'cosine'} onChange={event => change({ scheduler: event.target.value as ScaleSettings['scheduler'] })}
        options={[{ value: 'cosine', label: t('scale.schedule.cosine') }, { value: 'linear', label: t('scale.schedule.linear') }, { value: 'constant', label: t('scale.schedule.constant') }]} />
    </div>
    <div className="scale-settings-toggles">
      <Checkbox label={t('scale.packing')} hint={t('scale.packingHint')} disabled={disabled} checked={settings?.packing ?? value.packing ?? false} onChange={event => change({ packing: event.target.checked })} />
      <Checkbox label={t('scale.checkpointing')} hint={t('scale.checkpointingHint')} disabled={disabled} checked={settings?.gradient_checkpointing ?? value.gradient_checkpointing ?? true} onChange={event => change({ gradient_checkpointing: event.target.checked })} />
    </div>
    {error && <Notice tone="error" role="alert">{error}</Notice>}
    {plan && <div className="training-advice-memory">
      <div className="training-advice-memory-head">
        <span><Gauge size={16} aria-hidden="true" /> {plan.settings.devices > 1 ? t('scale.memoryPerDevice') : t('advice.memory')}</span>
        <strong>{t('advice.memoryOf', { used: formatGiB(plan.total_bytes), usable: formatGiB(plan.fit.usable_bytes) })}</strong>
      </div>
      <div className="training-advice-bar" role="img" aria-label={t('advice.memoryOf', { used: formatGiB(plan.total_bytes), usable: formatGiB(plan.fit.usable_bytes) })}>
        {BAR_KEYS.map(part => <span key={part} className={`training-advice-segment training-advice-${part}`} style={{ inlineSize: `${Math.max(plan.parts[part] / scale * 100, plan.parts[part] ? 0.6 : 0)}%` }} title={`${labels[part]}: ${formatGiB(plan.parts[part])}`} />)}
      </div>
      <ul className="training-advice-legend">{BAR_KEYS.map(part => <li key={part}><span className={`training-advice-swatch training-advice-${part}`} aria-hidden="true" />{labels[part]} <span className="muted">{formatGiB(plan.parts[part])}</span></li>)}</ul>
    </div>}
    {plan && <dl className="scale-settings-facts">
      <div><dt>{t('scale.batch')}</dt><dd>{t('scale.batchValue', { rows: plan.effective_batch_size, tokens: formatTokens(plan.tokens_per_step) })}</dd></div>
      <div><dt>{t('advice.trainable')}</dt><dd>{t('advice.trainableValue', { trainable: formatParameters(plan.trainable_parameters), total: formatParameters(plan.total_parameters) })}</dd></div>
      <div><dt>{t('advice.time')}</dt><dd>{duration(minutes)}</dd></div>
    </dl>}
    {plan?.fit.status === 'too_large' && <Notice tone="error" role="status" className="scale-settings-advice">
      <TriangleAlert size={16} aria-hidden="true" />
      <span>{plan.advice.length ? t('scale.wontFitWith', { changes: plan.advice.map(item => item.change).join(', ') }) : t('scale.wontFit')}</span>
      {plan.advice.length > 0 && <Button type="button" size="sm" disabled={disabled} onClick={applyAdvice}>{t('scale.applyFix')}</Button>}
    </Notice>}
    <p className="muted scale-settings-note">{t('scale.note')}</p>
  </section>;
}
