import { useMemo, useRef, useState } from 'react';
import { Badge, Button, Disclosure, Notice, RecordTable, TextControl } from '../ui';
import { apiRequest, errorMessage } from '../../api/client';
import { MAX_SWEEP_TRIALS, sweepGrid, type SweepKey, type SweepPlan } from '../../api/training-sweeps';
import type { TrainingRun } from '../../api/training';
import { t } from '../../i18n';

/** Try several learning rates, step counts or seeds at once. Every trial is an ordinary, preflighted training run. */
export function SweepPlanner({ token, basePayload, allowLearningRate, disabled, onLaunched }: {
  token: string; basePayload(): Record<string, unknown>; allowLearningRate: boolean; disabled?: boolean;
  onLaunched(runs: TrainingRun[]): void;
}) {
  const [inputs, setInputs] = useState<Partial<Record<SweepKey, string>>>({});
  const [plan, setPlan] = useState<SweepPlan | null>(null);
  const [planFor, setPlanFor] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const key = useRef({ fingerprint: '', value: '' });
  const grid = useMemo(() => sweepGrid(allowLearningRate ? inputs : { ...inputs, learning_rate: '' }), [inputs, allowLearningRate]);
  const request = () => ({ base: basePayload(), vary: grid.vary });
  const fingerprint = JSON.stringify(request());
  const stale = !!plan && planFor !== fingerprint;

  function edit(name: SweepKey, value: string) { setInputs(current => ({ ...current, [name]: value })); }

  async function check() {
    setBusy(true); setError('');
    try {
      const body = request();
      setPlan(await apiRequest<SweepPlan>('/api/v1/training-runs/sweep/', token, { method: 'POST', body: JSON.stringify(body) }));
      setPlanFor(JSON.stringify(body));
    } catch (e) { setError(errorMessage(e)); setPlan(null); } finally { setBusy(false); }
  }

  async function launch() {
    if (!plan?.ready || stale) return;
    setBusy(true); setError('');
    try {
      if (key.current.fingerprint !== fingerprint) key.current = { fingerprint, value: crypto.randomUUID() };
      const result = await apiRequest<{ sweep_id: string; runs: TrainingRun[] }>('/api/v1/training-runs/sweep/', token,
        { method: 'POST', headers: { 'Idempotency-Key': key.current.value }, body: JSON.stringify({ ...request(), confirm: true }) });
      key.current = { fingerprint: '', value: '' };
      setPlan(null); setInputs({});
      onLaunched(result.runs);
    } catch (e) { setError(errorMessage(e)); } finally { setBusy(false); }
  }

  const trials = grid.trials;
  return <Disclosure summary={t('train.sweep.summary')} variant="card" className="training-sweep">
    <p className="muted">{t('train.sweep.intro', { max: MAX_SWEEP_TRIALS })}</p>
    <div className="training-sweep-fields">
      {allowLearningRate && <TextControl label={t('train.sweep.learningRates')} placeholder="1e-4, 3e-4, 1e-3" value={inputs.learning_rate || ''} onChange={e => edit('learning_rate', e.target.value)} disabled={disabled || busy} />}
      <TextControl label={t('train.summary.steps')} placeholder="100, 300" value={inputs.total_steps || ''} onChange={e => edit('total_steps', e.target.value)} disabled={disabled || busy} />
      <TextControl label={t('train.sweep.seeds')} hint={t('train.sweep.seedsHint')} placeholder="1, 2, 3" value={inputs.initialization_seed || ''} onChange={e => edit('initialization_seed', e.target.value)} disabled={disabled || busy} />
    </div>
    {!allowLearningRate && <p className="muted">{t('train.sweep.pinnedRate')}</p>}
    {grid.error && <p role="alert" className="training-sweep-error">{grid.error}</p>}
    <div data-ui="actions">
      <Button type="button" onClick={() => void check()} disabled={disabled || busy || trials < 2 || !!grid.error}>
        {trials < 2 ? t('train.sweep.addValues') : t('train.sweep.check', { count: trials })}
      </Button>
      {plan && <Button type="button" variant="primary" onClick={() => void launch()} disabled={disabled || busy || !plan.ready || stale}>{t('train.sweep.start', { count: plan.trials.length })}</Button>}
    </div>
    {error && <Notice tone="error" role="alert">{error}</Notice>}
    {plan && <div className="training-sweep-plan" aria-live="polite">
      {stale && <Notice tone="caution" role="status">{t('train.sweep.stale')}</Notice>}
      {!stale && !plan.ready && <Notice tone="caution" role="status">{t('train.sweep.blocked')}</Notice>}
      {!stale && plan.ready && <Notice tone="success" role="status">{plan.total_steps ? t('train.sweep.readySteps', { count: plan.trials.length, steps: plan.total_steps }) : t('train.sweep.ready', { count: plan.trials.length })} {plan.execution_mode === 'worker' ? t('train.sweep.workerNote') : t('train.sweep.syntheticNote')}</Notice>}
      <div className="table-scroll" tabIndex={0}><RecordTable>
        <thead><tr><th>{t('train.col.run')}</th><th>{t('train.sweep.readyCol')}</th><th>{t('train.summary.steps')}</th><th>{t('train.sweep.problems')}</th></tr></thead>
        <tbody>{plan.trials.map(trial => <tr key={trial.index}>
          <td>{trial.label}</td>
          <td><Badge tone={trial.status === 'approved' ? 'success' : 'caution'}>{trial.status === 'approved' ? t('train.sweep.readyBadge') : t('train.sweep.blockedBadge')}</Badge></td>
          <td>{trial.steps ?? t('common.unknown')}</td>
          <td>{trial.problems.length ? <ul className="training-sweep-problems">{trial.problems.map(problem => <li key={problem}>{problem}</li>)}</ul> : t('common.none')}</td>
        </tr>)}</tbody>
      </RecordTable></div>
    </div>}
  </Disclosure>;
}
