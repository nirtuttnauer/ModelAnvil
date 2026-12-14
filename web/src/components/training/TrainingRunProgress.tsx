import { Button, Stat, StatRow, StatusBadge } from '../ui';
import { useEffect, useState } from 'react';
import { trainingLine } from '../../api/delight';
import { useFun } from '../delight/useFun';
import '../delight/delight.css';
import { trainingDuration, trainingProgress, type TrainingProgressRun } from '../../api/training-progress';
import { formatMoney, projectedCost } from '../../api/training-costs';
import { t } from '../../i18n';

export function TrainingRunProgress({ run, label = t('progress.title'), refreshedAt, refreshError, onRefresh, onCancel, cancelBusy = false }: {
  run: TrainingProgressRun; label?: string; refreshedAt: number; refreshError: string | null; onRefresh: () => void; onCancel?: () => void; cancelBusy?: boolean;
}) {
  const [now, setNow] = useState(Date.now());
  useEffect(() => { const timer = setInterval(() => setNow(Date.now()), 5000); return () => clearInterval(timer); }, []);
  const active = ['pending', 'running'].includes(run.status);
  const { fun } = useFun();
  const fresh = !refreshError && refreshedAt > 0 && (!active || now - refreshedAt <= 15000);
  const progress = trainingProgress(run, Math.max(now, Date.now()), fresh);
  const latestValidation = [...(run.metrics_log || [])].reverse().find(row => typeof row.validation_loss === 'number' && Number.isFinite(row.validation_loss))?.validation_loss;
  return <section className="training-progress" aria-label={t('progress.live')}>
    <header>
      <div><h2>{label}</h2><StatusBadge status={run.status} /><span className="training-progress-feed" role="status">{!fresh ? t('progress.interrupted') : active ? t('progress.liveRefresh') : t('progress.final')}</span></div>
      <div data-ui="actions">{onCancel && active && <Button type="button" size="sm" disabled={cancelBusy} onClick={onCancel}>{t('train.cancelRun')}</Button>}<Button type="button" variant="quiet" size="sm" onClick={onRefresh}>{t('progress.refresh')}</Button></div>
    </header>
    {fun && active && fresh && <p className="fun-line">{trainingLine(progress.percent, run.status, now)}</p>}
    {refreshError && <p role="alert">{t('progress.refreshError', { error: refreshError })}</p>}
    <div className="training-progress-bar"><strong>{progress.percent === null ? t('progress.notReported') : t('progress.percent', { percent: progress.percent })}</strong><span className="muted">{t('progress.stepsReported', { reported: progress.reported, total: progress.total || t('progress.unknownTotal') })}</span>
      {progress.total > 0 && <progress value={progress.reported} max={progress.total} aria-label={t('progress.completion')} />}
    </div>
    <p className="muted">{t('progress.committed', { count: progress.committed })}{progress.reported > progress.committed ? ` · ${t('progress.additional', { count: progress.reported - progress.committed })}` : ''}</p>
    <StatRow>
      <Stat label={t('progress.elapsed')} value={trainingDuration(progress.elapsed)} />
      <Stat label={t('progress.remaining')} value={progress.remainingLabel} />
      <Stat label={t('progress.latestTraining')} value={typeof run.latest_loss === 'number' && Number.isFinite(run.latest_loss) ? run.latest_loss.toFixed(4) : t('common.notReported')} />
      <Stat label={t('progress.latestValidation')} value={latestValidation == null ? t('common.notReported') : latestValidation.toFixed(4)} />
      {run.economics?.price && <Stat label={active ? t('train.cost.costSoFar') : t('train.cost.cost')} value={formatMoney(run.economics.cost, run.economics.currency)}
        hint={active && projectedCost(run.economics, progress.remaining) != null ? t('progress.costWhenDone', { cost: formatMoney(projectedCost(run.economics, progress.remaining), run.economics.currency) }) : t('train.cost.perHour', { price: formatMoney(run.economics.price.price_per_hour, run.economics.currency) })} />}
    </StatRow>
    {progress.remaining !== null && <p className="muted">{progress.basis}</p>}
    <p className="training-progress-updated muted">{refreshedAt > 0 ? t('progress.lastRefreshed', { time: new Date(refreshedAt).toLocaleTimeString() }) : t('progress.waiting')}</p>
  </section>;
}
