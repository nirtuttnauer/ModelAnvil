import { Badge, Button, Card, RecordTable, Stat, StatRow, StatusBadge } from '../ui';
import { EmptyState } from '../shared/Feedback';
import { LineChart } from '../shared/Charts';
import { bestTrial, groupSweeps, sweepProgress, sweepTitle, trialScore } from '../../api/training-sweeps';
import type { TrainingRun } from '../../api/training';
import { t } from '../../i18n';

function loss(value: number | null) { return value === null ? t('train.sweeps.notYet') : value.toFixed(4); }

/** Every sweep with its trials side by side, the best finished trial marked, and the loss curves overlaid. */
export function SweepResults({ runs, runHref, onStart }: { runs: TrainingRun[]; runHref(run: TrainingRun): string; onStart(): void }) {
  const sweeps = groupSweeps(runs);
  if (!sweeps.length) return <EmptyState kind="runs" layout="centered" title={t('train.sweeps.empty')}
    description={t('train.sweeps.emptyHint')}
    action={<Button type="button" onClick={onStart}>{t('train.sweeps.plan')}</Button>} />;
  return <div className="training-sweeps">
    {sweeps.map(sweep => {
      const best = bestTrial(sweep);
      const progress = sweepProgress(sweep);
      const scored = sweep.trials.map(trial => trialScore(trial.run));
      const validation = scored.some(score => score.kind === 'validation');
      return <Card key={sweep.id} padded className="training-sweep-card" aria-labelledby={`sweep-${sweep.id}`}>
        <header className="training-sweep-header">
          <div><h3 id={`sweep-${sweep.id}`}>{sweepTitle(sweep.varied)}</h3>
            <small className="muted">{t('train.sweeps.meta', { count: sweep.trials.length, started: new Date(sweep.created_at).toLocaleString() })}</small></div>
          {best && <Badge tone="success">{t('train.sweeps.bestIs', { name: sweep.trials.find(trial => trial.run.run_id === best.run_id)?.tag.label ?? '' })}</Badge>}
        </header>
        <StatRow>
          <Stat label={t('train.sweeps.finished')} value={`${progress.finished} / ${sweep.trials.length}`} tone={progress.finished === sweep.trials.length ? 'success' : 'neutral'} />
          <Stat label={t('train.sweeps.trainingNow')} value={progress.active} />
          {progress.failed > 0 && <Stat label={t('train.sweeps.failed')} value={progress.failed} tone="error" />}
          <Stat label={validation ? t('train.sweeps.bestValidation') : t('train.sweeps.bestLoss')} value={best ? loss(trialScore(best).value) : t('train.sweeps.notYet')} />
        </StatRow>
        <div className="table-scroll" tabIndex={0}><RecordTable>
          <thead><tr><th>{t('train.col.run')}</th><th>{t('train.col.status')}</th><th>{t('train.col.progress')}</th><th>{t('train.gpu.trainingLoss')}</th>{validation && <th>{t('train.gpu.validationLoss')}</th>}</tr></thead>
          <tbody>{sweep.trials.map(({ run, tag }, index) => <tr key={run.run_id} className={best?.run_id === run.run_id ? 'training-sweep-best' : undefined}>
            <td><a href={runHref(run)}>{tag.label}</a>{best?.run_id === run.run_id && <> <Badge tone="success">{t('train.sweeps.best')}</Badge></>}</td>
            <td><StatusBadge status={run.status} /></td>
            <td><progress value={run.progress_step ?? run.current_step} max={run.total_steps || 1} aria-label={t('train.progressOf', { name: tag.label })} /> <small>{run.progress_step ?? run.current_step} / {run.total_steps}</small></td>
            <td>{loss(run.latest_loss)}</td>
            {validation && <td>{scored[index].kind === 'validation' ? loss(scored[index].value) : t('train.sweeps.notMeasured')}</td>}
          </tr>)}</tbody>
        </RecordTable></div>
        {sweep.trials.some(({ run }) => (run.metrics_log || []).length > 1) &&
          <LineChart yLabel={t('train.gpu.trainingLoss')} series={sweep.trials.map(({ run, tag }) => ({ name: tag.label, points: (run.metrics_log || []).map(row => ({ x: row.step, y: row.loss })) }))} />}
      </Card>;
    })}
  </div>;
}
