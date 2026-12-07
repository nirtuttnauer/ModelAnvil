import { Badge, Button, Card, RecordTable, Stat, StatRow, StatusBadge } from '../ui';
import { EmptyState } from '../Feedback';
import { LineChart } from '../Charts';
import { bestTrial, groupSweeps, sweepProgress, sweepTitle, trialScore } from '../../api/training-sweeps';
import type { TrainingRun } from '../../api/training';

function loss(value: number | null) { return value === null ? 'Not yet' : value.toFixed(4); }

/** Every sweep with its trials side by side, the best finished trial marked, and the loss curves overlaid. */
export function SweepResults({ runs, runHref, onStart }: { runs: TrainingRun[]; runHref(run: TrainingRun): string; onStart(): void }) {
  const sweeps = groupSweeps(runs);
  if (!sweeps.length) return <EmptyState layout="centered" title="No sweeps yet"
    description="A sweep trains several runs that differ in learning rate, steps or seed, then shows which one learned best. Start one from Advanced settings on the Configure tab."
    action={<Button type="button" onClick={onStart}>Plan a sweep</Button>} />;
  return <div className="training-sweeps">
    {sweeps.map(sweep => {
      const best = bestTrial(sweep);
      const progress = sweepProgress(sweep);
      const scored = sweep.trials.map(trial => trialScore(trial.run));
      const validation = scored.some(score => score.kind === 'validation');
      return <Card key={sweep.id} padded className="training-sweep-card" aria-labelledby={`sweep-${sweep.id}`}>
        <header className="training-sweep-header">
          <div><h3 id={`sweep-${sweep.id}`}>{sweepTitle(sweep.varied)}</h3>
            <small className="muted">{sweep.trials.length} runs · started {new Date(sweep.created_at).toLocaleString()}</small></div>
          {best && <Badge tone="success">Best: {sweep.trials.find(trial => trial.run.run_id === best.run_id)?.tag.label}</Badge>}
        </header>
        <StatRow>
          <Stat label="Finished" value={`${progress.finished} / ${sweep.trials.length}`} tone={progress.finished === sweep.trials.length ? 'success' : 'neutral'} />
          <Stat label="Training now" value={progress.active} />
          {progress.failed > 0 && <Stat label="Failed or cancelled" value={progress.failed} tone="error" />}
          <Stat label={validation ? 'Best validation loss' : 'Best loss'} value={best ? loss(trialScore(best).value) : 'Not yet'} />
        </StatRow>
        <div className="table-scroll" tabIndex={0}><RecordTable>
          <thead><tr><th>Run</th><th>Status</th><th>Progress</th><th>Training loss</th>{validation && <th>Validation loss</th>}</tr></thead>
          <tbody>{sweep.trials.map(({ run, tag }, index) => <tr key={run.run_id} className={best?.run_id === run.run_id ? 'training-sweep-best' : undefined}>
            <td><a href={runHref(run)}>{tag.label}</a>{best?.run_id === run.run_id && <> <Badge tone="success">Best</Badge></>}</td>
            <td><StatusBadge status={run.status} /></td>
            <td><progress value={run.progress_step ?? run.current_step} max={run.total_steps || 1} aria-label={`${tag.label} progress`} /> <small>{run.progress_step ?? run.current_step} / {run.total_steps}</small></td>
            <td>{loss(run.latest_loss)}</td>
            {validation && <td>{scored[index].kind === 'validation' ? loss(scored[index].value) : 'Not measured'}</td>}
          </tr>)}</tbody>
        </RecordTable></div>
        {sweep.trials.some(({ run }) => (run.metrics_log || []).length > 1) &&
          <LineChart yLabel="Training loss" series={sweep.trials.map(({ run, tag }) => ({ name: tag.label, points: (run.metrics_log || []).map(row => ({ x: row.step, y: row.loss })) }))} />}
      </Card>;
    })}
  </div>;
}
