import { Button, Checkbox, Disclosure, RecordTable, StatusBadge } from '../ui';
import { EmptyState } from '../Feedback';
import { Identifier } from '../Identifier';
import { LineChart } from '../Charts';
import { DataInspector } from '../DataInspector';
import { trainingMethodLabel, type TrainingRun } from '../../api/training';
import { evidenceTitle } from '../../api/evidence-label';
import { useFunTitle } from '../delight/useFun';
import { t } from '../../i18n';

export function RunHistory({ runs, selectedId, comparisonIds, onComparisonChange, compared, compareBlocked, runLabel, runHref, onInspect, onMonitor }: {
  runs: TrainingRun[]; selectedId?: string; comparisonIds: string; onComparisonChange(value: string): void; compared: TrainingRun[]; compareBlocked: string[];
  runLabel(id: string): string; runHref(run: TrainingRun): string; onInspect(run: TrainingRun): void; onMonitor(run: TrainingRun): void;
}) {
  const funTitle = useFunTitle();
  const chosen = comparisonIds.split(',').filter(Boolean);
  if (!runs.length) return <EmptyState title={funTitle(t('train.history.empty'), 'fun.empty.runs')} description={t('train.history.emptyHint')} layout="centered" />;
  return <>
    <div className="table-scroll" tabIndex={0}>
      <RecordTable>
        <thead><tr><th>{t('train.col.run')}</th><th>{t('train.details.method')}</th><th>{t('train.col.status')}</th><th>{t('train.col.progress')}</th><th>{t('train.current.loss')}</th><th>{t('train.col.checkpoints')}</th></tr></thead>
        <tbody>{runs.map(r => <tr key={r.run_id} className={selectedId === r.run_id ? 'training-selected-row' : undefined}>
          <td>
            <div className="training-run-cell"><a href={runHref(r)}>{runLabel(r.run_id)}</a> <Identifier value={r.run_id} label={t('train.details.runId')} /></div>
            <div data-ui="actions"><Button type="button" variant="quiet" size="sm" onClick={() => onInspect(r)}>{t('train.history.inspect')}</Button><Button type="button" variant="quiet" size="sm" onClick={() => onMonitor(r)}>{t('train.history.monitor')}</Button>
              <Checkbox label={t('train.history.compareThis')} checked={chosen.includes(r.run_id)} onChange={e => onComparisonChange(e.target.checked ? [...chosen.slice(-1), r.run_id].join(',') : chosen.filter(id => id !== r.run_id).join(','))} /></div>
          </td>
          <td>{trainingMethodLabel(r.recipe_type)}</td>
          <td><StatusBadge status={r.status} /><small className="muted" title={r.execution_evidence?.source}>{evidenceTitle(r.execution_evidence?.level)}</small></td>
          <td><progress value={r.current_step} max={r.total_steps || 1} aria-label={t('train.progressOf', { name: runLabel(r.run_id) })} /> <small>{r.current_step} / {r.total_steps}</small></td>
          <td>{r.latest_loss === null ? t('common.notReported') : r.latest_loss.toFixed(4)}</td>
          <td>{r.checkpoints.length}</td>
        </tr>)}</tbody>
      </RecordTable>
    </div>
    <Disclosure summary={t('train.history.compareTwo')} variant="card">
      <p className="muted">{t('train.history.compareHint')}</p>
      {compareBlocked.map(reason => <p key={reason} role="status">{reason}</p>)}
      {compared.map(run => <Disclosure key={run.run_id} summary={`${runLabel(run.run_id)} · ${trainingMethodLabel(run.recipe_type)}`} variant="quiet"><Identifier value={run.run_id} label={t('train.details.runId')} display="code" /><DataInspector value={run.runtime} /></Disclosure>)}
      {!compareBlocked.length && compared.length > 0 && <LineChart series={compared.flatMap(run => [{ name: t('train.history.seriesTraining', { name: runLabel(run.run_id) }), points: (run.metrics_log || []).map(row => ({ x: row.step, y: row.loss })) }, { name: t('train.history.seriesValidation', { name: runLabel(run.run_id) }), points: (run.metrics_log || []).flatMap(row => typeof row.validation_loss === 'number' ? [{ x: row.step, y: row.validation_loss! }] : []) }])} yLabel={t('train.history.comparableLoss')} />}
    </Disclosure>
  </>;
}
