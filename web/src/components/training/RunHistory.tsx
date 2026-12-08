import { Badge, Button, Checkbox, Disclosure, RecordTable, StatusBadge } from '../ui';
import { EmptyState } from '../Feedback';
import { Identifier } from '../Identifier';
import { LineChart } from '../Charts';
import { DataInspector } from '../DataInspector';
import { trainingMethodLabel, type DatasetRevision, type ModelVersion, type TrainingRun } from '../../api/training';
import { formatDuration } from '../../api/first-run';
import { VERDICT_TONE, bestRunsByData, loss } from '../run-detail/training-report-data';
import type { MessageKey } from '../../i18n';
import { Trophy } from 'lucide-react';
import { evidenceTitle } from '../../api/evidence-label';
import { useFunTitle } from '../delight/useFun';
import { t } from '../../i18n';

export function RunHistory({ runs, models = [], datasets = [], selectedId, comparisonIds, onComparisonChange, compared, compareBlocked, runLabel, runHref, onInspect, onMonitor }: {
  runs: TrainingRun[]; models?: ModelVersion[]; datasets?: DatasetRevision[]; selectedId?: string; comparisonIds: string; onComparisonChange(value: string): void; compared: TrainingRun[]; compareBlocked: string[];
  runLabel(id: string): string; runHref(run: TrainingRun): string; onInspect(run: TrainingRun): void; onMonitor(run: TrainingRun): void;
}) {
  const funTitle = useFunTitle();
  const chosen = comparisonIds.split(',').filter(Boolean);
  const best = bestRunsByData(runs);
  const modelName = (id: number | null) => models.find(item => item.id === id)?.model_name;
  const dataName = (id: number | null) => {
    const revision = datasets.find(item => item.id === id);
    return revision ? t('report.revisionShort', { name: revision.dataset_name || t('train.form.datasetVersion'), revision: revision.revision_no }) : undefined;
  };
  if (!runs.length) return <EmptyState title={funTitle(t('train.history.empty'), 'fun.empty.runs')} description={t('train.history.emptyHint')} layout="centered" />;
  return <>
    <div className="table-scroll" tabIndex={0}>
      <RecordTable>
        <thead><tr><th>{t('train.col.run')}</th><th>{t('report.col.trainedOn')}</th><th>{t('train.col.status')}</th><th>{t('report.col.result')}</th><th>{t('report.col.time')}</th><th>{t('train.col.progress')}</th></tr></thead>
        <tbody>{runs.map(r => <tr key={r.run_id} className={selectedId === r.run_id ? 'training-selected-row' : undefined}>
          <td>
            <div className="training-run-cell"><a href={runHref(r)}>{runLabel(r.run_id)}</a> <Identifier value={r.run_id} label={t('train.details.runId')} /></div>
            <div data-ui="actions"><Button type="button" variant="quiet" size="sm" onClick={() => onInspect(r)}>{t('train.history.inspect')}</Button><Button type="button" variant="quiet" size="sm" onClick={() => onMonitor(r)}>{t('train.history.monitor')}</Button>
              <Checkbox label={t('train.history.compareThis')} checked={chosen.includes(r.run_id)} onChange={e => onComparisonChange(e.target.checked ? [...chosen.slice(-1), r.run_id].join(',') : chosen.filter(id => id !== r.run_id).join(','))} /></div>
          </td>
          <td><div className="training-run-cell">{modelName(r.base_model_version) ?? trainingMethodLabel(r.recipe_type)}</div>
            <small className="muted">{[modelName(r.base_model_version) ? trainingMethodLabel(r.recipe_type) : null, dataName(r.dataset_revision)].filter(Boolean).join(' · ')}</small></td>
          <td><StatusBadge status={r.status} /><small className="muted" title={r.execution_evidence?.source}>{evidenceTitle(r.execution_evidence?.level)}</small></td>
          <td><div className="training-result-cell">
            {r.outcome && r.outcome.verdict !== 'in_progress' && <Badge tone={VERDICT_TONE[r.outcome.verdict]}>{t(`report.short.${r.outcome.verdict}` as MessageKey)}</Badge>}
            {best.has(r.run_id) && <Badge tone="success" title={t('report.bestOnDataHint')}><Trophy size={12} aria-hidden="true" />{t('report.bestOnData')}</Badge>}
          </div>
            <small className="muted">{typeof r.outcome?.best_validation_loss === 'number' ? t('report.valLossShort', { loss: loss(r.outcome.best_validation_loss) }) : r.latest_loss === null ? t('common.notReported') : t('report.trainLossShort', { loss: loss(r.latest_loss) })}</small></td>
          <td className="training-time-cell">{typeof r.outcome?.duration_seconds === 'number' ? formatDuration(r.outcome.duration_seconds * 1000) : '—'}</td>
          <td><progress value={r.current_step} max={r.total_steps || 1} aria-label={t('train.progressOf', { name: runLabel(r.run_id) })} /> <small>{r.current_step} / {r.total_steps}</small></td>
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
