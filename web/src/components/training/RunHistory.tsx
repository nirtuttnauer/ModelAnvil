import { shownModel } from '../../api/model-names';
import { Badge, Button, Disclosure, RecordTable, StatusBadge, TextControl } from '../ui';
import { EmptyState } from '../shared/Feedback';
import { Identifier } from '../shared/Identifier';
import { LineChart } from '../shared/Charts';
import { DataInspector } from '../shared/DataInspector';
import { trainingMethodLabel, type DatasetRevision, type ModelVersion, type TrainingRun } from '../../api/training';
import { formatDuration } from '../../api/first-run';
import { VERDICT_TONE, bestRunsByData, loss } from '../run-detail/training-report-data';
import type { MessageKey } from '../../i18n';
import { Activity, PanelRight, Trophy } from 'lucide-react';
import { evidenceTitle } from '../../api/evidence-label';
import { useFunTitle } from '../delight/useFun';
import { useState } from 'react';
import { filterRuns } from '../../api/run-filter';
import { statusLabel } from '../../api/status';
import { t } from '../../i18n';
import { madeName } from '../../api/made-names';

export function RunHistory({ runs, models = [], datasets = [], selectedId, comparisonIds, onComparisonChange, compared, compareBlocked, runLabel, runHref, onInspect, onMonitor }: {
  runs: TrainingRun[]; models?: ModelVersion[]; datasets?: DatasetRevision[]; selectedId?: string; comparisonIds: string; onComparisonChange(value: string): void; compared: TrainingRun[]; compareBlocked: string[];
  runLabel(id: string): string; runHref(run: TrainingRun): string; onInspect(run: TrainingRun): void; onMonitor(run: TrainingRun): void;
}) {
  const funTitle = useFunTitle();
  const [query, setQuery] = useState('');
  const chosen = comparisonIds.split(',').filter(Boolean);
  const best = bestRunsByData(runs);
  const modelName = (id: number | null) => { const found = models.find(item => item.id === id); return found && shownModel(found); };
  const dataName = (id: number | null) => {
    const revision = datasets.find(item => item.id === id);
    return revision ? t('report.revisionShort', { name: madeName(revision.dataset_name ?? '') || t('train.form.datasetVersion'), revision: revision.revision_no }) : undefined;
  };
  if (!runs.length) return <EmptyState kind="runs" title={funTitle(t('train.history.empty'), 'fun.empty.runs')} description={t('train.history.emptyHint')} layout="centered" />;
  const shown = filterRuns(runs, query, run => [runLabel(run.run_id), run.run_id, trainingMethodLabel(run.recipe_type), statusLabel(run.status),
    modelName(run.base_model_version), dataName(run.dataset_revision)]);
  return <>
    <div className="run-history-filter"><TextControl type="search" label={t('train.history.search')} value={query} onChange={event => setQuery(event.target.value)} />
      <span className="muted" role="status">{t('train.history.showingRuns', { shown: String(shown.length), total: String(runs.length) })}</span></div>
    {!shown.length && <p className="muted" role="status">{t('train.history.noMatch')}</p>}
    {/* One scannable line per run, like an issue list: compare tick, name over what it trained, then status, verdict, time and steps. Row actions are icon buttons. */}
    <div className="table-scroll run-history" tabIndex={0}>
      <RecordTable density="compact">
        <thead><tr><th><span className="sr-only">{t('train.col.compare')}</span></th><th>{t('train.col.run')}</th><th>{t('train.col.status')}</th><th>{t('report.col.result')}</th><th>{t('report.col.time')}</th><th>{t('train.col.progress')}</th><th><span className="sr-only">{t('train.col.actions')}</span></th></tr></thead>
        <tbody>{shown.map(r => {
          const name = runLabel(r.run_id);
          const trainedOn = [modelName(r.base_model_version), trainingMethodLabel(r.recipe_type), dataName(r.dataset_revision)].filter(Boolean).join(' · ');
          return <tr key={r.run_id} className={selectedId === r.run_id ? 'training-selected-row' : undefined}>
          <td className="run-history-pick"><input type="checkbox" aria-label={`${t('train.history.compareThis')}: ${name}`} title={t('train.history.compareThis')} checked={chosen.includes(r.run_id)} onChange={e => onComparisonChange(e.target.checked ? [...chosen.slice(-1), r.run_id].join(',') : chosen.filter(id => id !== r.run_id).join(','))} /></td>
          <td className="run-history-name">
            <div className="training-run-cell"><a href={runHref(r)}>{name}</a> <Identifier value={r.run_id} label={t('train.details.runId')} /></div>
            <small className="muted">{trainedOn}</small>
          </td>
          <td><span title={[evidenceTitle(r.execution_evidence?.level), r.execution_evidence?.source].filter(Boolean).join(' · ')}><StatusBadge status={r.status} /></span></td>
          <td><div className="training-result-cell">
            {r.outcome && r.outcome.verdict !== 'in_progress' && <Badge tone={VERDICT_TONE[r.outcome.verdict]}>{t(`report.short.${r.outcome.verdict}` as MessageKey)}</Badge>}
            {best.has(r.run_id) && <Badge tone="success" title={t('report.bestOnDataHint')}><Trophy size={12} aria-hidden="true" />{t('report.bestOnData')}</Badge>}
            <small className="muted">{typeof r.outcome?.best_validation_loss === 'number' ? t('report.valLossShort', { loss: loss(r.outcome.best_validation_loss) }) : r.latest_loss === null ? t('common.notReported') : t('report.trainLossShort', { loss: loss(r.latest_loss) })}</small>
          </div></td>
          <td className="training-time-cell">{typeof r.outcome?.duration_seconds === 'number' ? formatDuration(r.outcome.duration_seconds * 1000) : '—'}</td>
          <td><div className="run-history-steps"><progress value={r.current_step} max={r.total_steps || 1} aria-label={t('train.progressOf', { name })} /><small>{r.current_step} / {r.total_steps}</small></div></td>
          <td className="run-history-actions"><div className="run-history-buttons">
            <Button type="button" variant="quiet" size="sm" icon className="run-history-icon" aria-label={`${t('train.history.inspect')}`} title={t('train.history.inspect')} onClick={() => onInspect(r)}><PanelRight size={16} aria-hidden="true" /></Button>
            <Button type="button" variant="quiet" size="sm" icon className="run-history-icon" aria-label={`${t('train.history.monitor')}`} title={t('train.history.monitor')} onClick={() => onMonitor(r)}><Activity size={16} aria-hidden="true" /></Button>
          </div></td>
        </tr>;
        })}</tbody>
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
