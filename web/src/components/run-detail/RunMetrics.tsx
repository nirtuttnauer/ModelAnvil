import { Button, Disclosure, RecordTable } from '../ui';
import { DataInspector, DataValue } from '../shared/DataInspector';
import { BarChart, ChartPanel, LineChart } from '../shared/Charts';
import type { RunKind } from '../../api/runs';
import type { RunDetail } from '../../api/run-detail';
import { t } from '../../i18n';

/** Recorded metrics for one run: the loss chart (training) or measurement bars (evaluation), then the bounded table. */
export function RunMetrics({ kind, detail, busy, fullMetrics, historyError, onLoadHistory, open = kind === 'training' }: {
  open?: boolean; kind: RunKind; detail: RunDetail; busy: boolean; fullMetrics: Record<string, unknown>[] | null; historyError: string; onLoadHistory(): void;
}) {
  const rows = detail.metrics.rows;
  return <Disclosure summary={t('run.metrics', { count: detail.metrics.total })} variant="card" open={open && detail.metrics.total > 0}>
    {kind === 'training' && rows.length > 0 && <ChartPanel title={t('run.recordedLoss')} description={t('run.recordedLossHint', { level: detail.evidence?.level ?? t('common.notReported') })}>
      <LineChart series={[
        { name: t('train.gpu.trainingLoss'), points: rows.flatMap(row => typeof row.step === 'number' && typeof row.loss === 'number' ? [{ x: row.step, y: row.loss }] : []) },
        { name: t('train.gpu.validationLoss'), points: rows.flatMap(row => typeof row.step === 'number' && typeof row.validation_loss === 'number' ? [{ x: row.step, y: row.validation_loss }] : []) },
      ].filter(series => series.points.length)} yLabel={t('train.current.loss')} />
    </ChartPanel>}
    {kind === 'evaluation' && rows.length > 0 && <ChartPanel title={t('run.evalMeasurements')} description={t('run.evalMeasurementsHint')}>
      <BarChart data={rows.filter(row => typeof row.value === 'number').map(row => ({ label: String(row.key || t('run.metric')), value: Number(row.value) }))} />
    </ChartPanel>}
    {detail.metrics.truncated && <p className="runs-hint">{t('run.metricsTruncated', { shown: rows.length, total: detail.metrics.total })}</p>}
    {kind === 'training' && detail.metrics.truncated && <div data-ui="actions"><Button type="button" disabled={busy} onClick={onLoadHistory}>{t('run.fullHistory')}</Button></div>}
    {historyError && <p role="alert" className="error-text">{historyError}</p>}
    {fullMetrics && <Disclosure summary={t('run.fullHistoryCount', { count: fullMetrics.length })} variant="quiet" open><DataInspector value={fullMetrics} /></Disclosure>}
    {detail.metrics.total === 0 ? <p className="muted">{t('run.noMetrics')}</p> : (
      <div className="table-scroll" tabIndex={0}>
        <RecordTable>
          <thead><tr><th scope="col">{kind === 'training' ? t('run.step') : t('run.metric')}</th><th scope="col">{kind === 'training' ? t('train.current.loss') : t('run.value')}</th><th scope="col">{t('run.otherValues')}</th></tr></thead>
          <tbody>
            {rows.map((row, index) => {
              const rest = Object.entries(row).filter(([key]) => key !== 'step' && key !== 'loss');
              return (
                <tr key={`${String(row.step ?? index)}-${index}`}>
                  <td><DataValue value={kind === 'training' ? row.step ?? '—' : row.key ?? '—'} /></td>
                  <td>{kind === 'training' ? typeof row.loss === 'number' ? row.loss.toFixed(6) : t('common.notReported') : <DataValue value={row.value ?? t('common.notReported')} />}</td>
                  <td>{rest.length === 0 ? '—' : <DataValue value={Object.fromEntries(rest)} />}</td>
                </tr>
              );
            })}
          </tbody>
        </RecordTable>
      </div>
    )}
  </Disclosure>;
}
