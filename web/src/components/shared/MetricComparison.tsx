import { RecordTable } from '../ui';
import { DataValue, dataLabel } from './DataInspector';
import { compareMetrics, type RecordedMetric } from './workbench-data';
import { interval } from '../evaluation/evaluation-summary';
import { t } from '../../i18n';
import './workbench-components.css';

function Measurement({ value }: { value: number | null | undefined }) {
  return typeof value === 'number' && Number.isFinite(value) ? <DataValue value={value} /> : <span className="wb-muted">{t('common.notReported')}</span>;
}
function Range({ value }: { value: unknown }) {
  const range = interval(value);
  return range ? <span className="wb-number"><DataValue value={range[0]} />–<DataValue value={range[1]} /></span> : <span className="wb-muted">—</span>;
}

/** Every recorded measurement, one row per measure and group, with the change from the starting model. */
export function MetricComparison({ metrics, baseline = [], candidateName = 'Candidate', baselineName = 'Baseline' }: {
  metrics: RecordedMetric[]; baseline?: RecordedMetric[]; candidateName?: string; baselineName?: string;
}) {
  const rows = compareMetrics(metrics, baseline);
  if (!rows.length) return <p className="wb-empty">{t('evs.table.empty')}</p>;
  const hasBaseline = rows.some(row => row.baseline);
  return <div className="metric-comparison">
    <p className="wb-muted">{t('evs.table.note')}</p>
    <div className="table-scroll" tabIndex={0} role="region" aria-label={t('evs.table.label')}><RecordTable>
      <caption className="wb-sr-only">{t('evs.table.label')}</caption>
      <thead><tr><th scope="col">{t('evs.table.measure')}</th><th scope="col">{candidateName}</th>{hasBaseline && <><th scope="col">{baselineName}</th><th scope="col">{t('evs.change')}</th></>}<th scope="col">{t('evs.table.cases')}</th><th scope="col">{t('evs.table.range')}</th></tr></thead>
      <tbody>{rows.map(row => <tr key={JSON.stringify([row.key, row.slice])}><th scope="row"><strong title={row.key}>{dataLabel(row.key)}</strong><small>{row.slice}</small></th>
        <td><Measurement value={row.candidate?.value} /></td>
        {hasBaseline && <><td><Measurement value={row.baseline?.value} /></td><td className="wb-number">{row.delta == null ? <span className="wb-muted">{row.candidate ? t('evs.noStartingScoreShort') : t('evs.table.onlyCandidate', { name: baselineName })}</span> : <span title={String(row.delta)}>{row.delta > 0 ? '+' : ''}{Number(row.delta.toPrecision(10))}</span>}</td></>}
        <td className="wb-number"><Measurement value={row.candidate?.sample_count ?? row.baseline?.sample_count} /></td>
        <td><Range value={row.candidate?.uncertainty_interval ?? row.baseline?.uncertainty_interval} /></td>
      </tr>)}</tbody>
    </RecordTable></div>
  </div>;
}
