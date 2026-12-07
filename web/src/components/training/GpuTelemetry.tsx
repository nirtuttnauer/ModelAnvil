import { RecordTable } from '../ui';
import {
  NOT_REPORTED, measuredAt, mebibytes, missingReasons, optimizationSummary, telemetryCell, telemetryRows,
  type OptimizationProfile, type TelemetryMetric,
} from '../../api/training-telemetry';
import { t } from '../../i18n';

const fixed = (digits: number) => (value: number) => value.toFixed(digits);

/** Latest measured accelerator steps with their measurement times; missing values say why and are never estimated. */
export function GpuTelemetry({ metrics, profile }: { metrics?: TelemetryMetric[]; profile?: OptimizationProfile | null }) {
  const rows = telemetryRows(metrics);
  const summary = optimizationSummary(profile);
  if (!rows.length && !summary) return null;
  const reasons = missingReasons(rows);
  return <div className="training-telemetry">
    {summary && <p><strong>{t('train.gpu.profile')}</strong> {summary}</p>}
    {rows.length > 0 && <div className="table-scroll" tabIndex={0}><RecordTable>
      <caption>{t('train.gpu.caption', { count: rows.length })}</caption>
      <thead><tr><th>{t('train.gpu.step')}</th><th>{t('train.gpu.trainingLoss')}</th><th>{t('train.gpu.validationLoss')}</th><th>{t('train.gpu.gradientNorm')}</th><th>{t('train.gpu.tokensPerSecond')}</th><th>{t('train.gpu.memory')}</th><th>{t('train.gpu.utilization')}</th><th>{t('train.gpu.params')}</th></tr></thead>
      <tbody>{rows.map(m => <tr key={m.step}>
        <td>{m.step}<br /><small className="muted"><time dateTime={m.measured_at}>{measuredAt(m.measured_at)}</time></small></td>
        <td>{telemetryCell(m, 'loss', fixed(6))}</td>
        <td>{telemetryCell(m, 'validation_loss', fixed(6))}{m.validation_prediction_tokens == null ? '' : <><br /><small className="muted">{t('train.gpu.predictionTokens', { count: m.validation_prediction_tokens })}</small></>}</td>
        <td>{telemetryCell(m, 'gradient_norm', fixed(4))}</td>
        <td>{telemetryCell(m, 'tokens_per_second', fixed(2))}{m.training_pairs == null ? '' : <><br /><small className="muted">{t('train.gpu.supervisedTokens', { count: m.training_pairs })}{m.padding_positions ? `, ${t('train.gpu.padding', { count: m.padding_positions })}` : ''}</small></>}</td>
        <td>{telemetryCell(m, 'gpu_allocated_bytes', mebibytes)} / {telemetryCell(m, 'peak_allocated_bytes', mebibytes)} / {telemetryCell(m, 'peak_reserved_bytes', mebibytes)}</td>
        <td>{telemetryCell(m, 'gpu_utilization_percent', value => `${value}%`)}</td>
        <td>{m.trainable_parameters?.toLocaleString() ?? NOT_REPORTED} / {m.total_parameters?.toLocaleString() ?? NOT_REPORTED}</td>
      </tr>)}</tbody>
    </RecordTable></div>}
    {reasons.map(item => <p key={item.reason} className="muted"><small>{item.metrics.join(', ')}: {item.reason}</small></p>)}
  </div>;
}
