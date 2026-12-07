import { ArrowDownRight, ArrowUpRight, Minus } from 'lucide-react';
import { Badge, RecordTable, Section } from '../ui';
import { HEADLINE_LABELS, SCORER_LABELS, confusionGrid, deltaTone, percent, reportTiles, signedPoints, type TaskReport } from '../../api/task-report';
import '../task-report.css';
import { t, tp } from '../../i18n';

/** Before/after numbers for one comparison: the task's headline metric, what changed, and per-label detail for classifiers. */
export function TaskReportView({ report }: { report: TaskReport }) {
  const tone = deltaTone(report.delta);
  const Arrow = tone === 'success' ? ArrowUpRight : tone === 'error' ? ArrowDownRight : Minus;
  const tiles = reportTiles(report);
  const grid = report.candidate.confusion ? confusionGrid(report.candidate.confusion) : null;
  const baseLabels = new Map((report.baseline?.per_label ?? []).map(item => [item.label, item]));
  return <Section level={3} title={t('report.title')} description={tp('report.scoredWith', report.cases, { scorer: SCORER_LABELS[report.scorer_type] })}>
    <div className="task-report">
      <div className={`task-report-hero task-report-${tone}`}>
        <span className="task-report-hero-label">{HEADLINE_LABELS[report.headline]}</span>
        <div className="task-report-hero-values">
          <span className="task-report-before">{percent(report.baseline?.[report.headline] as number | null | undefined)}</span>
          <Arrow size={20} aria-hidden="true" />
          <strong>{percent(report.candidate[report.headline] as number | null)}</strong>
        </div>
        <Badge tone={tone}>{signedPoints(report.delta)}</Badge>
      </div>
      <dl className="task-report-tiles">
        {tiles.slice(1).map(tile => <div key={tile.key}><dt>{tile.label}</dt><dd><span className="muted">{percent(tile.before)}</span> → <strong>{percent(tile.after)}</strong></dd></div>)}
        {report.baseline && <div><dt>{t('eval.cases')}</dt><dd><span className="task-report-up">{t('report.better', { count: String(report.changes.improved) })}</span> · <span className="task-report-down">{t('report.worse', { count: String(report.changes.regressed) })}</span> · {t('report.same', { count: String(report.changes.unchanged) })}</dd></div>}
      </dl>
    </div>
    {report.candidate.per_label && <div className="task-report-labels">
      <div className="table-scroll" tabIndex={0}><RecordTable><caption>{t('report.perLabel')}</caption>
        <thead><tr><th>{t('report.label')}</th><th>{t('report.precision')}</th><th>{t('report.recall')}</th><th>F1</th><th>{t('eval.cases')}</th></tr></thead>
        <tbody>{report.candidate.per_label.map(item => { const base = baseLabels.get(item.label); return <tr key={item.label}>
          <td>{item.label}</td>
          <td>{percent(item.precision)}{base && <span className="muted"> ({percent(base.precision)})</span>}</td>
          <td>{percent(item.recall)}{base && <span className="muted"> ({percent(base.recall)})</span>}</td>
          <td><strong>{percent(item.f1)}</strong>{base && <span className="muted"> ({percent(base.f1)})</span>}</td>
          <td>{item.support}</td></tr>; })}</tbody>
      </RecordTable></div>
      {grid && report.candidate.confusion && <figure className="task-report-confusion">
        <figcaption>{t('report.confusion')}</figcaption>
        <table>
          <thead><tr><th scope="col"><span className="task-report-sr">{t('report.expected')}</span></th>{grid.columns.map(column => <th key={column} scope="col">{column}</th>)}</tr></thead>
          <tbody>{grid.rows.map(row => <tr key={row}><th scope="row">{row}</th>{grid.columns.map(column => {
            const count = report.candidate.confusion![row][column] ?? 0;
            return <td key={column} className={row === column ? 'task-report-diagonal' : count ? 'task-report-miss' : ''} style={{ ['--cell-strength' as string]: String(count / grid.max) }}>{count}</td>;
          })}</tr>)}</tbody>
        </table>
      </figure>}
    </div>}
  </Section>;
}
