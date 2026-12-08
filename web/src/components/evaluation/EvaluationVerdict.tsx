import type { ReactNode } from 'react';
import { AlertTriangle, CheckCircle2, CircleDashed, Equal, Hourglass, Shuffle, TrendingDown, TrendingUp, XCircle, type LucideIcon } from 'lucide-react';
import { Card, Stat, StatRow } from '../ui';
import { t, tp, type MessageKey } from '../../i18n';
import { isShare, type EvaluationSummary, type EvaluationVerdict as Verdict } from './evaluation-summary';
import './evaluation-verdict.css';

const ICON: Record<Verdict, LucideIcon> = {
  better: TrendingUp, slightly_better: TrendingUp, same: Equal, slightly_worse: TrendingDown, worse: TrendingDown, mixed: Shuffle,
  incomplete: AlertTriangle, no_baseline: CircleDashed, running: Hourglass, not_started: CircleDashed, failed: XCircle,
};
const STAT_TONE = { success: 'success', caution: 'caution', error: 'error' } as const;

/** Formats scores of one comparison the same way: shares as whole percentages, other scores to three places. */
export function scoreFormat(summary: Pick<EvaluationSummary, 'candidate' | 'baseline' | 'slices'>) {
  const share = isShare([summary.candidate, summary.baseline, ...summary.slices.flatMap(s => [s.candidate, s.baseline])]);
  const score = (value: number | null) => value === null ? t('common.notReported') : share ? `${Math.round(value * 100)}%` : value.toFixed(3);
  const change = (value: number | null) => {
    if (value === null) return t('common.notReported');
    const amount = share ? Math.round(value * 100) : Number(value.toFixed(3));
    const sign = amount > 0 ? '+' : amount < 0 ? '−' : '±';
    return share ? t('evs.points', { change: `${sign}${Math.abs(amount)}` }) : `${sign}${Math.abs(amount)}`;
  };
  return { share, score, change };
}

export function metricName(key: string | null): string {
  if (!key) return t('evs.metric.score');
  const label = t(`evs.metric.${key}` as MessageKey);
  return label.startsWith('evs.metric.') ? key.replaceAll('_', ' ') : label;
}

/** The headline of an evaluation: one verdict, the numbers behind it and, when recorded, the change in each group of cases. */
export function EvaluationVerdict({ summary, candidateName, baselineName, compact = false, actions, headingLevel = 3 }: {
  summary: EvaluationSummary; candidateName: string; baselineName: string; compact?: boolean; actions?: ReactNode; headingLevel?: 3 | 4;
}) {
  const { score, change } = scoreFormat(summary);
  const Icon = summary.verdict === 'better' ? CheckCircle2 : ICON[summary.verdict];
  const values = {
    candidate: candidateName, baseline: baselineName, metric: metricName(summary.metric),
    score: score(summary.candidate), base: score(summary.baseline), change: change(summary.delta),
    recorded: String(summary.recorded ?? 0), total: String(summary.total ?? '?'),
  };
  const Heading = headingLevel === 3 ? 'h3' : 'h4';
  const compared = summary.slices.filter(s => s.delta !== null).length;
  const showStats = summary.candidate !== null && !compact;
  const showSlices = summary.slices.length > 1 && !['running', 'not_started', 'failed'].includes(summary.verdict);
  const scale = Math.max(1, ...summary.slices.flatMap(s => [s.candidate, s.baseline ?? 0]));
  const at = (value: number) => `${Math.max(0, Math.min(100, (value / scale) * 100))}%`;

  return <div className="eval-verdict-block" data-compact={compact || undefined}>
    <Card as="div" padded className="eval-verdict" data-verdict-tone={summary.tone}>
      <span className="eval-verdict-icon" aria-hidden="true"><Icon size={compact ? 18 : 22} /></span>
      <div className="eval-verdict-body">
        <Heading>{t(`evs.verdict.${summary.verdict}` as MessageKey, values)}</Heading>
        <p>{t(`evs.verdict.${summary.verdict}.body` as MessageKey, values)}
          {compared > 1 && summary.verdict !== 'incomplete' && <> {t(summary.worse ? 'evs.groupsLine' : 'evs.groupsLineNone', { better: String(summary.better), worse: String(summary.worse), count: String(compared) })}</>}</p>
        {actions && <div className="eval-verdict-actions">{actions}</div>}
      </div>
    </Card>
    {showStats && <StatRow className="eval-verdict-stats">
      <Stat label={candidateName} value={score(summary.candidate)} hint={metricName(summary.metric)} />
      <Stat label={baselineName} value={score(summary.baseline)} hint={summary.baseline === null ? t('evs.noStartingScore') : metricName(summary.metric)} />
      <Stat label={t('evs.change')} value={change(summary.delta)} tone={summary.delta === null || summary.withinNoise || summary.verdict === 'incomplete' ? undefined : STAT_TONE[summary.delta > 0 ? 'success' : 'error']}
        hint={summary.delta === null ? undefined : summary.withinNoise ? t('evs.withinMargin') : t('evs.clearChange')} />
      <Stat label={t('evs.cases')} value={summary.total ? t('evs.casesOf', values) : String(summary.recorded ?? t('common.notReported'))}
        tone={summary.verdict === 'incomplete' ? 'caution' : undefined} hint={summary.verdict === 'incomplete' ? t('evs.casesShort') : undefined} />
    </StatRow>}
    {showSlices && <Card as="div" padded className="eval-slices">
      <div className="eval-slices-head">
        <Heading className="eval-slices-title">{t('evs.byGroup')}</Heading>
        <span className="eval-slices-legend" aria-hidden="true"><span data-dot="baseline" />{baselineName}<span data-dot="candidate" />{candidateName}</span>
      </div>
      <ul className="eval-slices-list">{summary.slices.slice(0, compact ? 4 : 12).map(row => {
        const direction = row.delta === null ? 'none' : row.withinNoise ? 'flat' : row.delta > 0 ? 'up' : 'down';
        const low = Math.min(row.candidate, row.baseline ?? row.candidate), high = Math.max(row.candidate, row.baseline ?? row.candidate);
        return <li key={row.slice} data-direction={direction}>
          <span className="eval-slice-name"><strong>{row.slice}</strong><small>{tp('evs.caseCount', row.samples)}</small></span>
          <span className="eval-slice-track" role="img" aria-label={t('evs.sliceLabel', { slice: row.slice, score: score(row.candidate), base: score(row.baseline) })}>
            <span className="eval-slice-span" style={{ insetInlineStart: at(low), inlineSize: `calc(${at(high)} - ${at(low)})` }} />
            {row.baseline !== null && <span className="eval-slice-dot" data-dot="baseline" style={{ insetInlineStart: at(row.baseline) }} />}
            <span className="eval-slice-dot" data-dot="candidate" style={{ insetInlineStart: at(row.candidate) }} />
          </span>
          <span className="eval-slice-score">{score(row.candidate)}</span>
          <span className="eval-slice-change">{row.delta === null ? t('evs.noStartingScoreShort') : change(row.delta)}</span>
        </li>;
      })}</ul>
    </Card>}
  </div>;
}
