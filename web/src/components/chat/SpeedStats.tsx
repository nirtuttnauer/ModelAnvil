import { t } from '../../i18n';
import { Clock, Gauge, Hash, Timer } from 'lucide-react';
import { Timing, formatRate, formatSeconds, speedStats } from '../../api/generation-stats';

/** One quiet line of live speed numbers under a reply. */
export function SpeedStats({ timing, completionTokens, totalSeconds, live }: { timing?: Timing; completionTokens?: number | null; totalSeconds?: number; live?: boolean }) {
  const stats = speedStats(timing, completionTokens);
  if (stats.firstTokenSeconds === null && !totalSeconds) return null;
  return <p className="chat-speed" data-live={live || undefined} aria-label={t('play.speed.label')}>
    {stats.tokensPerSecond !== null && <span title={stats.estimated ? t('play.speed.estimated') : t('play.speed.exact')}>
      <Gauge size={13} aria-hidden="true" /><strong>{stats.estimated ? '~' : ''}{formatRate(stats.tokensPerSecond)}</strong> {t('play.speed.unit')}</span>}
    {stats.firstTokenSeconds !== null && <span title={t('play.speed.firstHint')}><Timer size={13} aria-hidden="true" />{t('play.speed.first', { time: formatSeconds(stats.firstTokenSeconds) })}</span>}
    {stats.outputTokens !== null && <span><Hash size={13} aria-hidden="true" />{t('play.tokens', { count: `${stats.estimated ? '~' : ''}${stats.outputTokens}` })}</span>}
    {!!totalSeconds && !live && <span><Clock size={13} aria-hidden="true" />{t('play.speed.total', { time: formatSeconds(totalSeconds) })}</span>}
  </p>;
}
