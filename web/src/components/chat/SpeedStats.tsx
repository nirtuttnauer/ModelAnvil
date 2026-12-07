import { Clock, Gauge, Hash, Timer } from 'lucide-react';
import { Timing, formatRate, formatSeconds, speedStats } from '../../api/generation-stats';

/** One quiet line of live speed numbers under a reply. */
export function SpeedStats({ timing, completionTokens, totalSeconds, live }: { timing?: Timing; completionTokens?: number | null; totalSeconds?: number; live?: boolean }) {
  const stats = speedStats(timing, completionTokens);
  if (stats.firstTokenSeconds === null && !totalSeconds) return null;
  return <p className="chat-speed" data-live={live || undefined} aria-label="Generation speed">
    {stats.tokensPerSecond !== null && <span title={stats.estimated ? 'Estimated from streamed chunks until the final token count arrives' : 'Output tokens per second after the first token'}>
      <Gauge size={13} aria-hidden="true" /><strong>{stats.estimated ? '~' : ''}{formatRate(stats.tokensPerSecond)}</strong> tok/s</span>}
    {stats.firstTokenSeconds !== null && <span title="Includes loading the model and reading the prompt"><Timer size={13} aria-hidden="true" />{formatSeconds(stats.firstTokenSeconds)} to first token</span>}
    {stats.outputTokens !== null && <span><Hash size={13} aria-hidden="true" />{stats.estimated ? '~' : ''}{stats.outputTokens} tokens</span>}
    {!!totalSeconds && !live && <span><Clock size={13} aria-hidden="true" />{formatSeconds(totalSeconds)} total</span>}
  </p>;
}
