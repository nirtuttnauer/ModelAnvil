// Live generation speed, the way LM Studio shows it under each reply.

export interface Timing { startedAt: number; firstTokenAt?: number; lastTokenAt?: number; chunks: number }
export interface SpeedStats { tokensPerSecond: number | null; firstTokenSeconds: number | null; outputTokens: number | null; estimated: boolean }

export function newTiming(now: number): Timing { return { startedAt: now, chunks: 0 }; }

export function recordChunk(timing: Timing, now: number): Timing {
  return { ...timing, firstTokenAt: timing.firstTokenAt ?? now, lastTokenAt: now, chunks: timing.chunks + 1 };
}

/**
 * Tokens per second over the decode phase (first token to last), so model loading and
 * prompt processing show up as time to first token instead of dragging the rate down.
 * Before the server reports usage, stream chunks stand in for tokens and are marked estimated.
 */
export function speedStats(timing: Timing | undefined, completionTokens?: number | null): SpeedStats {
  if (!timing?.firstTokenAt) return { tokensPerSecond: null, firstTokenSeconds: null, outputTokens: completionTokens ?? null, estimated: false };
  const estimated = typeof completionTokens !== 'number';
  const tokens = estimated ? timing.chunks : completionTokens;
  const decode = ((timing.lastTokenAt ?? timing.firstTokenAt) - timing.firstTokenAt) / 1000;
  const rate = tokens > 1 && decode > 0.02 ? (tokens - 1) / decode : null;
  return { tokensPerSecond: rate, firstTokenSeconds: (timing.firstTokenAt - timing.startedAt) / 1000, outputTokens: tokens, estimated };
}

export function formatRate(value: number | null): string {
  if (value === null) return '—';
  return value >= 100 ? value.toFixed(0) : value.toFixed(1);
}

export function formatSeconds(value: number | null): string {
  if (value === null) return '—';
  return value < 1 ? `${Math.round(value * 1000)} ms` : `${value.toFixed(2)} s`;
}
