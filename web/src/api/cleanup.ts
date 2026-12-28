import type { MessageKey } from '../i18n/index.ts';

export interface CleanupKind { kind: string; state: 'ok' | 'waiting' | 'failed' | 'late'; finished_at: string | null; succeeded_at: string | null }

/** The one thing to say about the last clean-up: a failure first, then a missing run, then when it last worked. */
export function cleanupSummary(kinds: CleanupKind[]): { tone: 'error' | 'caution' | 'muted'; key: MessageKey; kinds: string[]; at: string | null } {
  const oldest = (rows: CleanupKind[]) => rows.map(row => row.succeeded_at).filter((at): at is string => at !== null).sort()[0] ?? null;
  const failed = kinds.filter(row => row.state === 'failed');
  if (failed.length) return { tone: 'error', key: 'cleanup.failed', kinds: [...new Set(failed.map(row => row.kind === 'partial_files' ? 'uploads' : row.kind))], at: null };
  const late = kinds.filter(row => row.state === 'late');
  if (late.length) return { tone: 'caution', key: 'cleanup.late', kinds: [], at: oldest(late) };
  if (kinds.some(row => row.state === 'waiting')) return { tone: 'muted', key: 'cleanup.waiting', kinds: [], at: null };
  return { tone: 'muted', key: 'cleanup.last', kinds: [], at: oldest(kinds) };
}
