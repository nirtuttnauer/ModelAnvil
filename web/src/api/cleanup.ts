import type { MessageKey } from '../i18n/index.ts';

export interface CleanupKind { kind: string; state: 'ok' | 'waiting' | 'failed' | 'late'; finished_at: string | null; succeeded_at: string | null }

/** What is wrong with the last clean-up, a failure before a missing run, or null when nothing is. */
export function cleanupProblem(kinds: CleanupKind[]): { tone: 'error' | 'caution'; key: MessageKey; kinds: string[]; at: string | null } | null {
  const failed = kinds.filter(row => row.state === 'failed');
  if (failed.length) return { tone: 'error', key: 'cleanup.failed', kinds: [...new Set(failed.map(row => row.kind === 'partial_files' ? 'uploads' : row.kind))], at: null };
  const late = kinds.filter(row => row.state === 'late');
  if (!late.length) return null;
  return { tone: 'caution', key: 'cleanup.late', kinds: [], at: late.map(row => row.succeeded_at).filter((at): at is string => at !== null).sort()[0] ?? null };
}
