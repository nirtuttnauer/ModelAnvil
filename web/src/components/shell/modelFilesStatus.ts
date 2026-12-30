/** Where the model files are, from /api/v1/desktop/files/. Kept free of React so it is easy to test. */
import type { BackupOperation } from './backupStatus.ts';

export type ModelFilesOperation = Omit<BackupOperation, 'kind' | 'result'> & { kind: 'move' | 'switch'; result: { found?: boolean } | null };

export type ModelFilesStatus = {
  available: true; can_move: boolean; folder: string | null; data_folder: string; connected: boolean; bytes: number | null; free_bytes: number | null;
  temporary_here: boolean; command: string | null; ready: { folder: string | null; bytes: number } | null; waiting_for: string | null;
  operation: ModelFilesOperation | null;
  outcome: { result: 'moved' | 'failed'; reason?: string; folder?: string | null; bytes?: number | null; left_behind?: string | null } | null;
};

/** At most one line at the top of the workspace: a missing drive first, because nothing works without it. */
export function modelFilesNotice(status: ModelFilesStatus | null): 'none' | 'away' | 'moved' | 'failed' | 'ready' {
  if (!status) return 'none';
  if (!status.connected) return 'away';
  if (status.operation?.state === 'running') return 'none';
  if (status.outcome) return status.outcome.result;
  return status.ready && (status.can_move || status.command) ? 'ready' : 'none';
}

export function nextFilesPoll(status: ModelFilesStatus, open: boolean): number {
  return status.operation?.state === 'running' ? 700 : open || !status.connected ? 5_000 : 60_000;
}
