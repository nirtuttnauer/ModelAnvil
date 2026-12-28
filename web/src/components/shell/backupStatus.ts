/** What the workspace says about backups, decided from /api/v1/desktop/backup/. Kept free of React so it is easy to test. */

export type BackupReport = {
  backup_id: string; created_at: number; app_version: string; protected: boolean; bytes: number; files: number;
  summary: Record<string, number>; reconnect: { kind: string; name: string }[];
  stopped?: { jobs: string[]; builds: string[] }; rented_computers?: string[];
};

export type BackupOperation = {
  id: string; kind: 'backup' | 'check' | 'restore' | 'choose'; state: 'running' | 'done' | 'failed' | 'cancelled';
  stage: string; done: number; total: number; scheduled: boolean; error: string | null; wrong_password: boolean;
  result: Partial<BackupReport> | null;
};

export type BackupStatus = {
  workspace: string; can_restore: boolean; folder: string | null; restore_folder: string | null; same_disk: boolean | null; protected: boolean;
  last: { at: number; bytes: number; protected: boolean; scheduled: boolean } | null;
  error: { at: number; reason: string; scheduled: boolean } | null;
  weekly: boolean; next_at: number | null; overdue: boolean; waiting_for: string | null;
  backups: { backup_id: string; protected: boolean }[]; backups_problem: string | null;
  operation: BackupOperation | null; restore_ready: BackupReport | null;
  outcome: { result: 'restored' | 'failed'; reason: string | null; report: BackupReport | null } | null;
  previous_workspaces: { name: string; bytes: number }[]; reminder: boolean;
};

export type BackupNoticeView =
  | { kind: 'none' }
  | { kind: 'ready' }
  | { kind: 'restored'; report: BackupReport | null }
  | { kind: 'restore-failed'; reason: string | null }
  | { kind: 'failed'; at: number; reason: string }
  | { kind: 'overdue'; due: number; reason: string | null }
  | { kind: 'reminder' };

/** At most one line at the top of the workspace: the result of a restore first, then a problem, then the reminder. */
export function backupNotice(status: BackupStatus | null): BackupNoticeView {
  if (!status) return { kind: 'none' };
  if (status.restore_ready && status.can_restore) return { kind: 'ready' };
  if (status.outcome) return status.outcome.result === 'restored'
    ? { kind: 'restored', report: status.outcome.report } : { kind: 'restore-failed', reason: status.outcome.reason };
  if (status.operation?.state === 'running') return { kind: 'none' };
  if (status.weekly && status.error?.scheduled) return { kind: 'failed', at: status.error.at, reason: status.error.reason };
  if (status.overdue && status.next_at) return { kind: 'overdue', due: status.next_at, reason: status.waiting_for };
  return status.reminder ? { kind: 'reminder' } : { kind: 'none' };
}

/** Backups and replaced workspaces are named by the time they were made: 20261227T183000Z… */
export function timeInName(name: string): number | null {
  const found = /^(\d{4})(\d{2})(\d{2})T(\d{2})(\d{2})(\d{2})Z/.exec(name);
  return found ? Date.UTC(+found[1], +found[2] - 1, +found[3], +found[4], +found[5], +found[6]) / 1000 : null;
}

export function operationPercent(operation: Pick<BackupOperation, 'done' | 'total'>): number {
  return operation.total > 0 ? Math.min(100, Math.floor(operation.done * 100 / operation.total)) : 0;
}

export function nextBackupPoll(status: BackupStatus | null, open: boolean): number {
  return status?.operation?.state === 'running' ? 700 : open ? 10_000 : 60_000;
}
