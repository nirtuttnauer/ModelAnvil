/** Display helpers for Hub downloads: bytes, rate, time left and disk use. */
import { t } from '../i18n/index.ts';
export interface DownloadProgress {
  bytes_done?: number; bytes_total?: number; rate_bps?: number; eta_seconds?: number | null; parallel?: number;
  files?: Record<string, { bytes: number; total: number }>; updated_at?: string;
}
export interface StorageStatus {
  filesystem: boolean; free_bytes: number | null; total_bytes: number | null; models_bytes: number; partial_bytes: number; partial_files: number;
}
export interface ImportLike { status: string; job_status: string | null; files: Record<string, unknown>; acquired_files: Record<string, unknown>; progress?: DownloadProgress | null }

const UNITS = ['B', 'KB', 'MB', 'GB', 'TB'];

/** Decimal units, the way download managers and disks report them. */
export function formatBytes(bytes: number | null | undefined): string {
  if (bytes == null || !Number.isFinite(bytes) || bytes < 0) return '–';
  let value = bytes, unit = 0;
  while (value >= 1000 && unit < UNITS.length - 1) { value /= 1000; unit += 1; }
  return `${unit === 0 ? value : value >= 100 ? Math.round(value) : Number(value.toFixed(1))} ${UNITS[unit]}`;
}

export function formatRate(bps: number | null | undefined): string {
  return bps && bps > 0 ? `${formatBytes(bps)}/s` : '';
}

export function formatEta(seconds: number | null | undefined): string {
  if (seconds == null || !Number.isFinite(seconds) || seconds < 0) return '';
  if (seconds < 60) return t('dl.eta.underMinute');
  if (seconds < 3600) return t('dl.eta.minutes', { minutes: String(Math.round(seconds / 60)) });
  const hours = Math.floor(seconds / 3600), minutes = Math.round((seconds % 3600) / 60);
  return minutes ? t('dl.eta.hoursMinutes', { hours: String(hours), minutes: String(minutes) }) : t('dl.eta.hours', { hours: String(hours) });
}

export type DownloadPhase = 'queued' | 'downloading' | 'verifying' | 'paused' | 'failed' | 'done';

export function downloadPhase(item: ImportLike): DownloadPhase {
  const job = item.job_status || '';
  if (item.status === 'completed') return 'done';
  if (job === 'queued') return 'queued';
  if (job === 'running') {
    const p = item.progress;
    return p?.bytes_total && p.bytes_done !== undefined && p.bytes_done >= p.bytes_total ? 'verifying' : 'downloading';
  }
  if (job === 'cancelled' || job === 'interrupted') return 'paused';
  if (job === 'failed' || item.status === 'failed') return 'failed';
  return item.status === 'cancelled' ? 'paused' : 'queued';
}

export const PHASE_LABEL: Record<DownloadPhase, string> = {
  get queued() { return t('dl.phase.queued'); }, get downloading() { return t('dl.phase.downloading'); }, get verifying() { return t('dl.phase.verifying'); },
  get paused() { return t('dl.phase.paused'); }, get failed() { return t('dl.phase.failed'); }, get done() { return t('dl.phase.done'); },
};

/** Bytes done out of total, falling back to whole verified files when no byte progress was recorded. */
export function importProgress(item: ImportLike): { done: number; total: number; fraction: number; byFiles: boolean } {
  const p = item.progress;
  if (p?.bytes_total && p.bytes_total > 0) {
    const done = Math.min(p.bytes_done ?? 0, p.bytes_total);
    return { done, total: p.bytes_total, fraction: item.status === 'completed' ? 1 : done / p.bytes_total, byFiles: false };
  }
  const total = Object.keys(item.files).length, done = Object.keys(item.acquired_files).length;
  return { done, total, fraction: item.status === 'completed' ? 1 : total ? done / total : 0, byFiles: true };
}

export function diskShare(storage: StorageStatus): { used: number; models: number; partial: number } | null {
  if (!storage.total_bytes || storage.free_bytes == null) return null;
  const total = storage.total_bytes;
  return { used: (total - storage.free_bytes) / total, models: Math.min(storage.models_bytes / total, 1), partial: Math.min(storage.partial_bytes / total, 1) };
}
