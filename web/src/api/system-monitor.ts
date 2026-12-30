import { ApiRequestError, apiRequest } from './client.ts';

export interface SystemGpu {
  id: string; vendor: string; name: string; memory_used_bytes: number | null; memory_total_bytes: number | null;
  memory_percent: number | null; utilization_percent: number | null; memory_scope: 'device' | 'shared_unified';
}
export interface SystemSample {
  schema_version: 1; sampled_at: number;
  cpu: { percent: number | null; logical_cores: number | null; load_average: number[] | null };
  memory: { total_bytes: number | null; available_bytes: number | null; used_bytes: number | null; percent: number | null };
  disk: { label: string; total_bytes: number | null; used_bytes: number | null; free_bytes: number | null; percent: number | null };
  gpus: SystemGpu[];
}

/** Returns null when this account or installation does not offer the monitor (403/404). */
export async function loadSystemSample(token: string, signal?: AbortSignal): Promise<SystemSample | null> {
  try {
    const sample = await apiRequest<SystemSample>('/api/v1/system/resources/', token, { signal }, 'organization');
    if (sample?.schema_version !== 1) throw new Error('Unsupported system monitor response.');
    return sample;
  } catch (error) {
    if (error instanceof ApiRequestError && (error.status === 403 || error.status === 404)) return null;
    throw error;
  }
}

export function formatBytes(value: number | null): string {
  if (value == null || !Number.isFinite(value) || value < 0) return 'unknown';
  const units = ['B', 'KB', 'MB', 'GB', 'TB'];
  let size = value, unit = 0;
  while (size >= 1024 && unit < units.length - 1) { size /= 1024; unit += 1; }
  return `${size >= 10 || unit === 0 ? Math.round(size) : size.toFixed(1)} ${units[unit]}`;
}

/** Files and free space in the units of a disk (1 GB is a billion bytes), as Finder, drive makers and `move_files` count them. */
export function formatDiskBytes(value: number): string {
  const units = ['B', 'KB', 'MB', 'GB', 'TB'];
  let size = value, unit = 0;
  while (size >= 1000 && unit < units.length - 1) { size /= 1000; unit += 1; }
  return `${size >= 10 || unit === 0 ? Math.round(size) : size.toFixed(1)} ${units[unit]}`;
}

export function formatPercent(value: number | null): string {
  return value == null || !Number.isFinite(value) ? '–' : `${Math.round(value)}%`;
}

/** The busiest GPU by memory, which is what limits training and model loading. */
export function busiestGpu(gpus: SystemGpu[]): SystemGpu | null {
  return gpus.reduce<SystemGpu | null>((best, gpu) => (gpu.memory_percent ?? -1) > (best?.memory_percent ?? -1) ? gpu : best, null);
}

export type Pressure = 'normal' | 'high' | 'critical' | 'unknown';
export function pressure(percent: number | null): Pressure {
  if (percent == null || !Number.isFinite(percent)) return 'unknown';
  return percent >= 95 ? 'critical' : percent >= 85 ? 'high' : 'normal';
}
