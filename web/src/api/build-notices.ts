/** Notices for builds: the desktop app's switch, and which builds need someone right now (for the browser tab's title). */
import { apiRequest } from './client.ts';
import type { BuildSummary } from './model-builds.ts';

export type NoticeSetting = { available: boolean; enabled: boolean };
export function readNoticeSetting(token: string, signal?: AbortSignal) {
  return apiRequest<NoticeSetting>('/api/v1/build-notices/', token, { signal });
}
export function saveNoticeSetting(token: string, enabled: boolean) {
  return apiRequest<NoticeSetting>('/api/v1/build-notices/', token, { method: 'PUT', body: JSON.stringify({ enabled }) });
}

const DAY = 24 * 60 * 60 * 1000;
const SEEN_KEY = 'modelanvil_seen_stopped_builds';
/** Fired when a build on screen changed, so the title follows at once instead of at the next check. */
export const BUILDS_CHANGED = 'modelanvil:builds-changed';

const stop = (build: Pick<BuildSummary, 'build_id' | 'finished_at'>) => `${build.build_id}@${build.finished_at || ''}`;

/** Stops the person has already looked at. A build that is carried on and stops again counts as new. */
export function seenStops(): string[] {
  try {
    const saved: unknown = JSON.parse(localStorage.getItem(SEEN_KEY) || '[]');
    return Array.isArray(saved) ? saved.filter((item): item is string => typeof item === 'string') : [];
  } catch { return []; }
}
export function markStopSeen(build: Pick<BuildSummary, 'build_id' | 'finished_at'>): void {
  const seen = seenStops();
  if (seen.includes(stop(build))) return;
  try { localStorage.setItem(SEEN_KEY, JSON.stringify([...seen, stop(build)].slice(-50))); } catch { /* storage blocked: the title keeps counting it for a day */ }
}

/** Builds that wait for approval, and builds that stopped in the last day and were not opened since. */
export function buildsNeedingYou(builds: Pick<BuildSummary, 'build_id' | 'status' | 'finished_at'>[], seen: string[], now = Date.now()): number {
  return builds.filter(build => build.status === 'waiting'
    || (build.status === 'failed' && now - Date.parse(build.finished_at || '') <= DAY && !seen.includes(stop(build)))).length;
}

/** "(2) Overview · ModelAnvil" while two builds need someone. */
export const titleWithCount = (title: string, count: number) => count ? `(${count}) ${title}` : title;
