/**
 * What the workspace says about updates, decided from /api/v1/updates/ and the
 * version this page was built from. Kept free of React so it is easy to test.
 */

export type DesktopUpdate = {
  state: 'idle' | 'checking' | 'downloading' | 'ready' | 'installing' | 'error';
  version: string | null;
  notes: string | null;
  downloaded: number | null;
  total: number | null;
  error: string | null;
  available: boolean;
  requested?: string | null;
  running_jobs?: number;
  outcome?: {
    result: 'updated' | 'rolled_back' | 'rollback_failed';
    version: string | null;
    from?: string | null;
    failed_version: string | null;
    reason: string | null;
    notes: string | null;
  };
};

export type UpdateStatus = {
  current: string;
  latest: string | null;
  update_available: boolean;
  checked: boolean;
  release_url?: string;
  releases_url: string;
  notes?: string;
  desktop?: DesktopUpdate;
};

export type UpdateBannerView =
  | { kind: 'none' }
  | { kind: 'reload'; version: string }
  | { kind: 'rolled-back'; version: string; failed: string; reason: string | null }
  | { kind: 'rollback-failed'; failed: string; reason: string | null; url: string }
  | { kind: 'updated'; version: string; notes: string | null }
  | { kind: 'installing'; version: string }
  | { kind: 'ready'; version: string; notes: string | null; runningJobs: number }
  | { kind: 'downloading'; version: string; percent: number | null }
  | { kind: 'available'; version: string; notes: string | null; url: string };

const DISMISSED_KEY = 'modelanvil_update_dismissed';

/** Versions the person said "later" to, so each one is offered once per browser. */
export function dismissedVersions(storage: Pick<Storage, 'getItem'> | undefined = globalThis.localStorage): string[] {
  try {
    const value = JSON.parse(storage?.getItem(DISMISSED_KEY) || '[]');
    return Array.isArray(value) ? value.filter((item): item is string => typeof item === 'string') : [];
  } catch { return []; }
}

export function rememberDismissed(version: string, storage: Pick<Storage, 'getItem' | 'setItem'> | undefined = globalThis.localStorage): void {
  try { storage?.setItem(DISMISSED_KEY, JSON.stringify([...dismissedVersions(storage).filter(item => item !== version), version].slice(-10))); } catch { /* storage blocked */ }
}

export function downloadPercent(update: Pick<DesktopUpdate, 'downloaded' | 'total'>): number | null {
  if (!update.total || update.downloaded == null) return null;
  return Math.max(0, Math.min(100, Math.round((update.downloaded / update.total) * 100)));
}

/**
 * Most urgent first: a page older than the server it talks to, then what the
 * desktop app is doing, then a newer release for a server install.
 */
export function updateBannerView(status: UpdateStatus | null, pageVersion: string | undefined, dismissed: readonly string[] = []): UpdateBannerView {
  if (!status) return { kind: 'none' };
  if (pageVersion && status.current && status.current !== pageVersion && !status.current.includes('unknown')) {
    return { kind: 'reload', version: status.current };
  }
  const desktop = status.desktop;
  if (desktop) {
    const outcome = desktop.outcome;
    if (outcome?.result === 'rolled_back' && outcome.version && outcome.failed_version) {
      return { kind: 'rolled-back', version: outcome.version, failed: outcome.failed_version, reason: outcome.reason };
    }
    if (outcome?.result === 'rollback_failed' && outcome.failed_version) {
      return { kind: 'rollback-failed', failed: outcome.failed_version, reason: outcome.reason, url: status.releases_url };
    }
    if (outcome?.result === 'updated' && outcome.version) return { kind: 'updated', version: outcome.version, notes: outcome.notes };
    if (!desktop.version) return { kind: 'none' };
    if (desktop.state === 'installing' || desktop.requested === 'install') return { kind: 'installing', version: desktop.version };
    if (desktop.state === 'ready' && !dismissed.includes(desktop.version)) {
      return { kind: 'ready', version: desktop.version, notes: desktop.notes, runningJobs: desktop.running_jobs ?? 0 };
    }
    if (desktop.state === 'downloading') return { kind: 'downloading', version: desktop.version, percent: downloadPercent(desktop) };
    return { kind: 'none' };
  }
  if (status.update_available && status.latest && !dismissed.includes(status.latest)) {
    return { kind: 'available', version: status.latest, notes: status.notes || null, url: status.release_url || status.releases_url };
  }
  return { kind: 'none' };
}

/** Poll faster while something is moving, slower otherwise. */
export function nextPollDelay(view: UpdateBannerView, desktop = false): number {
  if (view.kind === 'downloading' || view.kind === 'installing') return 3_000;
  // The desktop app answers from a local file, so it can be asked often.
  return desktop ? 60_000 : 10 * 60_000;
}

/** A page whose code chunks were replaced by a deploy reloads itself once. */
export function shouldReloadAfterChunkError(storage: Pick<Storage, 'getItem' | 'setItem'> | undefined, now: number): boolean {
  const key = 'modelanvil_chunk_reload_at';
  try {
    const last = Number(storage?.getItem(key) || 0);
    if (now - last < 60_000) return false;
    storage?.setItem(key, String(now));
    return true;
  } catch { return false; }
}
