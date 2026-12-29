import { useCallback, useEffect, useState } from 'react';
import { ApiRequestError, errorMessage } from '../../api/client';
import { readList, startDeletion, type DeletionProgress, type Listed, type Scope } from '../../api/deletion';

const POLL_MS = 1500;

/** One deletion on screen: its list first, then how far it is until it is finished. ``open`` starts and stops the asking. */
export function useDeletion<L extends Listed>({ token, path, query = '', scope = 'project', open }: { token: string; path: string; query?: string; scope?: Scope; open: boolean }) {
  const [found, setFound] = useState<L | DeletionProgress | null>(null);
  const [error, setError] = useState('');
  const [changed, setChanged] = useState(false);
  const [busy, setBusy] = useState(false);
  const progress = found?.state ? found as DeletionProgress : null;
  const shown = found && !found.state ? found as L : null;
  const moving = progress?.state === 'stopping' || progress?.state === 'files';

  const load = useCallback(async (signal?: AbortSignal) => {
    try { const next = await readList<L>(path + query, token, scope, signal); if (!signal?.aborted) { setFound(next); setError(''); } }
    catch (e) { if (!signal?.aborted) setError(errorMessage(e)); }
  }, [token, path, query, scope]);

  useEffect(() => {
    if (!open) return;
    const controller = new AbortController();
    void load(controller.signal);
    return () => controller.abort();
  }, [open, load]);
  // Asking how far it is also carries it on, so the deletion doesn't wait for the background.
  useEffect(() => {
    if (!open || !moving) return;
    const controller = new AbortController();
    const timer = window.setTimeout(() => void load(controller.signal), POLL_MS);
    return () => { window.clearTimeout(timer); controller.abort(); };
  }, [open, moving, found, error, load]);

  /** Run something that changes the list, then show the list again. */
  async function act(work: () => Promise<unknown>) {
    setBusy(true); setError('');
    try { await work(); await load(); } catch (e) { setError(errorMessage(e)); } finally { setBusy(false); }
  }
  async function remove(answers: Record<string, unknown> = {}) {
    setBusy(true); setError(''); setChanged(false);
    try { setFound(await startDeletion(path, token, scope, { digest: shown?.digest ?? '', ...answers })); }
    catch (e) {
      if (e instanceof ApiRequestError && e.status === 409) { await load(); setChanged(true); } else setError(errorMessage(e));
    } finally { setBusy(false); }
  }
  function reset() { setChanged(false); setError(''); setFound(null); }

  return { progress, shown, moving, error, changed, busy, act, remove, reset };
}
