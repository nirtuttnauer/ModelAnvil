import { useCallback, useEffect, useState } from 'react';
import { apiRequest, errorMessage } from '../../api/client';
import { allResources } from '../../api/resources';
import type { DownloadProgress, StorageStatus } from '../../api/model-downloads';

export interface ModelImport {
  job_id?: string | null; import_id: string; name: string; status: string; job_status: string | null; candidate_id: string | null;
  repo_id?: string; format?: string; files: Record<string, unknown>; acquired_files: Record<string, unknown>; progress?: DownloadProgress | null;
}

const LIVE = ['queued', 'running'];

/** Model imports and disk use for the project, polled every 1.5 s while a download is still running. */
export function useModelImports(token: string, refreshKey = 0) {
  const [imports, setImports] = useState<ModelImport[]>([]);
  const [storage, setStorage] = useState<StorageStatus | null>(null);
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  const reload = useCallback(async (signal?: AbortSignal) => {
    const [rows, disk] = await Promise.all([
      allResources<ModelImport>('/api/v1/model-imports/', token, signal),
      apiRequest<StorageStatus>('/api/v1/model-imports/storage/', token, { signal }).catch(() => null),
    ]);
    if (!signal?.aborted) { setImports(rows); setStorage(disk); }
  }, [token]);
  useEffect(() => {
    if (!token.trim()) return;
    const controller = new AbortController(); setError('');
    void reload(controller.signal).catch(e => { if (!controller.signal.aborted) setError(errorMessage(e)); });
    return () => controller.abort();
  }, [token, reload, refreshKey]);
  useEffect(() => {
    if (!imports.some(item => LIVE.includes(item.job_status || ''))) return;
    const controller = new AbortController();
    const timer = window.setInterval(() => { void reload(controller.signal).catch(e => { if (!controller.signal.aborted) setError(errorMessage(e)); }); }, 1500);
    return () => { window.clearInterval(timer); controller.abort(); };
  }, [imports, reload]);
  async function change(item: ModelImport, action: 'cancel' | 'resume') {
    setBusy(true); setError('');
    try { await apiRequest(`/api/v1/model-imports/${item.import_id}/${action}/`, token, { method: 'POST', body: '{}' }); await reload(); }
    catch (e) { setError(errorMessage(e)); } finally { setBusy(false); }
  }
  async function clearPartials(): Promise<string> {
    setBusy(true); setError('');
    try {
      const result = await apiRequest<{ removed_files: number; removed_bytes: number }>('/api/v1/model-imports/clear-partials/', token, { method: 'POST', body: '{}' });
      await reload();
      return result.removed_files ? `Freed ${(result.removed_bytes / 1e9).toFixed(1)} GB from ${result.removed_files} partial ${result.removed_files === 1 ? 'download' : 'downloads'}.` : 'No partial downloads to clear.';
    } catch (e) { setError(errorMessage(e)); return ''; } finally { setBusy(false); }
  }
  return { imports, storage, error, busy, reload, change, clearPartials };
}
