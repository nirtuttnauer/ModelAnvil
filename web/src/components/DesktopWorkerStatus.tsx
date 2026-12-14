import { useEffect, useState } from 'react';
import { ApiRequestError, apiRequest, errorMessage } from '../api/client';
import { Notice } from './ui';
import { t } from '../i18n';
import './training/desktop-runtime.css';

interface DesktopWorker {
  worker: string;
  label: string;
  state: 'starting' | 'running' | 'stopped' | 'error' | 'unavailable';
  error: string | null;
  log_path: string;
  pid?: number;
  updated_at?: number | null;
}

const STATE_LABELS: Record<DesktopWorker['state'], string> = {
  starting: t('desktop.workers.starting'), running: t('desktop.workers.running'), stopped: t('desktop.workers.stopped'),
  error: t('desktop.workers.error'), unavailable: t('desktop.workers.unavailable'),
};

/** Desktop-only worker health. Server installs get a 404 and render nothing. */
export function DesktopWorkerStatus({ token, kind }: { token: string; kind: 'recipes' | 'specialists' }) {
  const [workers, setWorkers] = useState<DesktopWorker[] | null>(null);
  const [error, setError] = useState('');

  useEffect(() => {
    if (!token.trim()) return;
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    async function poll() {
      try {
        const value = await apiRequest<{ workers: DesktopWorker[] }>('/api/v1/desktop/workers/', token, { signal: controller.signal });
        if (controller.signal.aborted) return;
        setWorkers(value.workers.filter(worker => kind === 'recipes' ? worker.worker === 'recipes' : worker.worker.startsWith('specialist-')));
        setError('');
      } catch (cause) {
        if (controller.signal.aborted) return;
        if (cause instanceof ApiRequestError && cause.status === 404) { setWorkers(null); return; }
        setError(errorMessage(cause));
      }
      if (!controller.signal.aborted) timer = setTimeout(() => void poll(), 5000);
    }
    void poll();
    return () => { controller.abort(); clearTimeout(timer); };
  }, [token, kind]);

  if (!workers?.length && !error) return null;
  return <section className="desktop-runtime" aria-label={t('desktop.workers.title')}>
    <h3>{t('desktop.workers.title')}</h3>
    {error && <Notice tone="error" role="alert">{error}</Notice>}
    {workers?.map(worker => <div key={worker.worker} data-state={worker.state}>
      <p role="status"><strong>{worker.label}</strong><span>{STATE_LABELS[worker.state]}</span></p>
      {worker.error && <Notice tone="error" as="p">{worker.error}</Notice>}
      <p className="muted">{t('desktop.workers.log', { path: worker.log_path })}</p>
    </div>)}
  </section>;
}
