import { lazy, Suspense, useCallback, useEffect, useState, type ReactNode } from 'react';
import { Download, RefreshCw, RotateCcw, Sparkles, TriangleAlert, X } from 'lucide-react';
import { apiRequest, errorMessage } from '../../api/client';
import { t, tp } from '../../i18n';
import { Button, LinkButton } from '../primitives/Button';
import { Dialog } from '../primitives/Overlays';
import { Notice } from '../primitives/Surfaces';
import { dismissedVersions, nextPollDelay, rememberDismissed, shouldReloadAfterChunkError, updateBannerView, type UpdateStatus } from './update-banner';
import './update-banner.css';

// Release notes are Markdown; load the renderer only when someone opens them.
const MarkdownResponse = lazy(() => import('../shared/MarkdownResponse').then(module => ({ default: module.MarkdownResponse })));

/**
 * One line at the top of the workspace about updates: a desktop update that is
 * downloading or ready to install, the result of the last update, a newer
 * release for a server install, or a page that is older than its server.
 */
export function UpdateBanner({ token, onDesktop }: { token: string; onDesktop?(): void }) {
  const [status, setStatus] = useState<UpdateStatus | null>(null);
  const [dismissed, setDismissed] = useState<string[]>(() => dismissedVersions());
  const [notesOpen, setNotesOpen] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [tick, setTick] = useState(0);
  const view = updateBannerView(status, __API_BUILD__.version, dismissed);

  useEffect(() => {
    if (!token.trim()) return;
    const controller = new AbortController();
    // Best effort: an older server or an offline install shows nothing.
    apiRequest<UpdateStatus>('/api/v1/updates/?cached=1', token, { signal: controller.signal }, 'organization')
      .then(value => { if (!controller.signal.aborted) { setStatus(value); if (value.desktop) onDesktop?.(); } })
      .catch(() => undefined);
    return () => controller.abort();
  }, [token, tick]);

  useEffect(() => {
    const timer = window.setTimeout(() => setTick(value => value + 1), nextPollDelay(view, Boolean(status?.desktop)));
    const onVisible = () => { if (document.visibilityState === 'visible') setTick(value => value + 1); };
    document.addEventListener('visibilitychange', onVisible);
    return () => { window.clearTimeout(timer); document.removeEventListener('visibilitychange', onVisible); };
  }, [view.kind, tick, Boolean(status?.desktop)]);

  // After a deploy, code-split chunks of the old build are gone: reload once into the new build.
  useEffect(() => {
    const onPreloadError = (event: Event) => {
      if (shouldReloadAfterChunkError(globalThis.sessionStorage, Date.now())) { event.preventDefault(); window.location.reload(); }
    };
    window.addEventListener('vite:preloadError', onPreloadError);
    return () => window.removeEventListener('vite:preloadError', onPreloadError);
  }, []);

  const send = useCallback(async (action: 'install' | 'dismiss') => {
    setBusy(true); setError(null);
    try {
      const desktop = await apiRequest<UpdateStatus['desktop']>('/api/v1/updates/desktop/', token, { method: 'POST', body: JSON.stringify({ action }) }, 'organization');
      setStatus(current => current && desktop ? { ...current, desktop } : current);
    } catch (e) { setError(errorMessage(e)); }
    finally { setBusy(false); }
  }, [token]);

  const later = (version: string) => { rememberDismissed(version); setDismissed(dismissedVersions()); };

  if (view.kind === 'none') return null;
  const notes = view.kind === 'ready' || view.kind === 'updated' || view.kind === 'available' ? view.notes : null;
  const notesButton = notes ? <Button type="button" size="sm" variant="quiet" onClick={() => setNotesOpen(true)}>{t('updates.whatsNew')}</Button> : null;
  const close = (onClick: () => void) => <Button type="button" size="sm" variant="quiet" icon aria-label={t('updates.dismiss')} onClick={onClick}><X size={16} aria-hidden="true" /></Button>;

  let tone: 'info' | 'success' | 'caution' | 'error' = 'info';
  let icon = <Sparkles size={18} aria-hidden="true" />;
  let title: string; let detail: string | null = null; let actions: ReactNode = null;
  switch (view.kind) {
    case 'reload':
      icon = <RefreshCw size={18} aria-hidden="true" />;
      title = t('updates.reloadTitle', { version: view.version }); detail = t('updates.reloadDetail');
      actions = <Button type="button" size="sm" variant="primary" onClick={() => window.location.reload()}>{t('updates.reload')}</Button>;
      break;
    case 'downloading':
      icon = <Download size={18} aria-hidden="true" />;
      title = t('updates.downloadingTitle', { version: view.version });
      detail = view.percent == null ? t('updates.downloadingDetail') : t('updates.downloadingPercent', { percent: view.percent });
      break;
    case 'ready':
      title = t('updates.readyTitle', { version: view.version });
      detail = view.runningJobs ? tp('updates.readyJobs', view.runningJobs) : t('updates.readyDetail');
      actions = <>{notesButton}
        <Button type="button" size="sm" variant="quiet" onClick={() => later(view.version)}>{t('updates.later')}</Button>
        <Button type="button" size="sm" variant="primary" disabled={busy} onClick={() => void send('install')}>{t('updates.restartNow')}</Button></>;
      break;
    case 'installing':
      icon = <RefreshCw size={18} aria-hidden="true" className="update-banner-spin" />;
      title = t('updates.installingTitle', { version: view.version }); detail = t('updates.installingDetail');
      break;
    case 'updated':
      tone = 'success';
      title = t('updates.updatedTitle', { version: view.version });
      actions = <>{notesButton}{close(() => void send('dismiss'))}</>;
      break;
    case 'rolled-back':
      tone = 'caution'; icon = <RotateCcw size={18} aria-hidden="true" />;
      title = t('updates.rolledBackTitle', { failed: view.failed, version: view.version }); detail = t('updates.rolledBackDetail', { failed: view.failed });
      actions = close(() => void send('dismiss'));
      break;
    case 'rollback-failed':
      tone = 'error'; icon = <TriangleAlert size={18} aria-hidden="true" />;
      title = t('updates.rollbackFailedTitle', { failed: view.failed }); detail = t('updates.rollbackFailedDetail');
      actions = <><LinkButton size="sm" href={view.url} target="_blank" rel="noreferrer">{t('updates.downloads')}</LinkButton>{close(() => void send('dismiss'))}</>;
      break;
    case 'available':
      title = t('updates.availableTitle', { version: view.version }); detail = t('updates.availableDetail');
      actions = <>{notesButton}
        <LinkButton size="sm" variant="quiet" href={view.url} target="_blank" rel="noreferrer">{t('updates.howToUpdate')}</LinkButton>
        {close(() => later(view.version))}</>;
      break;
  }

  return <>
    <Notice tone={tone} className="update-banner" data-kind={view.kind} role="status" aria-live="polite">
      <div data-ui="notice-body">{icon}<div><strong>{title}</strong>{detail && <span>{detail}</span>}
        {view.kind === 'downloading' && view.percent != null && <progress max={100} value={view.percent} aria-label={t('updates.downloadProgress')} />}
        {error && <span role="alert">{error}</span>}</div></div>
      {actions && <div data-ui="actions">{actions}</div>}
    </Notice>
    {notes && <Dialog title={t('updates.notesTitle', { version: 'version' in view ? view.version : '' })} open={notesOpen} onClose={() => setNotesOpen(false)}>
      {notesOpen && <Suspense fallback={<p role="status">{t('updates.loadingNotes')}</p>}><MarkdownResponse text={notes} /></Suspense>}
    </Dialog>}
  </>;
}
