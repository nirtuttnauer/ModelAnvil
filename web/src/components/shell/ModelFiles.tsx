import { useCallback, useEffect, useState } from 'react';
import { CircleCheck, HardDrive, TriangleAlert, X } from 'lucide-react';
import { apiRequest, errorMessage } from '../../api/client';
import { formatDiskBytes } from '../../api/system-monitor';
import { t, useLocale } from '../../i18n';
import { Button, Notice, Section } from '../primitives';
import { operationPercent } from './backupStatus';
import { modelFilesNotice, nextFilesPoll, type ModelFilesStatus } from './modelFilesStatus';
import './backup.css';

const URL = '/api/v1/desktop/files/';

export type ModelFiles = { status: ModelFilesStatus | null; busy: boolean; error: string | null; send(action: string): Promise<boolean> };

/** Where this computer keeps its model files. Null on servers and for people who may not see it. */
export function useModelFiles(token: string, enabled: boolean, open: boolean): ModelFiles {
  const [status, setStatus] = useState<ModelFilesStatus | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [tick, setTick] = useState(0);

  useEffect(() => {
    if (!enabled) { setStatus(null); return; }
    const controller = new AbortController();
    apiRequest<ModelFilesStatus | { available: false }>(URL, token, { signal: controller.signal }, 'organization')
      .then(value => { if (!controller.signal.aborted) setStatus(value.available ? value : null); })
      .catch(() => undefined);
    return () => controller.abort();
  }, [token, enabled, open, tick]);

  useEffect(() => {
    if (!enabled || !status) return; // a server is asked once
    const timer = window.setTimeout(() => setTick(value => value + 1), nextFilesPoll(status, open));
    return () => window.clearTimeout(timer);
  }, [enabled, open, status, tick]);

  const send = useCallback(async (action: string) => {
    setBusy(true); setError(null);
    try {
      setStatus(await apiRequest<ModelFilesStatus>(URL, token, { method: 'POST', body: JSON.stringify({ action }) }, 'organization'));
      return true;
    } catch (e) { setError(errorMessage(e)); return false; }
    finally { setBusy(false); }
  }, [token]);

  return { status, busy, error, send };
}

/** Keeps a path left to right, its first slash included, inside a sentence that runs right to left. */
const path = (folder: string) => `\u2066${folder}\u2069`;
const place = (folder: string | null | undefined) => folder ? path(folder) : t('files.thisComputer');

/** One line at the top of the workspace: the drive is missing, a copy waits for a restart, or how a move ended. */
export function ModelFilesNotice({ files, onOpen }: { files: ModelFiles; onOpen(): void }) {
  useLocale();
  const { status, busy } = files, kind = modelFilesNotice(status);
  if (!status || kind === 'none') return null;
  const { outcome, ready } = status;
  const view = {
    away: { title: t('files.awayTitle'), detail: t('files.awayDetail', { folder: path(status.folder ?? '') }) },
    failed: { title: t('files.failed'), detail: outcome?.reason ?? '' },
    moved: { title: t('files.movedTitle', { size: formatDiskBytes(outcome?.bytes ?? 0), folder: place(outcome?.folder) }), detail: outcome?.left_behind ? t('files.leftBehind', { folder: path(outcome.left_behind) }) : '' },
    ready: { title: t('files.readyTitle'), detail: t('files.readyDetail', { size: formatDiskBytes(ready?.bytes ?? 0), folder: place(ready?.folder) }) },
  }[kind];
  const Icon = kind === 'moved' ? CircleCheck : kind === 'ready' ? HardDrive : TriangleAlert;
  return <Notice tone={kind === 'moved' ? 'success' : kind === 'ready' ? 'info' : 'caution'} className="backup-notice" data-kind={kind} role="status" aria-live="polite">
    <div data-ui="notice-body"><Icon size={18} aria-hidden="true" /><div className="backup-notice-text"><strong className="backup-path">{view.title}</strong>{view.detail && <span className="backup-path">{view.detail}</span>}</div></div>
    <div data-ui="actions">{kind === 'moved' || kind === 'failed'
      ? <Button type="button" size="sm" variant="quiet" icon aria-label={t('backup.dismiss')} disabled={busy} onClick={() => void files.send('dismiss')}><X size={16} aria-hidden="true" /></Button>
      : <Button type="button" size="sm" variant="primary" onClick={onOpen}>{t('files.open')}</Button>}</div>
  </Notice>;
}

/** Settings, "Where files are kept": see the folder, choose another one, or bring the files back. */
export function ModelFilesPanel({ files }: { files: ModelFiles }) {
  useLocale();
  const { status, busy, error, send } = files;
  const [restarting, setRestarting] = useState(false);
  if (!status) return <p role="status">{t('backup.loading')}</p>;
  const operation = status.operation, running = operation?.state === 'running';
  const percent = operation ? operationPercent(operation) : 0;
  const stage = operation?.stage === 'choosing' ? t('backup.stage.choosing') : operation?.stage === 'files' ? t('files.copying', { percent }) : t('backup.stage.starting');
  const locked = busy || running || restarting;

  return <div className="backup-panel">
    {error && <Notice as="p" tone="error" role="alert">{error}</Notice>}
    {running && <Notice className="backup-progress" tone="running">
      <div data-ui="notice-body"><div className="backup-notice-text"><span role="status">{stage}</span>
        {operation.total > 0 && <progress max={100} value={percent} aria-label={stage} />}</div></div>
      <div data-ui="actions"><Button type="button" size="sm" disabled={busy} onClick={() => void send('cancel')}>{t('backup.stop')}</Button></div>
    </Notice>}
    {operation?.state === 'failed' && <Notice tone="error" role="alert"><div data-ui="notice-body"><div className="backup-notice-text">
      <strong>{t('files.failed')}</strong><span className="backup-path">{operation.error}</span></div></div></Notice>}
    {!status.connected && <Notice tone="caution"><div data-ui="notice-body"><div className="backup-notice-text"><strong>{t('files.awayTitle')}</strong>
      {status.can_move && <span>{t('files.awayFind')}</span>}</div></div>
      {status.can_move && <div data-ui="actions"><Button type="button" size="sm" disabled={locked} onClick={() => void send('move')}>{t('files.find')}</Button></div>}
    </Notice>}
    {status.ready && (status.can_move || status.command) && !running && <Notice tone="info">
      <div data-ui="notice-body"><div className="backup-notice-text"><strong>{t('files.readyTitle')}</strong>
        <span className="backup-path">{t('files.readyDetail', { size: formatDiskBytes(status.ready.bytes), folder: place(status.ready.folder) })}</span>
        {status.waiting_for && <span>{status.waiting_for}</span>}</div></div>
      {status.can_move && <div data-ui="actions">
        <Button type="button" size="sm" disabled={locked} onClick={() => void send('cancel_move')}>{t('files.drop')}</Button>
        <Button type="button" size="sm" variant="primary" disabled={locked || !!status.waiting_for} onClick={() => void send('restart').then(setRestarting)}>{restarting ? t('backup.restarting') : t('files.restart')}</Button>
      </div>}
    </Notice>}

    <Section level={3} title={status.folder ? t('files.elsewhere') : t('files.here')} description={<><span className="backup-path"><bdi dir="ltr">{status.folder ?? status.data_folder}</bdi></span>
      {status.bytes != null && status.free_bytes != null && t('files.size', { size: formatDiskBytes(status.bytes), free: formatDiskBytes(status.free_bytes) })}</>}>
      <div className="backup-form">
        {status.temporary_here && <Notice as="p" tone="caution">{t('files.temporaryHere')}</Notice>}
        <p className="muted">{t('files.stays')}</p>
        {status.command ? <><p>{t(status.ready ? 'files.commandReady' : 'files.command')}</p>
          <code className="backup-path"><bdi dir="ltr">{status.ready ? status.command.replace(/move_files .*/, 'move_files --cancel') : status.command}</bdi></code></>
          : !status.can_move ? <p>{t('files.ownerOnly')}</p>
            : status.connected && !status.ready && <><p>{t('files.how')}</p><div data-ui="actions">
              <Button type="button" variant="primary" disabled={locked} onClick={() => void send('move')}>{t('files.move')}</Button>
              {status.folder && <Button type="button" disabled={locked} onClick={() => void send('move_back')}>{t('files.moveBack')}</Button>}
            </div></>}
      </div>
    </Section>
  </div>;
}
