import { useCallback, useEffect, useState, type FormEvent, type ReactNode } from 'react';
import { ArchiveRestore, HardDriveDownload, TriangleAlert, X } from 'lucide-react';
import { apiRequest, errorMessage } from '../../api/client';
import { formatBytes } from '../../api/system-monitor';
import { getLocale, t, useLocale } from '../../i18n';
import { Button, Checkbox, Disclosure, Notice, Section, Select, TextControl } from '../primitives';
import { backupNotice, nextBackupPoll, operationPercent, timeInName, type BackupOperation, type BackupReport, type BackupStatus } from './backupStatus';
import './backup.css';

const URL = '/api/v1/desktop/backup/';
const COUNTED = ['models', 'builds', 'datasets', 'deployments'] as const;
const PASSWORD_LENGTH = 10;

function when(seconds: number | null | undefined): string {
  return seconds == null ? '' : new Date(seconds * 1000).toLocaleString(getLocale(), { dateStyle: 'medium', timeStyle: 'short' });
}

function contents(summary: Record<string, number> = {}): string {
  return COUNTED.filter(name => summary[name]).map(name => `${summary[name].toLocaleString(getLocale())} ${t(`backup.count.${name}`)}`).join(', ') || t('backup.count.empty');
}

export type DesktopBackup = { status: BackupStatus | null; busy: boolean; error: string | null; send(action: string, body?: Record<string, unknown>): Promise<boolean> };

/** The backup state of the desktop app's workspace. Null for people who may not use it, and on servers. */
export function useDesktopBackup(token: string, enabled: boolean, open: boolean): DesktopBackup {
  const [status, setStatus] = useState<BackupStatus | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [tick, setTick] = useState(0);

  useEffect(() => {
    if (!enabled) { setStatus(null); return; }
    const controller = new AbortController();
    apiRequest<BackupStatus>(URL, token, { signal: controller.signal }, 'organization')
      .then(value => { if (!controller.signal.aborted) setStatus(value); })
      .catch(() => undefined);
    return () => controller.abort();
  }, [token, enabled, open, tick]);

  useEffect(() => {
    if (!enabled) return;
    const timer = window.setTimeout(() => setTick(value => value + 1), nextBackupPoll(status, open));
    return () => window.clearTimeout(timer);
  }, [enabled, open, status, tick]);

  const send = useCallback(async (action: string, body: Record<string, unknown> = {}) => {
    setBusy(true); setError(null);
    try {
      setStatus(await apiRequest<BackupStatus>(URL, token, { method: 'POST', body: JSON.stringify({ action, ...body }) }, 'organization'));
      return true;
    } catch (e) { setError(errorMessage(e)); return false; }
    finally { setBusy(false); }
  }, [token]);

  return { status, busy, error, send };
}

/** What a restore could not bring back, in one place for the notice. */
function reportLines(report: BackupReport | null): string[] {
  if (!report) return [];
  const names = (values: string[] = []) => values.join(', ');
  return [
    report.stopped?.builds.length ? t('backup.restoredStopped', { names: names(report.stopped.builds) }) : '',
    report.reconnect.length ? t('backup.restoredReconnect', { names: names(report.reconnect.map(item => `${item.kind} ${item.name}`.trim())) }) : '',
    report.rented_computers?.length ? t('backup.restoredRented', { names: names(report.rented_computers) }) : '',
  ].filter(Boolean);
}

/** One line at the top of the workspace: a finished restore, a failed or late weekly backup, or the one reminder. */
export function BackupNotice({ backup, onOpen }: { backup: DesktopBackup; onOpen(): void }) {
  useLocale();
  const view = backupNotice(backup.status);
  if (view.kind === 'none') return null;
  const openButton = <Button type="button" size="sm" variant="primary" onClick={onOpen}>{t('backup.open')}</Button>;
  const close = (what: string) => <Button type="button" size="sm" variant="quiet" icon aria-label={t('backup.dismiss')} disabled={backup.busy}
    onClick={() => void backup.send('dismiss', { what })}><X size={16} aria-hidden="true" /></Button>;
  let tone: 'info' | 'success' | 'caution' = 'info', icon = <HardDriveDownload size={18} aria-hidden="true" />;
  let title: string, lines: string[] = [], actions: ReactNode = null;
  switch (view.kind) {
    case 'ready':
      icon = <ArchiveRestore size={18} aria-hidden="true" />;
      title = t('backup.readyTitle'); lines = [t('backup.readyDetail')];
      actions = <Button type="button" size="sm" variant="primary" disabled={backup.busy} onClick={() => void backup.send('restart')}>{t('backup.restart')}</Button>;
      break;
    case 'restored':
      tone = 'success'; icon = <ArchiveRestore size={18} aria-hidden="true" />;
      title = t('backup.restoredTitle', { when: when(view.report?.created_at) }); lines = reportLines(view.report);
      actions = close('outcome');
      break;
    case 'restore-failed':
      tone = 'caution'; icon = <TriangleAlert size={18} aria-hidden="true" />;
      title = t('backup.restoreFailedTitle'); lines = view.reason ? [view.reason] : [];
      actions = close('outcome');
      break;
    case 'failed':
      tone = 'caution'; icon = <TriangleAlert size={18} aria-hidden="true" />;
      title = t('backup.failedTitle'); lines = [t('backup.lastFailed', { when: when(view.at), reason: view.reason })];
      actions = openButton;
      break;
    case 'overdue':
      tone = 'caution'; icon = <TriangleAlert size={18} aria-hidden="true" />;
      title = t('backup.overdueTitle'); lines = [t('backup.overdueDetail', { when: when(view.due), reason: `${view.reason ?? ''} ${t('backup.overdueSoon')}`.trim() })];
      actions = openButton;
      break;
    case 'reminder':
      title = t('backup.reminderTitle'); lines = [t('backup.reminderDetail')];
      actions = <><Button type="button" size="sm" variant="quiet" disabled={backup.busy} onClick={() => void backup.send('dismiss', { what: 'reminder' })}>{t('backup.notNow')}</Button>{openButton}</>;
      break;
  }
  return <Notice tone={tone} className="backup-notice" data-kind={view.kind} role="status" aria-live="polite">
    <div data-ui="notice-body">{icon}<div className="backup-notice-text"><strong>{title}</strong>{lines.map(line => <span key={line}>{line}</span>)}
      {backup.error && <span role="alert">{backup.error}</span>}</div></div>
    <div data-ui="actions">{actions}</div>
  </Notice>;
}

function Progress({ operation, busy, onStop }: { operation: BackupOperation; busy: boolean; onStop(): void }) {
  const percent = operationPercent(operation);
  const stage = (['choosing', 'database', 'files', 'check', 'restore', 'finish'] as const).find(name => name === operation.stage) ?? (operation.stage === 'done' ? 'files' : 'starting');
  const text = t(`backup.stage.${stage}`, { percent });
  return <Notice className="backup-progress" tone="running">
    <div data-ui="notice-body"><div className="backup-notice-text"><span role="status">{text}</span>
      {operation.total > 0 && <progress max={100} value={percent} aria-label={text} />}</div></div>
    <div data-ui="actions"><Button type="button" size="sm" disabled={busy} onClick={onStop}>{t('backup.stop')}</Button></div>
  </Notice>;
}

function Result({ operation }: { operation: BackupOperation }) {
  if (operation.state === 'failed') return <Notice tone="error" role="alert"><div data-ui="notice-body"><div className="backup-notice-text">
    <strong>{t(`backup.failed.${operation.kind}`)}</strong><span>{operation.error}</span></div></div></Notice>;
  if (operation.state !== 'done' || (operation.kind !== 'backup' && operation.kind !== 'check')) return null;
  return <Notice as="p" tone="success" role="status">{operation.kind === 'backup' ? t('backup.done.backup') : t('backup.done.check', { contents: contents(operation.result?.summary) })}</Notice>;
}

/** Settings, "Back up and restore": make a backup, put it on a weekly schedule, check one and restore one. */
export function BackupPanel({ backup }: { backup: DesktopBackup }) {
  useLocale();
  const { status, busy, error, send } = backup;
  const [protect, setProtect] = useState<boolean | null>(null);
  const [password, setPassword] = useState('');
  const [again, setAgain] = useState('');
  const [restorePassword, setRestorePassword] = useState('');
  const [picked, setPicked] = useState('');
  const [confirming, setConfirming] = useState(false);
  const [removing, setRemoving] = useState<string | null>(null);
  const [restarting, setRestarting] = useState(false);
  const [weekly, setWeekly] = useState<boolean | null>(null); // the choice while it is being saved
  if (!status) return <p role="status">{t('backup.loading')}</p>;

  const operation = status.operation, running = operation?.state === 'running';
  const withPassword = protect ?? status.protected;
  // Only a new protected folder needs the password twice; an existing one refuses a wrong password by itself.
  const firstPassword = withPassword && !(status.last && status.last.protected);
  const differ = firstPassword && again !== '' && again !== password;
  const selected = status.backups.find(entry => entry.backup_id === picked) ?? status.backups[0];
  const locked = busy || running || !!status.restore_ready;

  async function backUp(event: FormEvent) {
    event.preventDefault();
    if (await send('backup', withPassword ? { password } : {})) { setPassword(''); setAgain(''); }
  }
  async function act(action: 'check' | 'restore') {
    if (!selected || !status) return;
    setConfirming(false);
    const body = { backup_id: selected.backup_id, ...(selected.protected ? { password: restorePassword } : {}), ...(action === 'restore' ? { replace: status.workspace } : {}) };
    if (await send(action, body) && action === 'restore') setRestorePassword('');
  }

  return <div className="backup-panel">
    {error && <Notice as="p" tone="error" role="alert">{error}</Notice>}
    {running ? <Progress operation={operation} busy={busy} onStop={() => void send('cancel')} /> : operation && <Result operation={operation} />}
    {status.restore_ready && status.can_restore && <Notice tone="info">
      <div data-ui="notice-body"><div className="backup-notice-text"><strong>{t('backup.readyTitle')}</strong><span>{t('backup.readyDetail')}</span></div></div>
      <div data-ui="actions">
        <Button type="button" size="sm" disabled={busy || restarting} onClick={() => void send('cancel_restore')}>{t('backup.drop')}</Button>
        <Button type="button" size="sm" variant="primary" disabled={busy || restarting} onClick={() => void send('restart').then(setRestarting)}>{restarting ? t('backup.restarting') : t('backup.restart')}</Button>
      </div>
    </Notice>}

    <Section level={3} title={t('backup.section')} description={<>{status.last ? t('backup.last', { when: when(status.last.at), size: formatBytes(status.last.bytes) }) : t('backup.never')}
      {status.folder && <span className="backup-path">{t('backup.folder', { folder: status.folder })}</span>}</>}>
      <form className="backup-form" onSubmit={event => void backUp(event)}>
        {status.error && !running && operation?.state !== 'failed' && <Notice as="p" tone="caution">{t('backup.lastFailed', { when: when(status.error.at), reason: status.error.reason })}</Notice>}
        <Notice as="p" tone={status.same_disk ? 'caution' : 'neutral'}>{status.same_disk ? t('backup.sameDisk') : t('backup.disk')}</Notice>
        <Checkbox label={t('backup.protect')} hint={t('backup.protectHint')} checked={withPassword} disabled={locked} onChange={event => setProtect(event.target.checked)} />
        {withPassword && <TextControl type="password" autoComplete="new-password" required minLength={PASSWORD_LENGTH} label={t('backup.password')} hint={firstPassword ? t('backup.passwordHint') : undefined}
          value={password} disabled={locked} onChange={event => setPassword(event.target.value)} />}
        {firstPassword && <TextControl type="password" autoComplete="new-password" required label={t('backup.passwordAgain')} error={differ ? t('backup.passwordsDiffer') : undefined}
          value={again} disabled={locked} onChange={event => setAgain(event.target.value)} />}
        <div data-ui="actions">
          <Button type="submit" variant="primary" disabled={locked || (withPassword && password.length < PASSWORD_LENGTH) || (firstPassword && again !== password)}>{t('backup.now')}</Button>
          {status.folder && <Button type="button" disabled={locked} onClick={() => void send('choose_folder', { purpose: 'backup' })}>{t('backup.changeFolder')}</Button>}
        </div>
        <Checkbox label={t('backup.weekly')} hint={`${status.folder && status.last ? t('backup.weeklyHint') : t('backup.weeklyFirst')}${status.weekly && status.next_at ? ` ${t('backup.next', { when: when(status.next_at) })}` : ''}`}
          checked={weekly ?? status.weekly} disabled={busy || !status.last || !status.folder}
          onChange={event => { setWeekly(event.target.checked); void send('weekly', { on: event.target.checked }).then(() => setWeekly(null)); }} />
      </form>
      <Disclosure summary={t('backup.leftOut')}><ul>
        <li>{t('backup.leftOut.key')}</li><li>{t('backup.leftOut.running')}</li><li>{t('backup.leftOut.software')}</li><li>{t('backup.leftOut.pairings')}</li><li>{t('backup.leftOut.logs')}</li>
      </ul></Disclosure>
    </Section>

    <Section level={3} title={t('backup.restoreSection')} description={status.can_restore ? t('backup.restoreIntro') : t('backup.restoreOwnerOnly')}>
      <div className="backup-form">
        {status.backups_problem && <Notice as="p" tone="caution">{status.backups_problem}</Notice>}
        {selected ? <Select label={t('backup.pick')} value={selected.backup_id} disabled={locked} onChange={event => { setPicked(event.target.value); setConfirming(false); }}
          options={status.backups.map(entry => ({ value: entry.backup_id, label: entry.protected ? t('backup.protectedOption', { when: when(timeInName(entry.backup_id)) }) : when(timeInName(entry.backup_id)) }))}
          hint={status.restore_folder ? t('backup.folder', { folder: status.restore_folder }) : undefined} /> : <p className="muted">{t('backup.none')}</p>}
        {selected?.protected && <TextControl type="password" autoComplete="current-password" label={t('backup.password')} value={restorePassword} disabled={locked} onChange={event => setRestorePassword(event.target.value)} />}
        {confirming && selected ? <Notice tone="caution" role="alertdialog" aria-labelledby="backup-confirm-title" aria-describedby="backup-confirm-detail">
          <div data-ui="notice-body"><div className="backup-notice-text"><strong id="backup-confirm-title">{t('backup.confirmTitle', { name: status.workspace, when: when(timeInName(selected.backup_id)) })}</strong>
            <span id="backup-confirm-detail">{t('backup.confirmDetail', { name: status.workspace })}</span></div></div>
          <div data-ui="actions"><Button type="button" size="sm" autoFocus onClick={() => setConfirming(false)}>{t('backup.cancel')}</Button>
            <Button type="button" size="sm" variant="primary" disabled={locked} onClick={() => void act('restore')}>{t('backup.confirm', { name: status.workspace })}</Button></div>
        </Notice> : <div data-ui="actions">
          {selected && <><Button type="button" disabled={locked || (selected.protected && !restorePassword)} onClick={() => void act('check')}>{t('backup.check')}</Button>
            {status.can_restore && <Button type="button" disabled={locked || (selected.protected && !restorePassword)} onClick={() => setConfirming(true)}>{t('backup.restore')}</Button>}</>}
          <Button type="button" variant="quiet" disabled={locked} onClick={() => void send('choose_folder', { purpose: 'restore' })}>{t('backup.lookElsewhere')}</Button>
        </div>}
      </div>
    </Section>

    {status.can_restore && status.previous_workspaces.length > 0 && <Section level={3} title={t('backup.previousSection')}>
      <ul className="backup-previous">{status.previous_workspaces.map(entry => <li key={entry.name}>
        <span>{t('backup.previous', { when: when(timeInName(entry.name)), size: formatBytes(entry.bytes) })}</span>
        {removing === entry.name
          ? <span data-ui="actions"><Button type="button" size="sm" autoFocus onClick={() => setRemoving(null)}>{t('backup.cancel')}</Button>
            <Button type="button" size="sm" variant="primary" disabled={busy} onClick={() => void send('remove_previous', { name: entry.name }).then(() => setRemoving(null))}>{t('backup.previousConfirm')}</Button></span>
          : <Button type="button" size="sm" disabled={busy} onClick={() => setRemoving(entry.name)}>{t('backup.previousRemove')}</Button>}
      </li>)}</ul>
    </Section>}
  </div>;
}
