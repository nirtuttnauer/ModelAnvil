import { useCallback, useEffect, useState } from 'react';
import { apiRequest, errorMessage } from '../../api/client';
import { t, useLocale } from '../../i18n';
import { Button, Checkbox, Notice, Section, StatusBadge } from '../primitives';
import './backup.css';

const URL = '/api/v1/desktop/key/';
type Outcome = 'moved' | 'current' | 'failed' | 'busy';
export type Connection = { kind: string; name: string; result: Outcome };
export type KeyStatus = { can_change: boolean; under_way: boolean; restart_needed: boolean; connections: Connection[] };
export type KeyReport = { finished: boolean; restart: boolean; connections: Connection[]; identity: { from: string; to: string } | null };

const TONES = { moved: 'success', current: 'neutral', failed: 'error', busy: 'caution' } as const;

// The server names each kind in English. One it adds later is shown as it is.
const KINDS = {
  'Hugging Face account': 'key.kind.hub', 'OpenCode key': 'key.kind.opencode', 'Connected tool server': 'key.kind.tools',
  'Home computer': 'key.kind.computer', 'Self-improvement schedule': 'key.kind.schedule', 'Weekly backup password': 'key.kind.backup',
} as const;
const kindName = (kind: string) => kind in KINDS ? t(KINDS[kind as keyof typeof KINDS]) : kind;

/** Settings, "Key for saved connections": what the key protects, change it, and what happened to each connection. */
export function ConnectionKeyPanel({ token }: { token: string }) {
  useLocale();
  const [status, setStatus] = useState<KeyStatus | null>(null);
  const [report, setReport] = useState<KeyReport | null>(null);
  const [identity, setIdentity] = useState(false);
  const [busy, setBusy] = useState(false);
  const [restarting, setRestarting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    apiRequest<KeyStatus>(URL, token, { signal: controller.signal }, 'organization')
      .then(setStatus).catch(reason => { if (!controller.signal.aborted) setError(errorMessage(reason)); });
    return () => controller.abort();
  }, [token]);

  const send = useCallback(async <T,>(body: Record<string, unknown>): Promise<T | null> => {
    setBusy(true); setError(null);
    try { return await apiRequest<T>(URL, token, { method: 'POST', body: JSON.stringify(body) }, 'organization'); }
    catch (reason) { setError(errorMessage(reason)); return null; }
    finally { setBusy(false); }
  }, [token]);

  async function change() {
    const result = await send<KeyReport>({ action: 'change', new_passport_identity: identity });
    if (result) { setReport(result); setIdentity(false); }
  }

  if (!status) return error ? <Notice as="p" tone="error" role="alert">{error}</Notice> : <p role="status">{t('key.loading')}</p>;
  const rows = report?.connections ?? status.connections;
  const unfinished = report ? !report.finished : status.under_way;
  const restart = report ? report.restart : status.restart_needed;
  return <div className="backup-panel">
    {error && <Notice as="p" tone="error" role="alert">{error}</Notice>}
    {unfinished && <Notice as="p" tone="caution" role="status">{t('key.unfinished')}</Notice>}
    {restart && <Notice tone="success">
      <div data-ui="notice-body"><div className="backup-notice-text" role="status"><strong>{t('key.done')}</strong><span>{t('key.doneDetail')}</span></div></div>
      <div data-ui="actions"><Button type="button" size="sm" variant="primary" disabled={busy || restarting}
        onClick={() => void send({ action: 'restart' }).then(answer => setRestarting(!!answer))}>{restarting ? t('backup.restarting') : t('key.restart')}</Button></div>
    </Notice>}
    {report?.identity && <Notice as="p" tone="info">{t('key.identityDone', { to: report.identity.to, from: report.identity.from })}</Notice>}
    <Section level={3} title={t('key.connections')} description={rows.length ? t(report ? 'key.connectionsAfter' : 'key.connectionsBefore') : t('key.none')}>
      {rows.length > 0 && <ul className="backup-previous">{rows.map((row, index) => <li key={index}>
        <span>{kindName(row.kind)}{row.name && <>: <bdi>{row.name}</bdi></>}</span>
        {(report || row.result === 'failed') && <StatusBadge status={null} tone={TONES[row.result]} label={t(`key.result.${row.result}`)} />}
      </li>)}</ul>}
      {rows.some(row => row.result === 'failed') && <p className="muted">{t('key.failedHelp')}</p>}
    </Section>
    <Section level={3} title={t('key.change')} description={t('key.changeDetail')}>
      <div className="backup-form">
        <Checkbox label={t('key.identity')} hint={t('key.identityHint')} checked={identity} disabled={busy} onChange={event => setIdentity(event.target.checked)} />
        <div data-ui="actions"><Button type="button" variant={restart ? undefined : 'primary'} disabled={busy || restarting || !status.can_change} onClick={() => void change()}>
          {busy ? t('key.changing') : unfinished ? t('key.finish') : t('key.now')}</Button></div>
      </div>
    </Section>
  </div>;
}
