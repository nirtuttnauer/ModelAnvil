import { useEffect, useState } from 'react';
import { ExternalLink, KeyRound, LogOut, UserRound } from 'lucide-react';
import { Badge, Button, Dialog, LinkButton, Notice, TextControl } from '../ui';
import { apiRequest, errorMessage } from '../../api/client';
import { HUB_CONNECTION_PATH, HUB_TOKENS_URL, connectionSummary, tokenProblem, type HubConnection } from '../../api/hub-account';
import { t } from '../../i18n';

/** The project's Hugging Face account: a status line in the hub, with connect and disconnect. */
export function HubAccount({ token, onChange }: { token: string; onChange?(connection: HubConnection): void }) {
  const [connection, setConnection] = useState<HubConnection | null>(null);
  const [open, setOpen] = useState(false);
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  useEffect(() => {
    if (!token.trim()) return;
    const controller = new AbortController();
    apiRequest<HubConnection>(HUB_CONNECTION_PATH, token, { signal: controller.signal })
      .then(value => { if (!controller.signal.aborted) { setConnection(value); onChange?.(value); } })
      .catch(() => undefined);
    return () => controller.abort();
  }, [token]); // eslint-disable-line react-hooks/exhaustive-deps

  function update(value: HubConnection) { setConnection(value); onChange?.(value); }
  async function disconnect() {
    setBusy(true); setError('');
    try { update(await apiRequest<HubConnection>(HUB_CONNECTION_PATH, token, { method: 'DELETE' })); }
    catch (e) { setError(errorMessage(e)); }
    finally { setBusy(false); }
  }

  const connected = !!connection?.connected;
  return <div className="hub-account" data-connected={connected || undefined}>
    <span className="hub-account-icon" aria-hidden="true">{connected ? <UserRound size={15} /> : <KeyRound size={15} />}</span>
    <p className="hub-account-text" role="status">{connectionSummary(connection)}</p>
    {connected && connection?.token_role && <Badge tone={connection.token_role === 'read' ? 'neutral' : 'caution'}>{t('hubacct.token', { role: connection.token_role === 'fineGrained' ? 'fine-grained' : connection.token_role })}</Badge>}
    {connection?.can_manage && (connected
      ? <Button type="button" size="sm" variant="quiet" disabled={busy} onClick={() => void disconnect()}><LogOut size={14} aria-hidden="true" />{t('hubacct.disconnect')}</Button>
      : <Button type="button" size="sm" variant="secondary" onClick={() => setOpen(true)}>{connection.needs_reconnect ? t('hubacct.reconnectButton') : t('hubacct.connectButton')}</Button>)}
    {error && <p className="error-text" role="alert">{error}</p>}
    <ConnectDialog open={open} token={token} onClose={() => setOpen(false)} onConnected={value => { update(value); setOpen(false); }} />
  </div>;
}

function ConnectDialog({ open, token, onClose, onConnected }: { open: boolean; token: string; onClose(): void; onConnected(value: HubConnection): void }) {
  const [value, setValue] = useState('');
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  useEffect(() => { if (!open) { setValue(''); setError(''); } }, [open]);
  async function submit() {
    const problem = tokenProblem(value);
    if (problem) { setError(problem); return; }
    setBusy(true); setError('');
    try {
      onConnected(await apiRequest<HubConnection>(HUB_CONNECTION_PATH, token, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ token: value.trim() }) }));
    } catch (e) { setError(errorMessage(e)); }
    finally { setBusy(false); }
  }
  return <Dialog open={open} onClose={onClose} title={t('hubacct.dialogTitle')} description={t('hubacct.dialogDescription')}
    footer={<div data-ui="actions">
      <Button type="button" variant="quiet" onClick={onClose}>{t('common.cancel')}</Button>
      <Button type="submit" form="hub-connect-form" variant="primary" disabled={busy}>{busy ? t('hubacct.checkingToken') : t('hubacct.connect')}</Button>
    </div>}>
    <form id="hub-connect-form" className="hub-connect" onSubmit={event => { event.preventDefault(); void submit(); }}>
      <ol className="hub-connect-steps">
        <li>{t('hubacct.step1Before')} <a href={HUB_TOKENS_URL} target="_blank" rel="noreferrer">{t('hubacct.tokensLink')}<ExternalLink size={12} aria-hidden="true" /></a> {t('hubacct.step1After')}</li>
        <li>{t('hubacct.step2')}</li>
      </ol>
      <TextControl label={t('hubacct.accessToken')} type="password" autoComplete="off" spellCheck={false} placeholder="hf_…" value={value} maxLength={200}
        error={error || undefined} onChange={event => setValue(event.target.value)} />
      <Notice tone="info">{t('hubacct.never')}</Notice>
      <LinkButton variant="quiet" size="sm" href="https://huggingface.co/docs/hub/security-tokens" target="_blank" rel="noreferrer">{t('hubacct.about')}</LinkButton>
    </form>
  </Dialog>;
}
