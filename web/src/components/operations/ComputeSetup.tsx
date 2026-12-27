import { Button, CommandLine, Dialog, Notice, Select, TextControl } from '../ui';
import { useEffect, useId, useRef, useState } from 'react';
import { apiRequest, errorMessage } from '../../api/client';
import { computeReadiness, type ComputeWorker } from '../../api/compute';
import { t } from '../../i18n';

interface Profile { id: string; name: string; memory_bytes: number; limitations: string[]; available: boolean }
interface Registration { worker_id: number; worker_token: string; worker_token_expires_at: string; startup_command: string }

/** Registers a local worker in a dialog and shows its one-time connection credential until dismissed. */
export function ComputeSetup({ token, open, onClose, onRegistered, onPermission }: {
  token: string; open: boolean; onClose: () => void; onRegistered: () => void; onPermission: (allowed: boolean) => void;
}) {
  const formId = useId();
  const [profiles, setProfiles] = useState<Profile[]>([]);
  const [allowed, setAllowed] = useState(false);
  const [name, setName] = useState('');
  const [pool, setPool] = useState('');
  const [profile, setProfile] = useState('cpu-character');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [retry, setRetry] = useState(0);
  const [registration, setRegistration] = useState<Registration | null>(null);
  const [worker, setWorker] = useState<ComputeWorker | null>(null);
  const [revealed, setRevealed] = useState(false);
  const inventoryChanged = useRef(onRegistered);
  inventoryChanged.current = onRegistered;
  useEffect(() => {
    const c = new AbortController(); setRegistration(null); setWorker(null); setRevealed(false);
    apiRequest<{ can_administer: boolean; profiles: Profile[] }>('/api/v1/workers/setup/', token, { signal: c.signal })
      .then(data => { if (!c.signal.aborted) { setAllowed(data.can_administer); onPermission(data.can_administer); setProfiles(data.profiles); setError(''); } })
      .catch(e => { if (!c.signal.aborted) setError(errorMessage(e)); });
    return () => c.abort();
  }, [token, retry, onPermission]);
  useEffect(() => {
    if (!registration) return;
    const c = new AbortController(); let pending = false; let connection = 'not_connected';
    async function poll() {
      if (pending || c.signal.aborted || document.visibilityState !== 'visible') return;
      pending = true;
      try { const data = await apiRequest<ComputeWorker>(`/api/v1/worker-inventory/${registration!.worker_id}/`, token, { signal: c.signal }); if (!c.signal.aborted) { setWorker(data); if (data.connection_state !== connection) { connection = data.connection_state || ''; inventoryChanged.current(); } } }
      catch(e) { if (!c.signal.aborted) setError(errorMessage(e)); }
      finally { pending = false; }
    }
    void poll(); const timer = window.setInterval(poll, 3000);
    return () => { c.abort(); window.clearInterval(timer); };
  }, [registration, token]);
  async function register(event: React.FormEvent) {
    event.preventDefault(); setBusy(true); setError('');
    try {
      const data = await apiRequest<Registration>('/api/v1/workers/setup/', token,
        { method: 'POST', body: JSON.stringify({ worker_name: name.trim(), pool: pool.trim(), profile }) });
      setRegistration(data); setWorker(null); setRevealed(false); onRegistered();
    } catch(e) { setError(errorMessage(e)); }
    finally { setBusy(false); }
  }
  function dismiss() { setRegistration(null); setWorker(null); setRevealed(false); }
  const selected = profiles.find(p => p.id === profile);
  return <Dialog title={t('compute.title')} description={t('compute.hint')} open={open} onClose={onClose}
    footer={registration
      ? <><Button type="button" onClick={onRegistered}>{t('compute.refresh')}</Button><Button type="button" variant="primary" onClick={() => { dismiss(); onClose(); }}>{t('compute.done')}</Button></>
      : <><Button type="button" disabled={busy} onClick={onClose}>{t('common.cancel')}</Button><Button form={formId} type="submit" variant="primary" disabled={busy || !allowed || !name.trim() || !pool.trim() || !selected?.available}>{busy ? t('compute.registering') : t('compute.register')}</Button></>}>
    {error && <Notice tone="error" role="alert">{error} <Button type="button" size="sm" disabled={busy} onClick={() => setRetry(v => v + 1)}>{t('compute.retry')}</Button></Notice>}
    {!allowed && !error && <p className="muted">{t('compute.adminOnly')}</p>}
    {allowed && !registration && <form id={formId} data-ui="form" onSubmit={register}>
      <div data-ui="field-grid">
        <TextControl label={t('compute.workerName')} required maxLength={200} disabled={busy} value={name} onChange={e => setName(e.target.value)} />
        <TextControl label={t('compute.poolName')} hint={t('compute.poolHint')} required maxLength={100} disabled={busy} value={pool} onChange={e => setPool(e.target.value)} />
        <div data-span="full"><Select label={t('compute.runtime')} disabled={busy} value={profile} onChange={e => setProfile(e.target.value)}>{profiles.map(p => <option key={p.id} value={p.id}>{p.name}{p.available ? '' : t('compute.packagesRequired')}</option>)}</Select></div>
      </div>
      {selected && <p className="muted">{t('compute.slotNote', { mib: String(selected.memory_bytes / 1048576) })}{selected.limitations.length ? ` ${selected.limitations.join(' ')}` : ''}</p>}
      <p className="muted">{t('compute.noStart')}</p>
    </form>}
    {registration && <div data-ui="form" aria-label={t('compute.instructions')}>
      <p>{t('compute.saveCredential')}</p>
      <TextControl label={t('compute.credential')} type={revealed ? 'text' : 'password'} readOnly autoComplete="off" value={registration.worker_token} />
      <div data-ui="actions"><Button type="button" size="sm" onClick={() => setRevealed(v => !v)}>{revealed ? t('compute.hide') : t('compute.reveal')}</Button><span className="muted">{t('compute.expires', { time: new Date(registration.worker_token_expires_at).toLocaleString() })}</span></div>
      <p>{t('compute.runCommand')}</p>
      <CommandLine command={registration.startup_command} label={t('compute.runCommand')} />
      <p role="status">{worker ? computeReadiness(worker) : t('compute.waiting')}</p>
    </div>}
  </Dialog>;
}
