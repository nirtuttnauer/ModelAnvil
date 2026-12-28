import { useState } from 'react';
import { cleanupSummary, type CleanupKind } from '../../api/cleanup';
import { apiRequest, errorMessage } from '../../api/client';
import { getLocale, t, type MessageKey } from '../../i18n';
import { Button, Checkbox, Disclosure, Field, Notice } from '../ui';
import { OpenCodeKey } from './OpenCodeKey';

interface Target { id: string; name: string; model: string; free?: boolean }
interface Policy { external_generation_targets?: string[]; installed_generation_targets?: Target[]; offline: boolean; acquisition_origins: string[]; installation_origins: string[]; measurement_retention_days: number }

function CleanupState({ kinds }: { kinds: CleanupKind[] }) {
  const { tone, key, kinds: named, at } = cleanupSummary(kinds);
  const text = t(key, { kinds: named.map(kind => t(`cleanup.kind.${kind}` as MessageKey)).join(', '), time: at ? new Date(at).toLocaleString(getLocale(), { dateStyle: 'medium', timeStyle: 'short' }) : '' });
  return <>
    <p className="muted">{t('cleanup.schedule')}{tone === 'muted' && ` ${text}`}</p>
    {tone !== 'muted' && <Notice as="p" tone={tone} role={tone === 'error' ? 'alert' : 'status'}>{text}</Notice>}
  </>;
}

export function PrivacySettings({ token }: { token: string }) {
  const [policy, setPolicy] = useState<Policy | null>(null);
  const [cleanup, setCleanup] = useState<CleanupKind[]>([]);
  const [offline, setOffline] = useState(false);
  const [origins, setOrigins] = useState<string[]>([]);
  const [days, setDays] = useState('30');
  const [targets, setTargets] = useState<string[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const installed = policy?.installed_generation_targets ?? [];
  async function load() {
    setBusy(true); setError('');
    try {
      const value = await apiRequest<Policy>('/api/v1/privacy/', token);
      setCleanup((await apiRequest<{ kinds: CleanupKind[] }>('/api/v1/privacy/clean-up/', token)).kinds);
      setPolicy(value); setOffline(value.offline); setTargets(value.external_generation_targets ?? []); setOrigins(value.acquisition_origins); setDays(String(value.measurement_retention_days));
    } catch (e) { setError(errorMessage(e)); } finally { setBusy(false); }
  }
  async function save(e: React.FormEvent) {
    e.preventDefault(); setBusy(true); setError(''); setNotice('');
    try {
      const value = await apiRequest<Policy>('/api/v1/privacy/', token, {method:'PUT', body:JSON.stringify({
        offline, acquisition_origins:origins, measurement_retention_days:Number(days),
        ...(installed.length ? {external_generation_targets:targets} : {})})});
      setPolicy(value); setOffline(value.offline); setNotice('Project privacy settings saved. Installation restrictions still apply.');
    } catch (e) { setError(errorMessage(e)); } finally { setBusy(false); }
  }
  async function diagnostics() {
    setBusy(true); setError('');
    try {
      const value = await apiRequest<unknown>('/api/v1/privacy/diagnostics/', token);
      const url = URL.createObjectURL(new Blob([JSON.stringify(value,null,2)], {type:'application/json'}));
      const anchor = document.createElement('a'); anchor.href = url; anchor.download = 'modelanvil-diagnostics.json'; anchor.click();
      window.setTimeout(() => URL.revokeObjectURL(url), 1000);
    } catch (e) { setError(errorMessage(e)); } finally { setBusy(false); }
  }
  return <Disclosure summary="Privacy and data" onToggle={e => { if (e.currentTarget.open && !policy && !busy) void load(); }}>
    <p className="muted">Examples and responses stay on this computer unless you allow a connected model below. Diagnostics contain build identity, policy and job counts only.</p>
    {error && <Notice as="p" tone="error" role="alert">{error}</Notice>}
    {notice && <Notice as="p" role="status">{notice}</Notice>}
    {busy && !policy && <p role="status">Loading project privacy settings…</p>}
    {policy && <OpenCodeKey token={token} offline={policy.offline} onChange={() => void load()} />}
    {policy && <form onSubmit={save}>
      <fieldset disabled={busy}><legend>Acquisition policy</legend>
        <Checkbox label="Run this project offline" checked={offline} onChange={e => setOffline(e.target.checked)} />
        <p className="muted">Allowed destinations may read models and datasets. They never receive your examples.</p>
        {policy.installation_origins.map(value => <Checkbox key={value} label={value} checked={origins.includes(value)} onChange={e => setOrigins(current => e.target.checked ? [...current,value] : current.filter(v => v !== value))} />)}
        {installed.length > 0 && <fieldset><legend>Connected models</legend>
          <p className="muted">A model you tick can answer in chat, write training examples and judge them. It receives that text over the internet. Some free models keep what they receive and learn from it.</p>
          <div data-ui="actions"><Button type="button" size="sm" onClick={() => setTargets(installed.map(target => target.id))}>Allow all</Button><Button type="button" size="sm" onClick={() => setTargets([])}>Allow none</Button></div>
          {installed.map(target => <Checkbox key={target.id} label={target.name} checked={targets.includes(target.id)} disabled={offline} onChange={e => setTargets(current => e.target.checked ? [...current,target.id] : current.filter(id => id !== target.id))} />)}
        </fieldset>}
        <label>Interaction measurement retention (days)<Field type="number" required min="1" max="365" value={days} onChange={e => setDays(e.target.value)} /></label>
        {cleanup.length > 0 && <CleanupState kinds={cleanup} />}
        <Button disabled={busy || !Number.isInteger(Number(days)) || Number(days)<1 || Number(days)>365}>Save privacy settings</Button>
      </fieldset>
    </form>}
    <div data-ui="actions"><Button disabled={busy} onClick={() => void load()}>Reload privacy settings</Button><Button disabled={busy || !policy} onClick={() => void diagnostics()}>Download safe diagnostics</Button></div>
  </Disclosure>;
}
