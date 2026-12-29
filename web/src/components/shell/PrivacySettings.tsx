import { useState } from 'react';
import { apiRequest, errorMessage } from '../../api/client';
import { t } from '../../i18n';
import { Button, Checkbox, Disclosure, Notice } from '../ui';
import { KeptData } from './KeptData';
import { OpenCodeKey } from './OpenCodeKey';

interface Target { id: string; name: string; model: string; free?: boolean }
interface Policy { external_generation_targets?: string[]; installed_generation_targets?: Target[]; offline: boolean; acquisition_origins: string[]; installation_origins: string[] }

export function PrivacySettings({ token }: { token: string }) {
  const [policy, setPolicy] = useState<Policy | null>(null);
  const [offline, setOffline] = useState(false);
  const [origins, setOrigins] = useState<string[]>([]);
  const [loads, setLoads] = useState(0);
  const [targets, setTargets] = useState<string[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const installed = policy?.installed_generation_targets ?? [];
  async function load() {
    setBusy(true); setError('');
    try {
      const value = await apiRequest<Policy>('/api/v1/privacy/', token);
      setPolicy(value); setOffline(value.offline); setTargets(value.external_generation_targets ?? []); setOrigins(value.acquisition_origins); setLoads(count => count + 1);
    } catch (e) { setError(errorMessage(e)); } finally { setBusy(false); }
  }
  async function save(e: React.FormEvent) {
    e.preventDefault(); setBusy(true); setError(''); setNotice('');
    try {
      const value = await apiRequest<Policy>('/api/v1/privacy/', token, {method:'PUT', body:JSON.stringify({
        offline, acquisition_origins:origins,
        ...(installed.length ? {external_generation_targets:targets} : {})})});
      setPolicy(value); setOffline(value.offline); setNotice(t('privacy.saved'));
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
  return <Disclosure summary={t('privacy.title')} onToggle={e => { if (e.currentTarget.open && !policy && !busy) void load(); }}>
    <p className="muted">{t('privacy.lead')}</p>
    {error && <Notice as="p" tone="error" role="alert">{error}</Notice>}
    {notice && <Notice as="p" role="status">{notice}</Notice>}
    {busy && !policy && <p role="status">{t('privacy.loading')}</p>}
    {policy && <OpenCodeKey token={token} offline={policy.offline} onChange={() => void load()} />}
    {policy && <form onSubmit={save}>
      <fieldset disabled={busy}><legend>{t('privacy.outside')}</legend>
        <Checkbox label={t('privacy.offline')} checked={offline} onChange={e => setOffline(e.target.checked)} />
        <p className="muted">{t('privacy.origins')}</p>
        {policy.installation_origins.map(value => <Checkbox key={value} label={value} checked={origins.includes(value)} onChange={e => setOrigins(current => e.target.checked ? [...current,value] : current.filter(v => v !== value))} />)}
        {installed.length > 0 && <fieldset><legend>{t('privacy.models')}</legend>
          <p className="muted">{t('privacy.modelsLead')}</p>
          <div data-ui="actions"><Button type="button" size="sm" onClick={() => setTargets(installed.map(target => target.id))}>{t('privacy.allowAll')}</Button><Button type="button" size="sm" onClick={() => setTargets([])}>{t('privacy.allowNone')}</Button></div>
          {installed.map(target => <Checkbox key={target.id} label={target.name} checked={targets.includes(target.id)} disabled={offline} onChange={e => setTargets(current => e.target.checked ? [...current,target.id] : current.filter(id => id !== target.id))} />)}
        </fieldset>}
        <Button disabled={busy}>{t('privacy.save')}</Button>
      </fieldset>
    </form>}
    {policy && <KeptData key={loads} token={token} />}
    <div data-ui="actions"><Button disabled={busy} onClick={() => void load()}>{t('privacy.reload')}</Button><Button disabled={busy || !policy} onClick={() => void diagnostics()}>{t('privacy.diagnostics')}</Button></div>
  </Disclosure>;
}
