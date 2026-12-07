import { Button, Field, Notice } from './ui';
import { useEffect, useState, type FormEvent } from 'react';
import { authHeaders, apiRequest, errorMessage, setActiveProjectId } from '../api/client';
import './guided-training.css';
import { t, useLocale } from '../i18n';
import { LanguageControl } from './LanguageControl';

export function Welcome({ onConnected }: { onConnected: (token: string, newAccount?: boolean) => void }) {
  useLocale();
  const [mode, setMode] = useState<'signup' | 'signin'>('signup');
  const [name, setName] = useState('');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [key, setKey] = useState('');
  const [busy, setBusy] = useState(false);
  const [ready, setReady] = useState(false);
  const [signup, setSignup] = useState<boolean | null>(null);
  const [retry, setRetry] = useState(0);
  const [error, setError] = useState('');
  useEffect(() => {
    const controller = new AbortController();
    fetch('/api/v1/accounts/status/', { signal: controller.signal }).then(async response => {
      if (!response.ok) throw new Error(t('welcome.cannotConnect'));
      const result = await response.json();
      if (controller.signal.aborted) return;
      setSignup(result.signup_enabled); setMode(result.signup_enabled ? 'signup' : 'signin'); setReady(true);
      if (result.authenticated) onConnected('session');
    }).catch(e => { if (!controller.signal.aborted) { setError(errorMessage(e)); setReady(true); } });
    return () => controller.abort();
  }, [retry]);
  async function submit(event: FormEvent) {
    event.preventDefault(); setBusy(true); setError('');
    try {
      const headers = authHeaders('session'); headers.set('Content-Type', 'application/json');
      const response = await fetch(`/api/v1/accounts/${mode}/`, { method: 'POST', headers,
        body: JSON.stringify({ ...(mode === 'signup' ? { name: name.trim() } : {}), email: email.trim(), password }), redirect: 'error' });
      const result = await response.json();
      if (!response.ok) {
        const detail = result.error?.details;
        throw new Error(result.error?.message ? result.error.message + (Array.isArray(detail) ? ' ' + detail.map((d: { message: string }) => d.message).join(' ') : '')
          : typeof result.detail === 'string' ? result.detail : t('welcome.signInFailed'));
      }
      setPassword(''); onConnected(result.token, mode === 'signup');
    } catch (e) { setError(errorMessage(e)); }
    finally { setBusy(false); }
  }
  async function connectKey(event: FormEvent) {
    event.preventDefault(); setBusy(true); setError('');
    try { setActiveProjectId(null); await apiRequest('/api/v1/tenants/', key); onConnected(key); }
    catch (e) { setError(errorMessage(e)); }
    finally { setBusy(false); }
  }
  return <main className="welcome-screen"><LanguageControl className="welcome-language" /><div className="welcome-intro">
    <img className="welcome-logo-light" src={`${import.meta.env.BASE_URL}brand/modelanvil-logo.svg`} alt="ModelAnvil" width="220" /><img className="welcome-logo-dark" src={`${import.meta.env.BASE_URL}brand/modelanvil-logo-reversed.svg`} alt="ModelAnvil" width="220" />
    <h1>{t('welcome.headline')}</h1>
    <p>{t('welcome.lede')}</p>
    <ol className="welcome-journey"><li>{t('welcome.step1')}</li><li>{t('welcome.step2')}</li><li>{t('welcome.step3')}</li></ol>
  </div><section className="welcome-card" aria-labelledby="welcome-title">
    <h2 id="welcome-title">{mode === 'signup' ? t('welcome.createTitle') : t('welcome.signInTitle')}</h2>
    <p>{mode === 'signup' ? t('welcome.createLede') : t('welcome.signInLede')}</p>
    {error && <Notice tone="error" role="alert">{error}{signup === null && <Button onClick={() => { setReady(false); setError(''); setRetry(v => v + 1); }}>{t('welcome.retryConnection')}</Button>}</Notice>}
    <form onSubmit={submit} className="guided-form">
      {mode === 'signup' && <label>{t('welcome.name')}<Field autoComplete="name" value={name} onChange={e => setName(e.target.value)} maxLength={100} required disabled={busy} /></label>}
      <label>{t('welcome.email')}<Field type="email" autoComplete="username" value={email} onChange={e => setEmail(e.target.value)} maxLength={254} required disabled={busy} /></label>
      <label>{t('welcome.password')}<Field type="password" autoComplete={mode === 'signup' ? 'new-password' : 'current-password'} value={password} onChange={e => setPassword(e.target.value)} minLength={mode === 'signup' ? 10 : 1} maxLength={256} required disabled={busy} aria-describedby={mode === 'signup' ? 'welcome-password-hint' : undefined} />{mode === 'signup' && <small id="welcome-password-hint">{t('welcome.passwordHint')}</small>}</label>
      <Button variant="primary" disabled={busy || !ready || (mode === 'signup' && signup !== true)}>{busy ? t('welcome.connecting') : mode === 'signup' ? t('welcome.createAccount') : t('welcome.signIn')}</Button>
    </form>
    {(signup || mode === 'signup') && <Button className="welcome-switch" disabled={busy} onClick={() => { setMode(mode === 'signup' ? 'signin' : 'signup'); setError(''); }}>{mode === 'signup' ? t('welcome.haveAccount') : t('welcome.newAccount')}</Button>}
    {signup === false && ready && <p>{t('welcome.signupDisabled')}</p>}
    <details><summary>{t('welcome.apiKeyToggle')}</summary><form onSubmit={connectKey} className="guided-form"><label>{t('welcome.apiKey')}<Field type="password" autoComplete="off" value={key} onChange={e => setKey(e.target.value)} required disabled={busy} /></label><Button disabled={busy || !key.trim()}>{t('welcome.connectWorkspace')}</Button></form></details>
  </section></main>;
}
