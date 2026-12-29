import { Button, Field, Notice } from '../ui';
import { useEffect, useRef, useState, type FormEvent } from 'react';
import { authHeaders, errorMessage, setActiveProjectId } from '../../api/client';
import { connectKey, resumeSignIn } from '../../api/sign-in';
import '../training/guided-training.css';
import { t, useLocale } from '../../i18n';
import { LanguageControl } from './LanguageControl';

export function Welcome({ onConnected }: { onConnected: (token: string, newAccount?: boolean) => void }) {
  useLocale();
  const [mode, setMode] = useState<'signup' | 'signin' | 'join'>('signup');
  // Someone may choose a form before the server answers; the answer must not take it away while they type.
  const picked = useRef(false);
  const pick = (next: typeof mode) => { picked.current = true; setMode(next); setError(''); };
  const [name, setName] = useState('');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [key, setKey] = useState('');
  const [code, setCode] = useState('');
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
      // Also after "Retry": a key that an earlier version stored may not have been exchanged yet.
      if (!result.token) result.token = await resumeSignIn(controller.signal);
      if (controller.signal.aborted) return;
      setSignup(result.signup_enabled); if (!picked.current) setMode(result.signup_enabled ? 'signup' : 'signin'); setReady(true);
      if (result.token) onConnected(result.token);
    }).catch(e => { if (!controller.signal.aborted) { setError(errorMessage(e)); setReady(true); } });
    return () => controller.abort();
  }, [retry]);
  async function submit(event: FormEvent) {
    event.preventDefault(); setBusy(true); setError('');
    try {
      const headers = authHeaders('session'); headers.set('Content-Type', 'application/json');
      const path = mode === 'join' ? 'invitations/accept' : mode;
      const response = await fetch(`/api/v1/accounts/${path}/`, { method: 'POST', headers,
        body: JSON.stringify({ ...(mode !== 'signin' ? { name: name.trim() } : {}), ...(mode === 'join' ? { code: code.trim() } : {}), email: email.trim(), password }), redirect: 'error' });
      const result = await response.json();
      if (!response.ok) {
        const detail = result.error?.details;
        throw new Error(result.error?.message ? result.error.message + (Array.isArray(detail) ? ' ' + detail.map((d: { message: string }) => d.message).join(' ') : '')
          : typeof result.detail === 'string' ? result.detail : t('welcome.signInFailed'));
      }
      setPassword(''); setCode(''); onConnected(result.token, mode === 'signup');
    } catch (e) { setError(errorMessage(e)); }
    finally { setBusy(false); }
  }
  async function submitKey(event: FormEvent) {
    event.preventDefault(); setBusy(true); setError('');
    try { setActiveProjectId(null); onConnected(await connectKey(key.trim())); }
    catch (e) { setError(errorMessage(e)); }
    finally { setBusy(false); }
  }
  return <main className="welcome-screen"><LanguageControl className="welcome-language" /><div className="welcome-intro">
    <img className="welcome-logo-light" src={`${import.meta.env.BASE_URL}brand/modelanvil-logo.svg`} alt="ModelAnvil" width="220" /><img className="welcome-logo-dark" src={`${import.meta.env.BASE_URL}brand/modelanvil-logo-reversed.svg`} alt="ModelAnvil" width="220" />
    <h1>{t('welcome.headline')}</h1>
    <p>{t('welcome.lede')}</p>
    <ol className="welcome-journey"><li>{t('welcome.step1')}</li><li>{t('welcome.step2')}</li><li>{t('welcome.step3')}</li></ol>
  </div><section className="welcome-card" aria-labelledby="welcome-title">
    <h2 id="welcome-title">{mode === 'signup' ? t('welcome.createTitle') : mode === 'join' ? t('welcome.joinTitle') : t('welcome.signInTitle')}</h2>
    <p>{mode === 'signup' ? t('welcome.createLede') : mode === 'join' ? t('welcome.joinLede') : t('welcome.signInLede')}</p>
    {error && <Notice tone="error" role="alert">{error}{signup === null && <Button onClick={() => { setReady(false); setError(''); setRetry(v => v + 1); }}>{t('welcome.retryConnection')}</Button>}</Notice>}
    <form onSubmit={submit} className="guided-form">
      {mode !== 'signin' && <label>{t('welcome.name')}<Field autoComplete="name" value={name} onChange={e => setName(e.target.value)} maxLength={100} required disabled={busy} /></label>}
      <label>{t('welcome.email')}<Field type="email" autoComplete="username" value={email} onChange={e => setEmail(e.target.value)} maxLength={254} required disabled={busy} /></label>
      {mode === 'join' && <label>{t('welcome.inviteCode')}<Field autoComplete="one-time-code" spellCheck={false} value={code} onChange={e => setCode(e.target.value)} minLength={8} maxLength={128} required disabled={busy} /></label>}
      <label>{t('welcome.password')}<Field type="password" autoComplete={mode === 'signin' ? 'current-password' : 'new-password'} value={password} onChange={e => setPassword(e.target.value)} minLength={mode === 'signin' ? 1 : 10} maxLength={256} required disabled={busy} aria-describedby={mode === 'signin' ? undefined : 'welcome-password-hint'} />{mode !== 'signin' && <small id="welcome-password-hint">{t('welcome.passwordHint')}</small>}</label>
      <Button variant="primary" disabled={busy || !ready || (mode === 'signup' && signup !== true)}>{busy ? t('welcome.connecting') : mode === 'signup' ? t('welcome.createAccount') : mode === 'join' ? t('welcome.joinAccount') : t('welcome.signIn')}</Button>
    </form>
    {mode === 'join'
      ? <Button className="welcome-switch" disabled={busy} onClick={() => pick(signup ? 'signup' : 'signin')}>{t('welcome.backToSignIn')}</Button>
      : <Button className="welcome-switch" disabled={busy} onClick={() => pick('join')}>{t('welcome.haveInvite')}</Button>}
    {mode !== 'join' && (signup || mode === 'signup') && <Button className="welcome-switch" disabled={busy} onClick={() => pick(mode === 'signup' ? 'signin' : 'signup')}>{mode === 'signup' ? t('welcome.haveAccount') : t('welcome.newAccount')}</Button>}
    {signup === false && ready && <p>{t('welcome.signupDisabled')}</p>}
    <details><summary>{t('welcome.apiKeyToggle')}</summary><form onSubmit={submitKey} className="guided-form"><label>{t('welcome.apiKey')}<Field type="password" autoComplete="off" value={key} onChange={e => setKey(e.target.value)} required disabled={busy} /></label><Button disabled={busy || !key.trim()}>{t('welcome.connectWorkspace')}</Button></form></details>
  </section></main>;
}
