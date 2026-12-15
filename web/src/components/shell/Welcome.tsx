import { Button, Field, Notice } from '../ui';
import { useEffect, useState, type FormEvent } from 'react';
import { authHeaders, apiRequest, errorMessage, setActiveProjectId } from '../../api/client';
import '../training/guided-training.css';
import '../../pages/styles/welcome.css';
import { t, useLocale } from '../../i18n';
import { LanguageControl } from './LanguageControl';

type FieldErrors = { email?: string; password?: string };

/** Explainable similarity check: the password must not contain the address (or its local part), and vice versa. */
function tooSimilarToEmail(password: string, email: string) {
  const value = password.trim().toLowerCase();
  const address = email.trim().toLowerCase();
  if (value.length < 3 || !address) return false;
  const local = address.split('@')[0] ?? '';
  return [address, local].filter(part => part.length >= 3).some(part => value.includes(part) || part.includes(value));
}

/** Split the API's structured validation details into messages that belong to a field and messages that do not. */
function readFieldErrors(details: unknown): { fields: FieldErrors; rest: string[] } {
  const fields: FieldErrors = {};
  const rest: string[] = [];
  if (!Array.isArray(details)) return { fields, rest };
  for (const detail of details) {
    const message = typeof detail?.message === 'string' ? detail.message.trim() : '';
    if (!message) continue;
    const path = typeof detail?.path === 'string' ? detail.path.toLowerCase() : '';
    const named = path === 'password' || path.startsWith('password.') ? 'password'
      : path === 'email' || path.startsWith('email.') ? 'email' : null;
    // Root-level messages often still name the field, for example "An account already uses this email."
    const namesPassword = /password/i.test(message);
    const namesEmail = /email/i.test(message);
    const field = named ?? (namesPassword !== namesEmail ? (namesPassword ? 'password' : 'email') : null);
    if (field) fields[field] = [fields[field], message].filter(Boolean).join(' ');
    else rest.push(message);
  }
  return { fields, rest };
}

export function Welcome({ onConnected }: { onConnected: (token: string, newAccount?: boolean) => void }) {
  useLocale();
  const [mode, setMode] = useState<'signup' | 'signin' | 'join'>('signup');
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
  const [fieldErrors, setFieldErrors] = useState<FieldErrors>({});
  const [passwordTouched, setPasswordTouched] = useState(false);

  const passwordLongEnough = password.length >= 10;
  const passwordSimilar = tooSimilarToEmail(password, email);
  const passwordRulesMet = passwordLongEnough && !passwordSimilar;
  const passwordError = fieldErrors.password ?? (mode !== 'signin' && passwordTouched
    ? (!passwordLongEnough ? t('welcome.passwordHint') : passwordSimilar ? t('welcome.passwordTooSimilar') : undefined)
    : undefined);
  const passwordDescribedBy = [mode !== 'signin' ? 'welcome-password-rules' : '', passwordError ? 'welcome-password-error' : '']
    .filter(Boolean).join(' ') || undefined;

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

  function changeMode(next: 'signup' | 'signin' | 'join') {
    setMode(next); setError(''); setFieldErrors({}); setPasswordTouched(false);
  }

  async function submit(event: FormEvent) {
    event.preventDefault();
    if (mode !== 'signin' && !passwordRulesMet) { setPasswordTouched(true); return; }
    setBusy(true); setError(''); setFieldErrors({});
    try {
      const headers = authHeaders('session'); headers.set('Content-Type', 'application/json');
      const path = mode === 'join' ? 'invitations/accept' : mode;
      const response = await fetch(`/api/v1/accounts/${path}/`, { method: 'POST', headers,
        body: JSON.stringify({ ...(mode !== 'signin' ? { name: name.trim() } : {}), ...(mode === 'join' ? { code: code.trim() } : {}), email: email.trim(), password }), redirect: 'error' });
      const result = await response.json().catch(() => null);
      if (!response.ok) {
        const { fields, rest } = readFieldErrors(result?.error?.details);
        setFieldErrors(fields);
        const summary = typeof result?.error?.message === 'string' ? result.error.message : '';
        const generic = /^validation failed\.?$/i.test(summary);
        const detail = typeof result?.detail === 'string' ? result.detail : '';
        const general = [generic ? '' : summary, ...rest, detail].filter(Boolean).join(' ');
        if (general) setError(general);
        else if (!Object.keys(fields).length) setError(t('welcome.signInFailed'));
        return;
      }
      const token = typeof result?.token === 'string' ? result.token : '';
      if (!token) { setError(t('welcome.signInFailed')); return; }
      setPassword(''); setCode(''); setPasswordTouched(false); onConnected(token, mode === 'signup');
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
    <h2 id="welcome-title">{mode === 'signup' ? t('welcome.createTitle') : mode === 'join' ? t('welcome.joinTitle') : t('welcome.signInTitle')}</h2>
    <p>{mode === 'signup' ? t('welcome.createLede') : mode === 'join' ? t('welcome.joinLede') : t('welcome.signInLede')}</p>
    {error && <Notice tone="error" role="alert">{error}{signup === null && <Button onClick={() => { setReady(false); setError(''); setRetry(v => v + 1); }}>{t('welcome.retryConnection')}</Button>}</Notice>}
    <form onSubmit={submit} className="guided-form">
      {mode !== 'signin' && <label>{t('welcome.name')}<Field autoComplete="name" value={name} onChange={e => setName(e.target.value)} maxLength={100} required disabled={busy} /></label>}
      <label>{t('welcome.email')}<Field type="email" autoComplete="username" value={email}
        onChange={e => { setEmail(e.target.value); setFieldErrors(prev => prev.email ? { ...prev, email: undefined } : prev); }}
        maxLength={254} required disabled={busy}
        aria-invalid={fieldErrors.email ? true : undefined} aria-describedby={fieldErrors.email ? 'welcome-email-error' : undefined} />
        {fieldErrors.email && <small id="welcome-email-error" data-ui="control-error" role="alert">{fieldErrors.email}</small>}</label>
      {mode === 'join' && <label>{t('welcome.inviteCode')}<Field autoComplete="one-time-code" spellCheck={false} value={code} onChange={e => setCode(e.target.value)} minLength={8} maxLength={128} required disabled={busy} /></label>}
      <label>{t('welcome.password')}<Field type="password" autoComplete={mode === 'signin' ? 'current-password' : 'new-password'} value={password}
        onChange={e => { setPassword(e.target.value); setFieldErrors(prev => prev.password ? { ...prev, password: undefined } : prev); }}
        onBlur={() => setPasswordTouched(true)} onInvalid={() => setPasswordTouched(true)}
        minLength={mode === 'signin' ? 1 : 10} maxLength={256} required disabled={busy}
        aria-invalid={passwordError ? true : undefined} aria-describedby={passwordDescribedBy} />
        {mode !== 'signin' && <ul id="welcome-password-rules" className="welcome-password-rules" data-ui="control-hint">
          <li data-met={passwordLongEnough || undefined}>{t('welcome.passwordRuleLength')}</li>
          <li data-met={password.length > 0 && !passwordSimilar || undefined}>{t('welcome.passwordRuleEmail')}</li>
        </ul>}
        {passwordError && <small id="welcome-password-error" data-ui="control-error" role="alert">{passwordError}</small>}</label>
      <Button variant="primary" disabled={busy || !ready || (mode === 'signup' && signup !== true)}>{busy ? t('welcome.connecting') : mode === 'signup' ? t('welcome.createAccount') : mode === 'join' ? t('welcome.joinAccount') : t('welcome.signIn')}</Button>
    </form>
    {mode === 'join'
      ? <Button className="welcome-switch" disabled={busy} onClick={() => changeMode(signup ? 'signup' : 'signin')}>{t('welcome.backToSignIn')}</Button>
      : <Button className="welcome-switch" disabled={busy} onClick={() => changeMode('join')}>{t('welcome.haveInvite')}</Button>}
    {mode !== 'join' && (signup || mode === 'signup') && <Button className="welcome-switch" disabled={busy} onClick={() => changeMode(mode === 'signup' ? 'signin' : 'signup')}>{mode === 'signup' ? t('welcome.haveAccount') : t('welcome.newAccount')}</Button>}
    {signup === false && ready && <p>{t('welcome.signupDisabled')}</p>}
    <details><summary>{t('welcome.apiKeyToggle')}</summary><form onSubmit={connectKey} className="guided-form"><label>{t('welcome.apiKey')}<Field type="password" autoComplete="off" value={key} onChange={e => setKey(e.target.value)} required disabled={busy} /></label><Button disabled={busy || !key.trim()}>{t('welcome.connectWorkspace')}</Button></form></details>
  </section></main>;
}
