import { useEffect, useState } from 'react';
import { BatteryCharging, BatteryMedium, Gauge, Plus, Smartphone, Trash2, Wifi } from 'lucide-react';
import { errorMessage } from '../../api/client';
import {
  addPhone, groupFingerprint, loadPhones, minutesUntil, reasonKey, removePhone, setPhoneLink,
  type Phone, type PhoneList, type PhonePairing, type PhoneState,
} from '../../api/phones';
import { Badge, Button, Checkbox, Notice, Section, When, type Tone } from '../ui';
import { t } from '../../i18n';
import './home-computers.css';

const TONE: Record<PhoneState, Tone> = { working: 'running', waiting: 'success', offline: 'neutral', needs_attention: 'caution' };

/**
 * Infrastructure → Phones (experimental): pair phones on the home network that run evaluation
 * cases in their browser while charging. Hidden unless the installation turns it on.
 */
export function PhoneHelpers({ token, refreshKey }: { token: string; refreshKey: number }) {
  const [list, setList] = useState<PhoneList | null>(null);
  const [error, setError] = useState(''), [notice, setNotice] = useState('');
  const [reload, setReload] = useState(0);
  const [pairing, setPairing] = useState<PhonePairing | null>(null);
  const [busy, setBusy] = useState(false);
  const [wanted, setWanted] = useState<boolean | null>(null);
  useEffect(() => {
    const controller = new AbortController();
    loadPhones(token, controller.signal).then(value => { if (!controller.signal.aborted) setList(value); })
      .catch(e => { if (!controller.signal.aborted) setError(errorMessage(e)); });
    return () => controller.abort();
  }, [token, refreshKey, reload]);
  // Phones report every 15 seconds; keep the panel current while it is open (and spot a newly paired phone).
  useEffect(() => {
    const timer = setInterval(() => { if (document.visibilityState === 'visible') setReload(v => v + 1); }, pairing ? 4000 : 15000);
    return () => clearInterval(timer);
  }, [pairing]);
  if (!list?.enabled) return null;
  const phones = list.phones ?? [];
  const changed = (message = '') => { setNotice(message); setError(''); setReload(v => v + 1); };

  async function add() {
    setBusy(true); setError('');
    try { setPairing(await addPhone(token)); changed(); } catch (e) { setError(errorMessage(e)); } finally { setBusy(false); }
  }
  async function toggleLink(enabled: boolean) {
    setBusy(true); setWanted(enabled);
    try { await setPhoneLink(token, enabled); if (!enabled) setPairing(null); changed(); }
    catch (e) { setError(errorMessage(e)); } finally { setBusy(false); setWanted(null); }
  }
  const link = list.link;
  const linkOn = wanted ?? !!(link?.enabled || link?.running);

  return <Section id="phones" variant="card" className="home-computers"
    title={<span className="home-title">{t('phone.title')}<Badge tone="info">{t('home.experimental')}</Badge></span>}
    description={t('phone.description')}>
    {error && <Notice tone="error" role="alert">{error}</Notice>}
    {notice && <Notice tone="success" role="status">{notice}</Notice>}
    <div className="home-grid">
      <section className="home-panel" aria-labelledby="phones-list">
        <h3 id="phones-list" className="visually-hidden">{t('phone.title')}</h3>
        {!list.can_manage && <p className="muted home-small">{t('phone.membersOnly')}</p>}
        {list.can_manage && !link && <p className="muted home-small">{t('phone.desktopOnly')}</p>}
        {phones.length === 0
          ? <div className="home-empty"><span className="home-glyph" aria-hidden="true"><Smartphone size={20} /></span>
            <div><strong>{t('phone.none')}</strong><p>{t('phone.noneHint')}</p></div></div>
          : <ul className="home-list">{phones.map(phone => <PhoneRow key={phone.id} phone={phone} token={token}
            canManage={!!list.can_manage} onChanged={changed} onError={setError} />)}</ul>}
        {phones.length > 0 && <p className="muted home-small">{t('phone.evalHint')}</p>}
      </section>
      {list.can_manage && link && <section className="home-panel home-helper" aria-labelledby="phones-add">
        <h3 id="phones-add">{t('phone.add')}</h3>
        {pairing ? <PairingSteps pairing={pairing} onDone={() => setPairing(null)} />
          : <Button type="button" variant="primary" size="sm" disabled={busy} onClick={() => void add()}>
            <Plus size={14} aria-hidden="true" />{busy ? t('phone.adding') : t('phone.add')}</Button>}
        <Checkbox label={t('phone.link')} hint={t('phone.linkHint')} checked={linkOn} disabled={busy}
          onChange={e => void toggleLink(e.target.checked)} />
        {linkOn && !link.running && <p role="status" className="muted home-small">{t('phone.linkStarting')}</p>}
        {link.running && !pairing && (link.urls?.length
          ? <p className="home-small">{t('phone.linkAt', { urls: link.urls.join(', ') })}</p>
          : <p className="home-small">{t('phone.noAddress')}</p>)}
        {link.running && link.fingerprint && <p className="muted home-small home-identity">
          {t('home.identity', { fingerprint: link.fingerprint.match(/.{1,4}/g)?.join(' ') ?? '' })}</p>}
      </section>}
    </div>
  </Section>;
}

function PairingSteps({ pairing, onDone }: { pairing: PhonePairing; onDone: () => void }) {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => { const timer = setInterval(() => setNow(Date.now()), 15000); return () => clearInterval(timer); }, []);
  const minutes = minutesUntil(pairing.expires_at, now);
  return <div className="phone-steps">
    <ol>
      <li>{t('phone.step1')}{pairing.urls.length
        ? <ul className="phone-urls">{pairing.urls.map(url => <li key={url}><code>{url.split('#')[0]}</code></li>)}</ul>
        : <p className="home-message">{t('phone.noAddress')}</p>}</li>
      <li>{t('phone.step2', { fingerprint: groupFingerprint(pairing.link.fingerprint) })}</li>
      <li>{t('phone.step3')}
        <div className="home-code" aria-live="polite"><output aria-label={t('home.code')}>{minutes > 0 ? pairing.code : '····-····-····'}</output></div>
        <p className="muted home-small">{t('phone.codeExpires', { n: String(minutes) })}</p></li>
      <li>{t('phone.step4')}</li>
    </ol>
    <Button type="button" size="sm" variant="quiet" onClick={onDone}>{t('phone.done')}</Button>
  </div>;
}

function PhoneRow({ phone, token, canManage, onChanged, onError }: {
  phone: Phone; token: string; canManage: boolean; onChanged: (message?: string) => void; onError: (message: string) => void;
}) {
  const [busy, setBusy] = useState(false);
  async function remove() {
    setBusy(true);
    try { await removePhone(token, phone.id); onChanged(t('phone.removed', { name: phone.name })); }
    catch (e) { onError(errorMessage(e)); } finally { setBusy(false); }
  }
  const reason = reasonKey(phone.reason);
  return <li className="home-computer" data-state={phone.state}>
    <span className="home-glyph" aria-hidden="true"><Smartphone size={20} /></span>
    <div className="home-computer-body">
      <div className="home-computer-title"><strong>{phone.name}</strong><Badge tone={TONE[phone.state]}>{t(`phone.state.${phone.state}`)}</Badge></div>
      <p className="home-meta">
        {phone.battery_percent != null && <span>{phone.charging ? <BatteryCharging size={13} aria-hidden="true" /> : <BatteryMedium size={13} aria-hidden="true" />}
          {t('phone.battery', { n: String(Math.round(phone.battery_percent)) })}{phone.charging ? ` · ${t('phone.charging')}` : ''}</span>}
        {phone.tokens_per_second != null && <span><Gauge size={13} aria-hidden="true" />{t('phone.speed', { n: phone.tokens_per_second.toFixed(1) })}</span>}
        <span>{t('phone.cases', { n: String(phone.cases_done) })}</span>
        {phone.last_seen_at && <span><Wifi size={13} aria-hidden="true" />{t('phone.seen')} <When value={phone.last_seen_at} /></span>}
      </p>
      {phone.state !== 'offline' && reason && reason !== 'ready' && <p className="home-message">{t(`phone.reason.${reason}`)}</p>}
      {phone.pool_name && <p className="muted home-small">{t('phone.pool', { pool: phone.pool_name })}</p>}
    </div>
    {canManage && <div className="home-actions">
      <Button type="button" size="sm" variant="quiet" disabled={busy} aria-label={t('phone.removeName', { name: phone.name })}
        onClick={() => void remove()}><Trash2 size={14} aria-hidden="true" />{t('phone.remove')}</Button>
    </div>}
  </li>;
}
