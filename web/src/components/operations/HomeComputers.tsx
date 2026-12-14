import { useEffect, useState, type FormEvent } from 'react';
import { HardDrive, Laptop, Monitor, RefreshCw, Search, Trash2, Wifi } from 'lucide-react';
import { errorMessage } from '../../api/client';
import {
  CODE_LENGTH, DEFAULT_HELPER_PORT, checkHomeComputer, deviceSummary, discoverHomeComputers, formatCode, loadHomeComputers, minutesLeft,
  pairHomeComputer, removeHomeComputer, setHelperMode,
  type FoundComputer, type HelperMode, type HomeComputer, type HomeComputerList, type HomeComputerState,
} from '../../api/home-computers';
import { Badge, Button, Checkbox, Notice, Section, TextControl, When, type Tone } from '../ui';
import { t } from '../../i18n';
import './home-computers.css';

const TONE: Record<HomeComputerState, Tone> = { ready: 'success', busy: 'running', offline: 'neutral', needs_attention: 'caution' };

/**
 * Infrastructure → Home computers (experimental): pair other computers at home and train on them,
 * or turn on helper mode so they can train on this one. Hidden unless the installation turns it on.
 */
export function HomeComputers({ token, refreshKey, onChange }: { token: string; refreshKey: number; onChange?: () => void }) {
  const [list, setList] = useState<HomeComputerList | null>(null);
  const [error, setError] = useState(''), [notice, setNotice] = useState('');
  const [reload, setReload] = useState(0);
  useEffect(() => {
    const controller = new AbortController();
    loadHomeComputers(token, controller.signal).then(value => { if (!controller.signal.aborted) setList(value); })
      .catch(e => { if (!controller.signal.aborted) setError(errorMessage(e)); });
    return () => controller.abort();
  }, [token, refreshKey, reload]);
  // Pairing codes expire and helper state changes on the other side: keep the panel current while it is open.
  useEffect(() => {
    const timer = setInterval(() => { if (document.visibilityState === 'visible') setReload(v => v + 1); }, 10000);
    return () => clearInterval(timer);
  }, []);
  if (!list?.enabled) return null;
  const changed = (message = '') => { setNotice(message); setError(''); setReload(v => v + 1); onChange?.(); };
  const computers = list.computers ?? [];

  return <Section id="home-computers" variant="card" className="home-computers"
    title={<span className="home-title">{t('home.title')}<Badge tone="info">{t('home.experimental')}</Badge></span>}
    description={t('home.description')}>
    {error && <Notice tone="error" role="alert">{error}</Notice>}
    {notice && <Notice tone="success" role="status">{notice}</Notice>}
    <div className="home-grid">
      <section className="home-panel" aria-labelledby="home-train-on">
        <h3 id="home-train-on">{t('home.trainOn')}</h3>
        {!list.can_manage && <p className="muted home-small">{t('home.membersOnly')}</p>}
        {computers.length === 0
          ? <div className="home-empty"><span className="home-glyph" aria-hidden="true"><Monitor size={20} /></span>
            <div><strong>{t('home.none')}</strong><p>{t('home.noneHint')}</p></div></div>
          : <ul className="home-list">{computers.map(computer => <ComputerRow key={computer.id} computer={computer} token={token}
            canManage={!!list.can_manage} onChanged={changed} onError={setError} />)}</ul>}
        {list.can_manage && <PairComputers token={token} paired={computers} onPaired={computer =>
          changed(t('home.pairedNotice', { name: computer.name, pool: computer.pool_name }))} />}
        {computers.length > 0 && <p className="muted home-small">{t('home.trainHint')}</p>}
      </section>
      {list.can_manage && list.helper && <HelperPanel token={token} helper={list.helper} onChanged={changed} onError={setError} />}
    </div>
  </Section>;
}

function ComputerRow({ computer, token, canManage, onChanged, onError }: {
  computer: HomeComputer; token: string; canManage: boolean; onChanged: (message?: string) => void; onError: (message: string) => void;
}) {
  const [busy, setBusy] = useState(false);
  async function act(action: () => Promise<unknown>, message = '') {
    setBusy(true);
    try { await action(); onChanged(message); } catch (e) { onError(errorMessage(e)); } finally { setBusy(false); }
  }
  const summary = deviceSummary(computer);
  return <li className="home-computer" data-state={computer.state}>
    <span className="home-glyph" aria-hidden="true">{computer.backend === 'mps' ? <Laptop size={20} /> : <Monitor size={20} />}</span>
    <div className="home-computer-body">
      <div className="home-computer-title"><strong>{computer.name}</strong><Badge tone={TONE[computer.state]}>{t(`home.state.${computer.state}`)}</Badge></div>
      <p className="home-meta">
        {summary && <span><HardDrive size={13} aria-hidden="true" />{summary}</span>}
        <span><Wifi size={13} aria-hidden="true" />{computer.address}:{computer.port}</span>
        {computer.last_seen_at && <span>{t('home.seen')} <When value={computer.last_seen_at} /></span>}
      </p>
      {computer.message && <p className="home-message">{computer.message}</p>}
    </div>
    <div className="home-actions">
      <Button type="button" size="sm" variant="quiet" disabled={busy} onClick={() => void act(() => checkHomeComputer(token, computer.id))}>
        <RefreshCw size={14} aria-hidden="true" />{t('home.check')}</Button>
      {canManage && <Button type="button" size="sm" variant="quiet" disabled={busy} aria-label={t('home.removeName', { name: computer.name })}
        onClick={() => void act(() => removeHomeComputer(token, computer.id), t('home.removed', { name: computer.name }))}>
        <Trash2 size={14} aria-hidden="true" />{t('home.remove')}</Button>}
    </div>
  </li>;
}

function PairComputers({ token, paired, onPaired }: { token: string; paired: HomeComputer[]; onPaired: (computer: HomeComputer) => void }) {
  const [found, setFound] = useState<FoundComputer[] | null>(null);
  const [searching, setSearching] = useState(false);
  const [target, setTarget] = useState<{ name?: string; address: string; port: number } | null>(null);
  const [code, setCode] = useState(''), [busy, setBusy] = useState(false), [error, setError] = useState('');
  async function find() {
    setSearching(true); setError('');
    try { setFound((await discoverHomeComputers(token)).found); } catch (e) { setError(errorMessage(e)); } finally { setSearching(false); }
  }
  async function submit(event: FormEvent) {
    event.preventDefault(); if (!target) return;
    setBusy(true); setError('');
    try {
      const computer = await pairHomeComputer(token, target.address.trim(), target.port || DEFAULT_HELPER_PORT, code);
      setTarget(null); setCode(''); setFound(null); onPaired(computer);
    } catch (e) { setError(errorMessage(e)); } finally { setBusy(false); }
  }
  const pairedIds = new Set(paired.map(computer => `${computer.address}:${computer.port}`));
  return <div className="home-pair">
    <div className="home-pair-actions">
      <Button type="button" size="sm" disabled={searching} onClick={() => void find()}><Search size={14} aria-hidden="true" />
        {searching ? t('home.finding') : t('home.find')}</Button>
      {!target && <Button type="button" size="sm" variant="quiet" onClick={() => setTarget({ address: '', port: DEFAULT_HELPER_PORT })}>{t('home.byAddress')}</Button>}
    </div>
    {error && <p role="alert" className="home-message">{error}</p>}
    {found && !found.length && !searching && <p className="muted home-small" role="status">{t('home.foundNone')}</p>}
    {found && found.length > 0 && <ul className="home-found">{found.map(row => <li key={row.helper_id}>
      <Monitor size={16} aria-hidden="true" /><span><strong>{row.name}</strong><small>{row.address}:{row.port}</small></span>
      {row.paired || pairedIds.has(`${row.address}:${row.port}`)
        ? <Badge tone="success">{t('home.paired')}</Badge>
        : <Button type="button" size="sm" onClick={() => { setTarget({ name: row.name, address: row.address, port: row.port }); setCode(''); }}>{t('home.pair')}</Button>}
    </li>)}</ul>}
    {target && <form className="home-pair-form" onSubmit={event => void submit(event)} aria-label={target.name ? t('home.pairName', { name: target.name }) : t('home.byAddress')}>
      {target.name ? <strong>{t('home.pairName', { name: target.name })}</strong> : <div className="home-pair-address">
        <TextControl label={t('home.address')} hint={t('home.addressHint')} required value={target.address} autoComplete="off" spellCheck={false}
          onChange={e => setTarget({ ...target, address: e.target.value })} />
        <TextControl label={t('home.port')} type="number" min={1} max={65535} value={target.port}
          onChange={e => setTarget({ ...target, port: Number(e.target.value) })} />
      </div>}
      <TextControl label={t('home.code')} hint={t('home.codeHint')} required className="home-code-input" value={code} placeholder="XXXX-XXXX-XXXX-XXXX"
        autoComplete="one-time-code" spellCheck={false} autoFocus onChange={e => setCode(formatCode(e.target.value))} />
      <div className="home-pair-actions">
        <Button type="submit" variant="primary" size="sm" disabled={busy || code.replace(/-/g, '').length !== CODE_LENGTH}>{busy ? t('home.pairing') : t('home.pair')}</Button>
        <Button type="button" size="sm" variant="quiet" onClick={() => { setTarget(null); setError(''); }}>{t('home.cancel')}</Button>
      </div>
    </form>}
  </div>;
}

function HelperPanel({ token, helper, onChanged, onError }: {
  token: string; helper: HelperMode; onChanged: (message?: string) => void; onError: (message: string) => void;
}) {
  const [busy, setBusy] = useState(false);
  const [wanted, setWanted] = useState<boolean | null>(null);  // show the switch moved while helper mode starts or stops
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => { const timer = setInterval(() => setNow(Date.now()), 15000); return () => clearInterval(timer); }, []);
  async function change(body: { enabled?: boolean; new_code?: boolean }) {
    setBusy(true);
    if (body.enabled !== undefined) setWanted(body.enabled);
    try { await setHelperMode(token, body); onChanged(); } catch (e) { onError(errorMessage(e)); } finally { setBusy(false); setWanted(null); }
  }
  const on = wanted ?? (helper.enabled || helper.running);
  const minutes = minutesLeft(helper.code_expires_at, now);
  return <section className="home-panel home-helper" aria-labelledby="home-helper-title">
    <h3 id="home-helper-title">{t('home.helper')}</h3>
    <Checkbox label={t('home.helperMode')} hint={t('home.helperHint')} checked={on} disabled={busy}
      onChange={e => void change({ enabled: e.target.checked })} />
    {!on && <p className="muted home-small">{t('home.helperOff')}</p>}
 {on && !helper.running && <p role="status" className="muted home-small">{t('home.helperStarting')}</p>}
    {helper.running && <>
      {helper.busy && <Notice tone="info">{t('home.busyHere')}</Notice>}
      <p className="home-small">{t('home.typeCode')}</p>
      <div className="home-code" aria-live="polite">
        <output aria-label={t('home.code')}>{helper.code && minutes > 0 ? helper.code : '····-····-····'}</output>
        <Button type="button" size="sm" variant="quiet" disabled={busy} onClick={() => void change({ new_code: true })}>
          <RefreshCw size={14} aria-hidden="true" />{t('home.newCode')}</Button>
      </div>
      {helper.code && minutes > 0 && <p className="muted home-small">{t('home.codeExpires', { n: String(minutes) })}</p>}
      <p className="home-small">{t('home.reachAt', { name: helper.name ?? '', addresses: helper.addresses?.length ? helper.addresses.join(', ') : t('home.noAddress'),
        port: String(helper.port ?? DEFAULT_HELPER_PORT) })}</p>
      {!!helper.paired?.length && <p className="muted home-small">{t('home.pairedHere', { names: helper.paired.map(row => row.name).join(', ') })}</p>}
      {helper.fingerprint && <p className="muted home-small home-identity">{t('home.identity', { fingerprint: helper.fingerprint.match(/.{1,4}/g)?.join(' ') ?? '' })}</p>}
    </>}
  </section>;
}
