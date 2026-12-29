import { useCallback, useEffect, useState } from 'react';
import { BadgeCheck, Building2, Database, ExternalLink, FileWarning, Gauge, GitBranch, Globe, Layers, ShieldAlert, Target } from 'lucide-react';
import { Badge, Button, Card, Field, LinkButton, Notice, Section } from '../ui';
import { EmptyState } from '../shared/Feedback';
import { ResourceState } from '../shared/ResourceState';
import { errorMessage } from '../../api/client';
import { changeListing, changePublic, getExchange, orderListings, publicCardUrl, renamed, verdictTone, type ExchangeAction, type ExchangeListing, type PublicAction, type ScoreCheck } from '../../api/passport';
import { runHash } from '../../api/runs';
import { getLocale, t, tp } from '../../i18n';
import './organization-models.css';

function score(value: number | null): string {
  if (value === null) return '—';
  return value >= 0 && value <= 1 ? `${(value * 100).toLocaleString(getLocale(), { maximumFractionDigits: 1 })}%` : value.toLocaleString(getLocale(), { maximumFractionDigits: 3 });
}

const listedName = (model: ExchangeListing['model']) => renamed(model) ? model.display_name! : `${model.name} r${model.version}`;

function speed(listing: ExchangeListing): string | null {
  const value = listing.highlights.speed;
  if (!value || value.value === null) return null;
  const number = value.value.toLocaleString(getLocale(), { maximumFractionDigits: 1 });
  return t(value.unit === 'tokens_per_second' ? 'passport.tokensPerSecond' : 'passport.examplesPerSecond', { value: number });
}

function checkLine(check: ScoreCheck): string {
  const values = { suite: check.suite ?? t('public.suite'), metric: check.metric ?? '', claimed: score(check.claimed), observed: score(check.observed) };
  if (check.status === 'reproduced' || check.status === 'expired' || check.status === 'differs') return t('public.checkValues', values);
  return t('public.checkClaimed', values);
}

/** Public listing state: published or not, and what ModelAnvil's own re-runs of each claimed score found. */
function PublicBlock({ listing, busy, onPublic }: { listing: ExchangeListing; busy: boolean; onPublic(action: PublicAction): void }) {
  const [confirming, setConfirming] = useState(false);
  const state = listing.public;
  if (!state) return null;
  const card = publicCardUrl(state);
  if (!state.published_at) {
    if (!listing.mine) return null;
    return confirming
      ? <div className="org-public" role="group" aria-label={t('public.publish')}>
        <p className="org-public-confirm">{t('public.confirm')}</p>
        <div data-ui="actions">
          <Button type="button" size="sm" variant="primary" disabled={busy} onClick={() => { setConfirming(false); onPublic('publish'); }}>{t('public.publishNow')}</Button>
          <Button type="button" size="sm" variant="quiet" onClick={() => setConfirming(false)}>{t('common.cancel')}</Button>
        </div>
      </div>
      : <div className="org-public org-public-off">
        <span className="muted"><Globe size={14} aria-hidden="true" />{t('public.notPublic')}</span>
        <Button type="button" size="sm" variant="quiet" disabled={busy} onClick={() => setConfirming(true)}>{t('public.publish')}</Button>
      </div>;
  }
  return <div className="org-public" data-verdict={state.verdict ?? undefined}>
    <div className="org-public-head">
      <span className="org-public-title"><Globe size={14} aria-hidden="true" />{t('public.isPublic')}</span>
      <Badge tone={verdictTone(state.verdict)}>{t(`public.verdict.${state.verdict ?? 'unchecked'}`)}</Badge>
    </div>
    {state.score_checks.length
      ? <ul className="org-public-checks">{state.score_checks.map(check => <li key={check.evaluation} data-status={check.status}>
        <span className="org-public-check-score">{checkLine(check)}</span>
        <span className="org-public-check-status">{t(`public.status.${check.status}`)}{check.reason && (check.status === 'unavailable' || check.status === 'failed') ? ` · ${check.reason}` : ''}</span>
      </li>)}</ul>
      : <p className="muted org-public-none">{t('public.noScores')}</p>}
    <div data-ui="actions">
      {card && <LinkButton size="sm" variant="quiet" href={card} target="_blank" rel="noreferrer"><ExternalLink size={14} aria-hidden="true" />{t('public.openCard')}</LinkButton>}
      {listing.mine && <Button type="button" size="sm" variant="quiet" disabled={busy} onClick={() => onPublic('recheck')}>{t('public.recheck')}</Button>}
      {listing.mine && <Button type="button" size="sm" variant="quiet" disabled={busy} onClick={() => onPublic('unpublish')}>{t('public.unpublish')}</Button>}
    </div>
  </div>;
}

function ListingCard({ listing, busy, onAction, onPublic }: { listing: ExchangeListing; busy: boolean; onAction(action: ExchangeAction): void; onPublic(action: PublicAction): void }) {
  const facts = listing.highlights;
  const rate = speed(listing);
  return <li>
    <Card as="article" padded className="org-listing" data-state={listing.mine ? 'mine' : listing.adopted_here ? 'adopted' : 'available'} aria-labelledby={`listing-${listing.id}`}>
      <header className="org-listing-head">
        <div className="org-listing-id">
          <h3 id={`listing-${listing.id}`}><bdi>{listing.model.display_name || listing.model.name}</bdi> {!renamed(listing.model) && <span className="org-listing-version">r{listing.model.version}</span>}</h3>
          <p className="org-listing-from"><Building2 size={14} aria-hidden="true" />{listing.mine ? t('exchange.yours') : t('exchange.from', { project: listing.project.name })}</p>
        </div>
        {listing.signature.valid
          ? <Badge tone="success"><BadgeCheck size={14} aria-hidden="true" />{t('exchange.verified')}</Badge>
          : <Badge tone="error"><ShieldAlert size={14} aria-hidden="true" />{t('exchange.unverified')}</Badge>}
      </header>
      {listing.summary && <p className="org-listing-summary">{listing.summary}</p>}
      <ul className="org-listing-facts">
        {facts.score && <li><Target size={14} aria-hidden="true" /><strong>{t('exchange.score', { value: score(facts.score.value), metric: facts.score.key })}</strong>
          {facts.score.baseline !== null && <span className="muted">{t('exchange.vsBase', { value: score(facts.score.baseline) })}</span>}</li>}
        {rate && <li><Gauge size={14} aria-hidden="true" /><strong>{rate}</strong></li>}
        {facts.base_model && <li><Layers size={14} aria-hidden="true" />{facts.base_model}</li>}
        {facts.dataset && <li><Database size={14} aria-hidden="true" />{facts.dataset}</li>}
        <li><GitBranch size={14} aria-hidden="true" />{tp('exchange.generations', facts.generations)}</li>
        {!facts.licenses_declared && <li className="org-listing-warn"><FileWarning size={14} aria-hidden="true" />{t('passport.noLicense')}</li>}
      </ul>
      <PublicBlock listing={listing} busy={busy} onPublic={onPublic} />
      <footer className="org-listing-foot">
        <span className="muted">{listing.adoptions ? tp('exchange.reused', listing.adoptions) : t('exchange.notReused')}</span>
        <div data-ui="actions">
          {listing.adopted_here && <Badge tone="info">{t('exchange.inUse')}</Badge>}
          {listing.adopted_here && <LinkButton size="sm" variant="quiet" href={`#chat?model_version=${encodeURIComponent(listing.model.id)}`}>{t('exchange.chat')}</LinkButton>}
          {listing.adopted_here && <LinkButton size="sm" variant="quiet" href={`#training?model_version=${encodeURIComponent(listing.model.id)}`}>{t('exchange.trainOn')}</LinkButton>}
          {listing.mine && listing.training_run && <LinkButton size="sm" variant="quiet" href={runHash('training', listing.training_run)}>{t('exchange.openRun')}</LinkButton>}
          {listing.mine
            ? <Button type="button" size="sm" disabled={busy} onClick={() => onAction('withdraw')}>{t('exchange.withdraw')}</Button>
            : listing.adopted_here
              ? <Button type="button" size="sm" disabled={busy} onClick={() => onAction('release')}>{t('exchange.stop')}</Button>
              : <Button type="button" size="sm" variant="primary" disabled={busy} onClick={() => onAction('adopt')}>{t('exchange.use')}</Button>}
        </div>
      </footer>
    </Card>
  </li>;
}

/** The private exchange: models other projects in this organization shared, to reuse instead of retraining. */
export function OrganizationModels({ token, listings: initial, onChanged }: { token: string; listings?: ExchangeListing[]; onChanged?(): void }) {
  const [listings, setListings] = useState<ExchangeListing[]>(initial ?? []);
  const [loading, setLoading] = useState(!initial);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState('');
  const [busy, setBusy] = useState<string | null>(null);
  const [query, setQuery] = useState('');

  const load = useCallback(async (signal?: AbortSignal) => {
    setLoading(true); setError(null);
    try { const state = await getExchange(token, signal); if (!signal?.aborted) setListings(state.listings); }
    catch (reason) { if (!signal?.aborted) setError(errorMessage(reason)); }
    finally { if (!signal?.aborted) setLoading(false); }
  }, [token]);
  useEffect(() => { const controller = new AbortController(); void load(controller.signal); return () => controller.abort(); }, [load]);

  async function act(listing: ExchangeListing, action: ExchangeAction) {
    setBusy(listing.id); setError(null); setNotice('');
    try {
      await changeListing(listing.id, action, token);
      if (action === 'adopt') setNotice(t('exchange.adopted', { model: listedName(listing.model) }));
      await load();
      onChanged?.();
    } catch (reason) { setError(errorMessage(reason)); }
    finally { setBusy(null); }
  }

  async function publicAction(listing: ExchangeListing, action: PublicAction) {
    setBusy(listing.id); setError(null); setNotice('');
    try {
      const updated = await changePublic(listing.id, action, token);
      setListings(current => current.map(item => item.id === listing.id ? updated : item));
      if (action === 'publish') setNotice(t('public.published', { model: listedName(listing.model) }));
    } catch (reason) { setError(errorMessage(reason)); }
    finally { setBusy(null); }
  }

  const needle = query.trim().toLowerCase();
  const shown = orderListings(listings).filter(item => !needle || `${item.model.display_name || ''} ${item.model.name} ${item.summary} ${item.project.name}`.toLowerCase().includes(needle));
  return <Section title={<>{t('exchange.title')} <Badge tone="caution">{t('exchange.experimental')}</Badge></>} description={t('exchange.hint')}
    actions={listings.length > 3 ? <Field className="org-search" aria-label={t('exchange.search')} placeholder={t('exchange.search')} value={query} onChange={event => setQuery(event.target.value)} /> : undefined}
    className="org-models">
    {notice && <Notice tone="success" role="status">{notice}</Notice>}
    <ResourceState loading={loading && !listings.length} error={error} onRetry={() => void load()} />
    {!loading && !error && !listings.length && <EmptyState kind="models" title={t('exchange.empty')} description={t('exchange.emptyHint')} />}
    {shown.length > 0 && <ul className="org-listings">{shown.map(item => <ListingCard key={item.id} listing={item} busy={busy === item.id} onAction={action => void act(item, action)} onPublic={action => void publicAction(item, action)} />)}</ul>}
  </Section>;
}
