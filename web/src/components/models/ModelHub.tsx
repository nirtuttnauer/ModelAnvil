import { useEffect, useMemo, useRef, useState } from 'react';
import { Download, ExternalLink, Heart, Search, Sparkles, SlidersHorizontal, Cpu } from 'lucide-react';
import { Badge, Button, Checkbox, Field, LinkButton, SegmentedControl, Select } from '../ui';
import { EmptyState } from '../Feedback';
import { apiRequest, errorMessage } from '../../api/client';
import { formatMemory, workerHardware } from '../../api/model-hardware';
import {
  EMPTY_FILTERS, FIT_LABEL, FIT_TONE, FORMAT_OPTIONS, LICENSE_OPTIONS, SIZE_OPTIONS, SORT_OPTIONS, TASK_OPTIONS,
  avatarTone, bestCapacity, compactContext, compactCount, compactParameters, filterByFit, licenseLabel, modelFit, needsHub,
  pickAsHubModel, presetFor, relativeDate, searchPath, type Capacity, type HubFilters, type HubModel, type HubSelection, type ModelPreset, type StaffPick, type StaffPicks,
} from '../../api/model-hub';
import { useHardwareInventory } from '../useHardwareInventory';
import { ModelCard } from './ModelCard';
import { HubAccount } from './HubAccount';
import { ACCOUNT_MODELS_PATH, ownerOptions, parseHubReference, type HubConnection } from '../../api/hub-account';

/** Discover Hugging Face models: staff picks first, then search with filters and a hardware fit for every result. */
export function ModelHub({ token, onDownload }: { token: string; onDownload(preset: ModelPreset): void }) {
  const hardware = useHardwareInventory(token);
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => { setNow(Date.now()); }, [hardware.reportedAt]);
  const capacity = useMemo(() => bestCapacity(hardware.workers.map(worker => workerHardware(worker, hardware.reportedAt)), now), [hardware.workers, hardware.reportedAt, now]);
  const [picks, setPicks] = useState<StaffPicks | null>(null);
  const [picksError, setPicksError] = useState('');
  const [query, setQuery] = useState('');
  const [filters, setFilters] = useState<HubFilters>(EMPTY_FILTERS);
  const [results, setResults] = useState<HubModel[] | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const request = useRef<AbortController | null>(null);
  const [details, setDetails] = useState<{ repo: string; pick?: StaffPick } | null>(null);

  useEffect(() => {
    if (!token.trim()) return;
    const controller = new AbortController();
    apiRequest<StaffPicks>('/api/v1/model-imports/staff-picks/', token, { signal: controller.signal })
      .then(value => { if (!controller.signal.aborted) setPicks(value); })
      .catch(e => { if (!controller.signal.aborted) setPicksError(errorMessage(e)); });
    return () => controller.abort();
  }, [token]);
  useEffect(() => () => request.current?.abort(), []);
  const [connection, setConnection] = useState<HubConnection | null>(null);
  const [mine, setMine] = useState<{ owners: string[]; unavailable: string[]; results: (HubModel & { owner: string })[] } | null>(null);
  const [mineError, setMineError] = useState('');
  const [owner, setOwner] = useState('');
  const linked = !!connection?.connected && !!connection.username;
  useEffect(() => {
    setMine(null); setMineError(''); setOwner('');
    if (!linked || !token.trim()) return;
    const controller = new AbortController();
    apiRequest<NonNullable<typeof mine>>(ACCOUNT_MODELS_PATH, token, { signal: controller.signal })
      .then(value => { if (!controller.signal.aborted) setMine(value); })
      .catch(e => { if (!controller.signal.aborted) setMineError(errorMessage(e)); });
    return () => controller.abort();
  }, [linked, connection?.username, token]);

  async function run(nextQuery = query, nextFilters = filters) {
    request.current?.abort();
    if (!needsHub(nextQuery, nextFilters)) { setResults(null); setError(''); return; }
    const controller = new AbortController(); request.current = controller;
    setBusy(true); setError('');
    try {
      const page = await apiRequest<{ results: HubModel[] }>(searchPath(nextQuery, nextFilters), token, { signal: controller.signal });
      if (!controller.signal.aborted) setResults(page.results);
    } catch (e) { if (!controller.signal.aborted) { setError(errorMessage(e)); setResults([]); } }
    finally { if (!controller.signal.aborted) setBusy(false); }
  }
  function change<K extends keyof HubFilters>(key: K, value: HubFilters[K]) {
    const next = { ...filters, [key]: value }; setFilters(next);
    if (key !== 'fits') void run(query, next);
  }
  const [resolving, setResolving] = useState('');
  /** Staff picks carry no commit: look the download repo up once so the form opens pinned, with the right GGUF file. */
  async function choose(selection: HubSelection) {
    const { pick } = selection;
    if (!pick) { onDownload(presetFor(selection)); return; }
    const repo = pick.recommended_format === 'gguf' && pick.gguf_repo ? pick.gguf_repo : pick.repo_id;
    setResolving(pick.repo_id); setError('');
    try {
      const page = await apiRequest<{ results: HubModel[] }>(`/api/v1/model-imports/search/?q=${encodeURIComponent(repo)}`, token);
      const row = page.results.find(item => item.repo_id.toLowerCase() === repo.toLowerCase());
      onDownload(presetFor(row ? { model: { ...row, parameters: row.parameters ?? pick.parameters }, pick } : selection));
    } catch (e) { setError(`${pick.name}: ${errorMessage(e)}`); }
    finally { setResolving(''); }
  }
  /** A pasted Hub link or owner/model opens that model's card instead of searching. */
  function openReference(value: string) {
    const reference = parseHubReference(value);
    if (!reference) return false;
    if (reference.kind !== 'model') {
      setError(reference.kind === 'dataset' ? 'That is a dataset link. Add datasets from Data Lab.' : 'That is a Space, not a model. Paste a model link instead.');
      return true;
    }
    request.current?.abort(); setBusy(false); setError('');
    setDetails({ repo: reference.repoId });
    return true;
  }
  function reset() { setQuery(''); setFilters(EMPTY_FILTERS); setResults(null); setError(''); request.current?.abort(); setBusy(false); }

  const link = parseHubReference(query)?.kind === 'model';
  const searching = results !== null || busy;
  const shown = results ? filterByFit(results, capacity, filters.fits) : [];
  const hidden = results ? results.length - shown.length : 0;
  const pickList = picks ? filterByFit(picks.picks.map(pick => ({ ...pickAsHubModel(pick), pick })), capacity, filters.fits) : [];
  const featured = pickList.filter(item => item.pick.featured);
  const active = Object.entries(filters).filter(([key, value]) => key !== 'fits' && value).length + (filters.fits ? 1 : 0);

  return <section className="hub" aria-labelledby="hub-title">
    <div className="hub-hero">
      <div className="hub-hero-copy">
        <p className="hub-eyebrow"><Sparkles size={14} aria-hidden="true" />Model hub</p>
        <h2 id="hub-title">Find a model that runs on your machine</h2>
        <p>Search every open model on Hugging Face, or start from the ones we recommend. Each result shows whether it fits your hardware before you download it.</p>
      </div>
      <form className="hub-search" role="search" onSubmit={event => { event.preventDefault(); if (!openReference(query)) void run(); }}>
        <Search size={18} aria-hidden="true" className="hub-search-icon" />
        <Field aria-label="Search Hugging Face models, or paste a model link" placeholder="Search models, or paste a Hugging Face link" value={query} maxLength={300}
          onChange={event => setQuery(event.target.value)}
          onPaste={event => { const text = event.clipboardData.getData('text'); if (parseHubReference(text)?.kind === 'model') { setQuery(text.trim()); openReference(text); event.preventDefault(); } }} />
        <Button variant="primary" disabled={busy || !token.trim()}>{busy ? 'Searching…' : link ? 'Open model' : 'Search'}</Button>
      </form>
      <div className="hub-filters" role="group" aria-label="Filters">
        <SlidersHorizontal size={16} aria-hidden="true" className="hub-filters-icon" />
        <Select aria-label="Task" value={filters.task} options={TASK_OPTIONS} onChange={event => change('task', event.target.value)} />
        <Select aria-label="Size" value={filters.size} options={SIZE_OPTIONS} onChange={event => change('size', event.target.value)} />
        <Select aria-label="Format and quantization" value={filters.format} options={FORMAT_OPTIONS} onChange={event => change('format', event.target.value)} />
        <Select aria-label="Licence" value={filters.license} options={LICENSE_OPTIONS} onChange={event => change('license', event.target.value)} />
        <Select aria-label="Sort" value={filters.sort} options={SORT_OPTIONS} onChange={event => change('sort', event.target.value)} />
        <Checkbox label="Fits my hardware" checked={filters.fits} disabled={!capacity} onChange={event => change('fits', event.target.checked)} />
        {active > 0 && <Button type="button" size="sm" variant="quiet" onClick={reset}>Clear</Button>}
      </div>
      <p className="hub-capacity" role="status"><Cpu size={14} aria-hidden="true" className="hub-capacity-icon" /><span>{capacity
        ? <>Comparing with <strong>{capacity.name}</strong>, {formatMemory(capacity.bytes)} {capacity.kind === 'accelerator' ? 'GPU memory' : 'memory'}</>
        : <>Connect a computer under <a href="#infrastructure">Infrastructure</a> to see which models fit.</>}</span></p>
      <HubAccount token={token} onChange={setConnection} />
    </div>

    {error && <p className="error-text" role="alert">{error}</p>}
    {searching ? <div className="hub-results" aria-busy={busy}>
      <div className="hub-results-head">
        <h3>{busy ? 'Searching Hugging Face…' : `${shown.length} ${shown.length === 1 ? 'model' : 'models'}`}</h3>
        {hidden > 0 && <span className="muted">{hidden} hidden because they don’t fit your hardware</span>}
        <Button type="button" size="sm" variant="quiet" onClick={reset}>Back to staff picks</Button>
      </div>
      {!busy && !shown.length && !error && <EmptyState title="No models match" description="Try a shorter search or remove a filter." />}
      <ul className="hub-grid">{shown.map(model => <li key={model.repo_id}><HubCard model={model} capacity={capacity} now={now} onDownload={() => onDownload(presetFor({ model }))} onDetails={() => setDetails({ repo: model.repo_id })} /></li>)}</ul>
    </div> : <>
      {linked && <div className="hub-collection hub-mine">
        <div className="hub-collection-head">
          <h3>Your models</h3>
          <p className="muted">Models on @{connection?.username}{connection && connection.organizations.length ? ' and your organizations' : ''}, private ones included. Newest first.</p>
          {mine && mine.results.length > 0 && mine.owners.length > 1 && <SegmentedControl className="hub-owner-filter" label="Owner" value={owner} onChange={setOwner} options={ownerOptions(mine.owners, mine.results)} />}
        </div>
        {mineError && <p className="muted" role="status">Your models are unavailable: {mineError}</p>}
        {!mine && !mineError && <p className="muted" role="status">Loading your models…</p>}
        {mine && mine.unavailable.length > 0 && <p className="muted">Couldn’t list {mine.unavailable.join(', ')}.</p>}
        {mine && !mine.results.length && <EmptyState title="No models on your account yet" description="Models you push to Hugging Face, or fine-tune here and publish, will show up here." />}
        {mine && mine.results.length > 0 && <ul className="hub-grid">{mine.results.filter(row => !owner || row.owner === owner).slice(0, 12).map(model => <li key={model.repo_id}><HubCard model={model} capacity={capacity} now={now} onDownload={() => onDownload(presetFor({ model }))} onDetails={() => setDetails({ repo: model.repo_id })} /></li>)}</ul>}
      </div>}
      {picksError && <p className="muted" role="status">Staff picks are unavailable: {picksError}</p>}
      {featured.length > 0 && <div className="hub-featured">
        <h3>Staff picks</h3>
        <ul className="hub-grid hub-grid-featured">{featured.map(item => <li key={item.repo_id}><HubCard model={item} pick={item.pick} capacity={capacity} now={now} featured busy={resolving === item.repo_id} onDownload={() => void choose({ model: item, pick: item.pick })} onDetails={() => setDetails(pickDetails(item.pick))} /></li>)}</ul>
      </div>}
      {picks?.collections.map(collection => {
        const rows = pickList.filter(item => item.pick.collection === collection.id && !item.pick.featured);
        if (!rows.length) return null;
        return <div key={collection.id} className="hub-collection">
          <div className="hub-collection-head"><h3>{collection.title}</h3><p className="muted">{collection.description}</p></div>
          <ul className="hub-grid">{rows.map(item => <li key={item.repo_id}><HubCard model={item} pick={item.pick} capacity={capacity} now={now} busy={resolving === item.repo_id} onDownload={() => void choose({ model: item, pick: item.pick })} onDetails={() => setDetails(pickDetails(item.pick))} /></li>)}</ul>
        </div>;
      })}
      {picks && filters.fits && !pickList.length && <EmptyState title="No staff picks fit this hardware" description="Turn off “Fits my hardware” or search for a smaller model." />}
      {picks && <p className="hub-note muted">{picks.note} Reviewed {picks.reviewed}.</p>}
    </>}
    <ModelCard token={token} repo={details?.repo || null} pick={details?.pick} capacity={capacity} onClose={() => setDetails(null)} onDownload={preset => { setDetails(null); onDownload(preset); }} />
  </section>;
}

/** Picks that download as GGUF open the GGUF repo's card, where the quantization files are. */
function pickDetails(pick: StaffPick) {
  return { repo: pick.recommended_format === 'gguf' && pick.gguf_repo ? pick.gguf_repo : pick.repo_id, pick };
}

function HubCard({ model, pick, capacity, now, featured, busy, onDownload, onDetails }: { model: HubModel; pick?: StaffPick; capacity: Capacity | null; now: number; featured?: boolean; busy?: boolean; onDownload(): void; onDetails(): void }) {
  const [owner, repo] = model.repo_id.split('/');
  const { fit, quantization, required } = modelFit(model, capacity);
  const params = compactParameters(model.parameters);
  const context = compactContext(model.context_length);
  const quants = model.quantizations.slice(0, 4);
  const updated = relativeDate(model.last_modified, now);
  const title = pick?.name || repo;
  return <article className={featured ? 'hub-card hub-card-featured' : 'hub-card'} aria-label={title}>
    <header className="hub-card-head">
      <span className="hub-avatar" data-tone={avatarTone(pick?.publisher || owner)} aria-hidden="true">{(pick?.publisher || owner).slice(0, 1).toUpperCase()}</span>
      <div className="hub-card-title">
        <h4><button type="button" className="hub-card-link" onClick={onDetails}>{title}</button></h4>
        <span className="hub-card-owner" title={model.repo_id}>{pick ? model.repo_id : owner}</span>
      </div>
      {(capacity || fit !== 'unknown') && <Badge tone={FIT_TONE[fit]} title={required ? `About ${formatMemory(required)} at ${quantization}` : undefined}>{FIT_LABEL[fit]}</Badge>}
    </header>
    {pick ? <p className="hub-card-summary">{pick.summary}</p> : <p className="hub-card-summary muted">{[model.task?.replace(/-/g, ' '), model.architecture, model.base_model && `from ${model.base_model}`].filter(Boolean).join(' · ') || 'No task listed'}</p>}
    <ul className="hub-facts" aria-label="Facts">
      {params && <li><strong>{params}</strong> params{pick?.effective_parameters ? ` (${compactParameters(pick.effective_parameters)} effective)` : ''}</li>}
      {context && <li>{context}</li>}
      <li>{licenseLabel(model.license)}</li>
      {required && <li title="Weights plus a modest context. Longer contexts need more.">~{formatMemory(required)} at {quantization}</li>}
    </ul>
    <div className="hub-tags">
      {model.gated && <Badge tone="caution">Access required</Badge>}
      {model.private && <Badge tone="info">Private</Badge>}
      {pick?.tags.filter(tag => tag !== 'Access required').map(tag => <Badge key={tag} tone={tag === 'Fine-tune ready' ? 'info' : 'neutral'}>{tag}</Badge>)}
      {!pick && model.formats.map(format => <Badge key={format} tone="info">{format === 'gguf' ? 'GGUF' : format === 'mlx' ? 'MLX' : 'Safetensors'}</Badge>)}
      {quants.map(item => <span key={item} className="hub-quant">{item}</span>)}
      {model.quantizations.length > quants.length && <span className="hub-quant">+{model.quantizations.length - quants.length}</span>}
    </div>
    <footer className="hub-card-foot">
      {!pick && <span className="hub-stats">
        <span title="Downloads in the last 30 days"><Download size={14} aria-hidden="true" />{compactCount(model.downloads)}</span>
        <span title="Likes"><Heart size={14} aria-hidden="true" />{compactCount(model.likes)}</span>
        {updated && <span>Updated {updated}</span>}
      </span>}
      <span className="hub-card-actions">
        <Button type="button" size="sm" variant="quiet" onClick={onDetails} aria-label={`Details for ${title}`}>Details</Button>
        <LinkButton size="sm" variant="quiet" icon href={`https://huggingface.co/${model.repo_id}`} target="_blank" rel="noreferrer" aria-label={`Open ${model.repo_id} on Hugging Face`}><ExternalLink size={14} aria-hidden="true" /></LinkButton>
        <Button type="button" size="sm" variant={featured ? 'primary' : 'secondary'} disabled={busy} onClick={onDownload} aria-label={`Download ${title}`}><Download size={14} aria-hidden="true" />{busy ? 'Preparing…' : 'Download'}</Button>
      </span>
    </footer>
  </article>;
}
