import { useCallback, useEffect, useRef, useState } from 'react';
import { Button, Dialog, Field, LinkButton, Notice, Section, Tab, TabList } from '../components/ui';
import { apiPage, errorMessage, nextPagePath } from '../api/client';
import { allResources } from '../api/resources';
import { ResourceState } from '../components/shared/ResourceState';
import { EmptyState } from '../components/shared/Feedback';
import { AddModelForm } from '../components/models/AddModelForm';
import { ModelHub } from '../components/models/ModelHub';
import { OrganizationModels } from '../components/models/OrganizationModels';
import { getExchange } from '../api/passport';
import type { ModelPreset } from '../api/model-hub';
import { ModelList } from '../components/models/ModelList';
import { ModelInspector } from '../components/models/ModelInspector';
import { ModelImports } from '../components/models/ModelImports';
import { ManualRegistration } from '../components/models/ManualRegistration';
import { useModelImports } from '../components/models/useModelImports';
import { RegisterTokenizerModal, RegisterModelVersionModal } from '../components/models/PrerequisiteModals';
import type { Model, ModelVersion } from '../api/models';
import './styles/models.css';
import { useReviewOnly } from '../components/access/Access';
import { BUILD_MODEL_HASH } from '../api/model-spec';
import { useFunTitle } from '../components/delight/useFun';
import { t, tp } from '../i18n';

const endpoint = '/api/v1/models/';
type ModelsTab = 'discover' | 'library' | 'organization';
const tabLabel = (value: ModelsTab) => value === 'discover' ? t('models.tab.discover') : value === 'organization' ? t('exchange.tab') : t('models.tab.library');

function initialTab(): ModelsTab | null {
  const value = new URLSearchParams(window.location.hash.split('?')[1] ?? '').get('tab');
  return value === 'discover' || value === 'library' || value === 'organization' ? value : null;
}

export function ModelsPage({ token = '', refreshKey = 0 }: { token?: string; refreshKey?: number }) {
  const funTitle = useFunTitle();
  const [models, setModels] = useState<Model[]>([]);
  const [versions, setVersions] = useState<ModelVersion[]>([]);
  const [next, setNext] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [query, setQuery] = useState('');
  const [selected, setSelected] = useState<string | null>(null);
  const [adding, setAdding] = useState(false);
  const [preset, setPreset] = useState<ModelPreset | undefined>();
  const [chosenTab, setChosenTab] = useState<ModelsTab | null>(initialTab);
  const tabRefs = useRef<(HTMLButtonElement | null)[]>([]);
  const [notice, setNotice] = useState('');
  const [reloads, setReloads] = useState(0);
  const [showTokenizerModal, setShowTokenizerModal] = useState(false);
  const [showModelModal, setShowModelModal] = useState(false);
  const imports = useModelImports(token, refreshKey + reloads);
  const [exchangeOn, setExchangeOn] = useState(false);
  useEffect(() => {
    const controller = new AbortController();
    getExchange(token, controller.signal).then(state => setExchangeOn(state.enabled)).catch(() => setExchangeOn(false));
    return () => controller.abort();
  }, [token]);
  // Finding and adding models takes an engineer; a reviewer or viewer looks at the ones that are here.
  const reviewOnly = useReviewOnly();
  const TABS: ModelsTab[] = [...(reviewOnly ? [] : ['discover' as const]), 'library', ...(exchangeOn ? ['organization' as const] : [])];

  const load = useCallback(async (signal?: AbortSignal) => {
    setLoading(true); setError(null);
    const [page, list] = await Promise.allSettled([apiPage<Model>(endpoint, token, signal), allResources<ModelVersion>('/api/v1/model-versions/', token, signal)]);
    if (signal?.aborted) return;
    if (page.status === 'fulfilled') { setModels(page.value.results); setNext(page.value.next || null); }
    else { setModels([]); setError(errorMessage(page.reason)); }
    setVersions(list.status === 'fulfilled' ? list.value : []);
    setLoading(false);
  }, [token]);
  useEffect(() => { const controller = new AbortController(); void load(controller.signal); return () => controller.abort(); }, [load, refreshKey]);

  function registered(message: string) { setNotice(message); setAdding(false); setPreset(undefined); setChosenTab('library'); setReloads(count => count + 1); void load(); }
  function selectTab(value: ModelsTab) {
    setChosenTab(value);
    const [page] = window.location.hash.split('?');
    window.history.replaceState(null, '', `${page || '#models'}?tab=${value}`);
  }
  function download(next: ModelPreset) { setPreset(next); setAdding(true); }
  async function more() {
    if (!next) return;
    setLoading(true); setError(null);
    try {
      const page = await apiPage<Model>(nextPagePath(next, endpoint), token);
      setModels(current => [...current, ...page.results.filter(model => !current.some(item => item.model_id === model.model_id))]);
      setNext(page.next || null);
    } catch (e) { setError(errorMessage(e)); } finally { setLoading(false); }
  }

  const needle = query.trim().toLowerCase();
  const filtered = models.filter(model => !needle || `${model.name} ${model.description} ${model.intended_tasks.join(' ')}`.toLowerCase().includes(needle));
  const current = models.find(model => model.model_id === selected) || null;
  const ready = !!token.trim();
  const count = loading || error ? null : filtered.length === models.length ? tp('models.count', models.length) : t('models.countOf', { shown: filtered.length, total: models.length });

  const tab: ModelsTab = (chosenTab && TABS.includes(chosenTab) ? chosenTab : null) || (!reviewOnly && !loading && !error && !models.length ? 'discover' : 'library');
  const tabBar = <TabList label={t('nav.models')}>
    {TABS.map((item, index) => <Tab key={item} ref={element => { tabRefs.current[index] = element; }} id={`models-tab-${item}`} aria-controls={`models-panel-${item}`}
      aria-selected={tab === item} tabIndex={tab === item ? 0 : -1} onClick={() => selectTab(item)}
      onKeyDown={event => {
        const next = event.key === 'ArrowRight' || event.key === 'ArrowLeft' ? (index + 1) % TABS.length : event.key === 'Home' ? 0 : event.key === 'End' ? TABS.length - 1 : null;
        if (next !== null) { event.preventDefault(); selectTab(TABS[next]); tabRefs.current[next]?.focus(); }
      }}>{tabLabel(item)}{item === 'library' && models.length > 0 && <span className="models-tab-count">{models.length}</span>}</Tab>)}
  </TabList>;

  return <div className="models-page">
    {tabBar}
    <div id="models-panel-discover" role="tabpanel" aria-labelledby="models-tab-discover" hidden={tab !== 'discover'}>
      {tab === 'discover' && <ModelHub token={token} onDownload={download} />}
    </div>
    {exchangeOn && <div id="models-panel-organization" role="tabpanel" aria-labelledby="models-tab-organization" hidden={tab !== 'organization'}>
      {tab === 'organization' && <OrganizationModels token={token} onChanged={() => { setReloads(count => count + 1); void load(); }} />}
    </div>}
    <div id="models-panel-library" role="tabpanel" aria-labelledby="models-tab-library" hidden={tab !== 'library'} className="models-library">
    <Section title={t('models.registered')} actions={<>
      <Field className="models-search" aria-label={t('models.search')} placeholder={t('models.search')} value={query} onChange={event => setQuery(event.target.value)} />
      {!reviewOnly && <><Button type="button" disabled={!ready} onClick={() => setAdding(true)}>{t('models.add')}</Button>
      <LinkButton variant="primary" href={BUILD_MODEL_HASH}>{t('action.build')}</LinkButton></>}
    </>}>
      {notice && <Notice tone="success" role="status">{notice}</Notice>}
      <ResourceState loading={loading && !models.length} error={error} onRetry={() => void load()} />
      <div className={current ? 'models-split models-split-open' : 'models-split'}>
        <div className="models-main">
          {count && <p className="muted models-count">{count}</p>}
          {!loading && !error && !filtered.length && <EmptyState kind={models.length ? 'search' : 'models'} title={models.length ? t('models.noMatch') : funTitle(t('models.empty'), 'fun.empty.models')} description={models.length ? t('models.noMatchHint') : t('models.emptyHint')}
            action={models.length ? <Button type="button" variant="quiet" size="sm" onClick={() => setQuery('')}>{t('models.clearSearch')}</Button> : reviewOnly ? undefined : <><LinkButton variant="primary" size="sm" href="#get-started">{t('models.setupRecommended')}</LinkButton><Button type="button" variant="quiet" size="sm" disabled={!ready} onClick={() => setAdding(true)}>{t('models.addA')}</Button></>} />}
          <ModelList models={filtered} versions={versions} selected={selected} onSelect={id => setSelected(value => value === id ? null : id)} />
          {next && <Button type="button" disabled={loading} onClick={() => void more()}>{t('models.more')}</Button>}
        </div>
        {current && <ModelInspector key={current.model_id} model={current} versions={versions} token={token} onClose={() => setSelected(null)} />}
      </div>
    </Section>
    {!reviewOnly && <ManualRegistration token={token} versions={versions} onRegistered={registered} onRegisterTokenizer={() => setShowTokenizerModal(true)} onRegisterModelVersion={() => setShowModelModal(true)} />}
    </div>
    <ModelImports imports={imports.imports} storage={imports.storage} busy={imports.busy} error={imports.error} onChange={(item, action) => void imports.change(item, action)} onClearPartials={imports.clearPartials} />
    {notice && tab === 'discover' && <Notice tone="success" role="status">{notice}</Notice>}
    <Dialog title={preset ? t('models.download', { name: preset.name }) : t('models.addA')} description={preset ? t('models.downloadHint') : t('models.addHint')} open={adding} onClose={() => { setAdding(false); setPreset(undefined); }} size="lg">
      {adding && <AddModelForm token={token} onImported={registered} preset={preset} />}
    </Dialog>
    <RegisterTokenizerModal token={token} isOpen={showTokenizerModal} onClose={() => setShowTokenizerModal(false)} onSuccess={() => registered(t('models.tokenizerRegistered'))} />
    <RegisterModelVersionModal token={token} isOpen={showModelModal} onClose={() => setShowModelModal(false)} onSuccess={() => registered(t('models.versionRegistered'))} />
  </div>;
}
