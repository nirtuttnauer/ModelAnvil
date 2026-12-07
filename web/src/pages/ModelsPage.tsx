import { useCallback, useEffect, useRef, useState } from 'react';
import { Button, Dialog, Field, LinkButton, Notice, Section, Tab, TabList } from '../components/ui';
import { apiPage, errorMessage, nextPagePath } from '../api/client';
import { allResources } from '../api/resources';
import { ResourceState } from '../components/ResourceState';
import { EmptyState } from '../components/Feedback';
import { AddModelForm } from '../components/models/AddModelForm';
import { ModelHub } from '../components/models/ModelHub';
import type { ModelPreset } from '../api/model-hub';
import { ModelList } from '../components/models/ModelList';
import { ModelInspector } from '../components/models/ModelInspector';
import { ModelImports } from '../components/models/ModelImports';
import { ManualRegistration } from '../components/models/ManualRegistration';
import { useModelImports } from '../components/models/useModelImports';
import { RegisterTokenizerModal, RegisterModelVersionModal } from '../components/PrerequisiteModals';
import type { Model, ModelVersion } from '../api/models';
import './models.css';
import { useFunTitle } from '../components/delight/useFun';

const endpoint = '/api/v1/models/';
type ModelsTab = 'discover' | 'library';
const TABS: { value: ModelsTab; label: string }[] = [{ value: 'discover', label: 'Discover' }, { value: 'library', label: 'My models' }];

function initialTab(): ModelsTab | null {
  const value = new URLSearchParams(window.location.hash.split('?')[1] ?? '').get('tab');
  return value === 'discover' || value === 'library' ? value : null;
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
  const count = loading || error ? null : filtered.length === models.length ? `${models.length} ${models.length === 1 ? 'model' : 'models'}` : `${filtered.length} of ${models.length} models`;

  const tab: ModelsTab = chosenTab || (!loading && !error && !models.length ? 'discover' : 'library');
  const tabBar = <TabList label="Models">
    {TABS.map((item, index) => <Tab key={item.value} ref={element => { tabRefs.current[index] = element; }} id={`models-tab-${item.value}`} aria-controls={`models-panel-${item.value}`}
      aria-selected={tab === item.value} tabIndex={tab === item.value ? 0 : -1} onClick={() => selectTab(item.value)}
      onKeyDown={event => {
        const next = event.key === 'ArrowRight' || event.key === 'ArrowLeft' ? (index + 1) % TABS.length : event.key === 'Home' ? 0 : event.key === 'End' ? TABS.length - 1 : null;
        if (next !== null) { event.preventDefault(); selectTab(TABS[next].value); tabRefs.current[next]?.focus(); }
      }}>{item.label}{item.value === 'library' && models.length > 0 && <span className="models-tab-count">{models.length}</span>}</Tab>)}
  </TabList>;

  return <div className="models-page">
    {tabBar}
    <div id="models-panel-discover" role="tabpanel" aria-labelledby="models-tab-discover" hidden={tab !== 'discover'}>
      {tab === 'discover' && <ModelHub token={token} onDownload={download} />}
    </div>
    <div id="models-panel-library" role="tabpanel" aria-labelledby="models-tab-library" hidden={tab !== 'library'} className="models-library">
    <Section title="Registered models" actions={<>
      <Field className="models-search" aria-label="Search models" placeholder="Search models" value={query} onChange={event => setQuery(event.target.value)} />
      <Button type="button" variant="primary" disabled={!ready} onClick={() => setAdding(true)}>Add model</Button>
    </>}>
      {notice && <Notice tone="success" role="status">{notice}</Notice>}
      <ResourceState loading={loading && !models.length} error={error} onRetry={() => void load()} />
      <div className={current ? 'models-split models-split-open' : 'models-split'}>
        <div className="models-main">
          {count && <p className="muted models-count">{count}</p>}
          {!loading && !error && !filtered.length && <EmptyState title={models.length ? 'No models match your search.' : funTitle('No models yet', 'fun.empty.models')} description={models.length ? 'Try a shorter name, or clear the search.' : 'Start with the model recommended for this computer, or add any model from Hugging Face or local files.'}
            action={models.length ? <Button type="button" variant="quiet" size="sm" onClick={() => setQuery('')}>Clear search</Button> : <><LinkButton variant="primary" size="sm" href="#get-started">Set up the recommended model</LinkButton><Button type="button" variant="quiet" size="sm" disabled={!ready} onClick={() => setAdding(true)}>Add a model</Button></>} />}
          <ModelList models={filtered} versions={versions} selected={selected} onSelect={id => setSelected(value => value === id ? null : id)} />
          {next && <Button type="button" disabled={loading} onClick={() => void more()}>Load more models</Button>}
        </div>
        {current && <ModelInspector key={current.model_id} model={current} versions={versions} onClose={() => setSelected(null)} />}
      </div>
    </Section>
    <ManualRegistration token={token} versions={versions} onRegistered={registered} onRegisterTokenizer={() => setShowTokenizerModal(true)} onRegisterModelVersion={() => setShowModelModal(true)} />
    </div>
    <ModelImports imports={imports.imports} storage={imports.storage} busy={imports.busy} error={imports.error} onChange={(item, action) => void imports.change(item, action)} onClearPartials={imports.clearPartials} />
    {notice && tab === 'discover' && <Notice tone="success" role="status">{notice}</Notice>}
    <Dialog title={preset ? `Download ${preset.name}` : 'Add a model'} description={preset ? 'We pinned the latest commit and checked the files. Choose where to download it and accept the licence.' : 'Search Hugging Face or import local model files into this project.'} open={adding} onClose={() => { setAdding(false); setPreset(undefined); }} size="lg">
      {adding && <AddModelForm token={token} onImported={registered} preset={preset} />}
    </Dialog>
    <RegisterTokenizerModal token={token} isOpen={showTokenizerModal} onClose={() => setShowTokenizerModal(false)} onSuccess={() => registered('Tokenizer registered.')} />
    <RegisterModelVersionModal token={token} isOpen={showModelModal} onClose={() => setShowModelModal(false)} onSuccess={() => registered('Model version registered.')} />
  </div>;
}
