import { Identifier } from '../components/shared/Identifier';
import { Button, Dialog, Disclosure, FileInput, KeyValueList, MultilineControl, Notice, Section, Select, StatusBadge, TextControl } from '../components/ui';
import { EmptyState } from '../components/shared/Feedback';
import { RetrievalEvidenceCard } from '../components/context/RetrievalEvidenceCard';
import { InspectorPanel } from '../components/shared/InspectorPanel';
import { useDraft, DraftIndicator } from '../components/shared/Draft';
import { DataInspector } from '../components/shared/DataInspector';
import { useEffect, useId, useRef, useState } from 'react';
import { apiPage, apiRequest, errorMessage } from '../api/client';
import { ResourceState } from '../components/shared/ResourceState';
import { statusLabel } from '../api/status';
import { BarChart, ChartPanel } from '../components/shared/Charts';
import './styles/ml-pages.css';
import { EmbeddingIndexBuild } from '../components/context/EmbeddingIndexBuild';
import { RAGAnswers } from '../components/context/RAGAnswers';
import { RetrievalComparison } from '../components/context/RetrievalComparison';
import { FolderSync } from '../components/context/FolderSync';
import { t } from '../i18n';

interface KB { id?: number; knowledge_base_id: string; name: string; description: string }
interface Index { index_id: string; knowledge_base: number; revision_no: number; status: string; chunk_count: number; source_pins?: { embeddings_generated?: boolean } & Record<string, unknown> }
interface Chunk { chunk_id: string; text: string; score: number; metadata: Record<string, unknown> }

export function ClusterExplorerPage({ token = '', refreshKey = 0 }: { token?: string; refreshKey?: number }) {
  const createFormId = useId(), importFormId = useId();
  const draft = useDraft('rag-author', { showForm: false as boolean, name: '', description: '', showImport: false as boolean, baseId: '', documentTitle: '', documentContent: '', sourceUri: '', index: '', query: '', topK: '5' });
  const [bases, setBases] = useState<KB[]>([]);
  const [indexes, setIndexes] = useState<Index[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [index, setIndex] = draft.field('index');
  const [query, setQuery] = draft.field('query');
  const [topK, setTopK] = draft.field('topK');
  const [results, setResults] = useState<Chunk[]>([]);
  const [selectedId, setSelectedId] = useState('');
  const [queried, setQueried] = useState(false);
  const [busy, setBusy] = useState(false);
  const [showForm, setShowForm] = draft.field('showForm');
  const [name, setName] = draft.field('name');
  const [description, setDescription] = draft.field('description');
  const [showImport, setShowImport] = draft.field('showImport');
  const [baseId, setBaseId] = draft.field('baseId');
  const [documentTitle, setDocumentTitle] = draft.field('documentTitle');
  const [documentContent, setDocumentContent] = draft.field('documentContent');
  const [sourceUri, setSourceUri] = draft.field('sourceUri');
  const [notice, setNotice] = useState('');
  const [retry, setRetry] = useState(0);
  const [moreAvailable, setMoreAvailable] = useState(false);
  const searchGeneration = useRef(0);
  const selected = results.find(chunk => chunk.chunk_id === selectedId);
  const selectedRank = results.findIndex(chunk => chunk.chunk_id === selectedId) + 1;
  const selectedIndex = indexes.find(item => item.index_id === index);
  const [mode, setMode] = useState('lexical'); const [evidenceRefresh, setEvidenceRefresh] = useState(0);
  const [embeddingsOpen, setEmbeddingsOpen] = useState(false); const [answersOpen, setAnswersOpen] = useState(false); const [comparisonOpen, setComparisonOpen] = useState(false); const [folderOpen, setFolderOpen] = useState(false);
  const semantic = !!selectedIndex?.source_pins?.embeddings_generated; const queryMode = semantic ? mode : 'lexical';

  useEffect(() => { setNotice(''); }, [token]);
  useEffect(() => {
    const controller = new AbortController();
    searchGeneration.current += 1; setResults([]); setQueried(false); setBases([]); setIndexes([]); setLoading(true); setError(null);
    Promise.all([apiPage<KB>('/api/v1/knowledge-bases/', token, controller.signal), apiPage<Index>('/api/v1/index-versions/', token, controller.signal)])
      .then(([b, i]) => { if (!controller.signal.aborted) { setBases(b.results); setIndexes(i.results); setMoreAvailable(!!b.next || !!i.next); setIndex(current => i.results.some(item => item.index_id === current) ? current : ''); } })
      .catch(e => { if (!controller.signal.aborted) setError(errorMessage(e)); })
      .finally(() => { if (!controller.signal.aborted) setLoading(false); });
    return () => { controller.abort(); searchGeneration.current += 1; };
  }, [token, refreshKey, retry]);

  async function create(event: React.FormEvent) {
    event.preventDefault(); setBusy(true); setError(null);
    try {
      const created = await apiRequest<KB>('/api/v1/knowledge-bases/', token, { method: 'POST', body: JSON.stringify({ name: name.trim(), description: description.trim() }) });
      setBaseId(created.knowledge_base_id); setShowForm(false); setShowImport(true); setName(''); setDescription(''); setRetry(value => value + 1); setNotice(t('clu.created', { name: name.trim() }));
    } catch(e) { setError(errorMessage(e)); } finally { setBusy(false); }
  }
  async function importDocument(event: React.FormEvent) {
    event.preventDefault(); setBusy(true); setError(null); clearResults();
    try {
      const created = await apiRequest<Index>(`/api/v1/knowledge-bases/${baseId}/index/`, token, { method: 'POST', body: JSON.stringify({ documents: [{ title: documentTitle.trim(), content: documentContent, ...(sourceUri.trim() ? { source_uri: sourceUri.trim() } : {}) }] }) });
      setIndex(created.index_id); setShowImport(false); setDocumentContent(''); setRetry(value => value + 1);
      setNotice(t('clu.indexReady', { revision: String(created.revision_no), count: String(created.chunk_count) }));
    } catch(e) { setError(errorMessage(e)); } finally { setBusy(false); }
  }
  async function readDocument(file?: File) {
    if (!file) return;
    if (file.size > 500000) { setError(t('clu.fileTooLarge')); return; }
    try { setDocumentContent(await file.text()); setDocumentTitle(file.name); setSourceUri(`upload:${file.name}`); }
    catch(e) { setError(errorMessage(e)); }
  }
  function clearResults() { searchGeneration.current += 1; setResults([]); setSelectedId(''); setQueried(false); }
  async function search(event: React.FormEvent) {
    event.preventDefault(); setBusy(true); setError(null); clearResults();
    const generation = searchGeneration.current;
    try {
      const body = await apiRequest<{ results: Chunk[] }>(`/api/v1/index-versions/${index}/query/`, token, { method: 'POST', body: JSON.stringify({ query: query.trim(), mode: queryMode, top_k: Number(topK) }) });
      if (generation === searchGeneration.current) { setResults(body.results); setSelectedId(body.results[0]?.chunk_id || ''); setQueried(true); setEvidenceRefresh(v => v + 1); }
    } catch(e) { if (generation === searchGeneration.current) setError(errorMessage(e)); } finally { setBusy(false); }
  }
  const ready = !!token.trim();

  return <div className="ml-page">
    <Section title={t('clu.title')} description={t('clu.desc')} actions={<>
      <Button type="button" variant="primary" disabled={!ready || busy || !bases.length} onClick={() => setShowImport(true)}>{t('clu.importBuild')}</Button>
      <Button type="button" disabled={!ready || busy} onClick={() => setShowForm(true)}>{t('clu.newBase')}</Button>
    </>}>
      <ResourceState loading={loading && !indexes.length && !bases.length} error={error} onRetry={() => setRetry(value => value + 1)} />
      {notice && <Notice tone="success" role="status">{notice}</Notice>}
      <form data-ui="form" onSubmit={search}>
        <DraftIndicator draft={draft} disabled={busy} />
        <div data-ui="field-grid">
          <Select label={t('clu.indexVersion')} required value={index} onChange={event => { setIndex(event.target.value); clearResults(); }}>
            <option value="">{t('clu.chooseIndex')}</option>{indexes.map(item => <option key={item.index_id} value={item.index_id}>{t('clu.indexOption', { kb: String(item.knowledge_base), revision: String(item.revision_no), status: statusLabel(item.status), count: String(item.chunk_count) })}</option>)}
          </Select>
          {semantic && <Select label={t('clu.searchMode')} value={mode} onChange={event => { setMode(event.target.value); clearResults(); }} options={[{ value: 'lexical', label: t('clu.lexical') }, { value: 'dense', label: t('clu.semantic') }, { value: 'hybrid', label: t('clu.hybrid') }]} />}
          <Select label={t('clu.resultsCount')} value={topK} onChange={event => { setTopK(event.target.value); clearResults(); }} options={[5, 10, 20].map(count => ({ value: String(count), label: t('clu.chunks', { count: String(count) }) }))} />
          <div data-span="full"><TextControl label={t('clu.query')} required value={query} onChange={event => { setQuery(event.target.value); clearResults(); }} placeholder={t('clu.queryPlaceholder')} /></div>
        </div>
        <div data-ui="actions">
          <Button variant="primary" disabled={busy || loading || !index || !query.trim()}>{busy ? t('clu.querying') : t('clu.run')}</Button>
          {selectedIndex && <span className="muted">{t('clu.modeSummary', { mode: queryMode === 'dense' ? t('clu.semantic') : queryMode === 'hybrid' ? t('clu.hybrid') : t('clu.lexical'), revision: String(selectedIndex.revision_no), count: selectedIndex.chunk_count.toLocaleString() })}</span>}
          {selectedIndex && <StatusBadge status={selectedIndex.status} />}
        </div>
      </form>
      {!loading && !indexes.length && <p className="muted">{t('clu.noIndexes')}</p>}
      <div data-ui="split" data-open={selected ? '' : undefined}>
        <div className="ml-list">
          {queried && <p className="muted">{t('clu.returned', { count: String(results.length), top: topK })}</p>}
          {results.map((chunk, rank) => <RetrievalEvidenceCard key={chunk.chunk_id} chunk={chunk} rank={rank + 1} query={query} selected={selected?.chunk_id === chunk.chunk_id} onSelect={() => setSelectedId(chunk.chunk_id)} />)}
          {!results.length && <EmptyState kind="search" title={busy ? t('clu.retrieving') : queried ? t('clu.noMatches') : t('clu.explore')} description={queried ? t('clu.tryMore') : t('clu.runLexical')} />}
          <ChartPanel title={t('clu.ranking')} description={t('clu.rankingDesc')}>
            <BarChart data={results.map((chunk, rank) => ({ label: t('clu.chunkN', { n: String(rank + 1) }), value: chunk.score, color: selected?.chunk_id === chunk.chunk_id ? 0 : 4 }))} unit={t('clu.lexicalScore')} emptyMessage={queried ? t('clu.noChunks') : t('clu.selectAndRun')} />
          </ChartPanel>
        </div>
        {selected && <InspectorPanel key={selected.chunk_id} eyebrow={t('clu.sourceChunk')} title={t('clu.chunkN', { n: String(selectedRank) })} closeLabel={t('clu.closeChunk')} onClose={() => setSelectedId('')}>
          <p className="ml-prose" dir="auto">{selected.text}</p>
          <KeyValueList items={[{ label: t('clu.lexicalScore'), value: selected.score }, { label: t('clu.chunkId'), value: <Identifier value={selected.chunk_id} label={t('clu.chunkId')} display="code" /> }]} />
          <Disclosure summary={t('clu.metadata')} variant="quiet"><DataInspector value={selected.metadata} /></Disclosure>
          <p className="ml-footnote">{t('clu.footnote')}</p>
        </InspectorPanel>}
      </div>
    </Section>
    <Disclosure summary={t('clu.embeddings')} variant="card" open={embeddingsOpen} onToggle={event => setEmbeddingsOpen(event.currentTarget.open)}>{embeddingsOpen && <EmbeddingIndexBuild key={token} token={token} source={selectedIndex} refreshKey={refreshKey} onReady={id => { setIndex(id); clearResults(); setRetry(v => v + 1); }} />}</Disclosure>
    {selectedIndex && <Disclosure summary={t('clu.grounded')} variant="card" open={answersOpen} onToggle={event => setAnswersOpen(event.currentTarget.open)}>{answersOpen && <RAGAnswers key={`generation:${token}:${selectedIndex.index_id}`} token={token} indexId={selectedIndex.index_id} semantic={semantic} refreshKey={refreshKey + evidenceRefresh} />}</Disclosure>}
    {selectedIndex && <Disclosure summary={t('clu.comparison')} variant="card" open={comparisonOpen} onToggle={event => setComparisonOpen(event.currentTarget.open)}>{comparisonOpen && <RetrievalComparison key={`${token}:${selectedIndex.index_id}`} token={token} index={selectedIndex} indexes={indexes} query={query} cutoff={Number(topK)} mode={queryMode} refreshKey={refreshKey + evidenceRefresh} knowledgeBaseId={bases.find(base => base.id === selectedIndex.knowledge_base)?.knowledge_base_id} onSourcesChanged={() => { clearResults(); setRetry(v => v + 1); setEvidenceRefresh(v => v + 1); }} />}</Disclosure>}
    <Disclosure summary={t('clu.folder')} variant="card" open={folderOpen} onToggle={event => setFolderOpen(event.currentTarget.open)}>{folderOpen && <FolderSync key={token} token={token} bases={bases} onIndex={id => { setIndex(id); clearResults(); setRetry(v => v + 1); setNotice(t('clu.folderSynced')); }} />}</Disclosure>
    <Disclosure summary={t('clu.bases')} variant="card">
      {!loading && !error && !bases.length && <p className="muted">{t('clu.noBases')}</p>}
      {bases.length > 0 && <div className="ml-cards">{bases.map(base => <article className="ml-card" key={base.knowledge_base_id}><h3>{base.name}</h3><p dir="auto">{base.description || t('clu.noDescription')}</p><Identifier value={base.knowledge_base_id} label={t('clu.baseId')} display="code" /></article>)}</div>}
      {moreAvailable && <p className="muted">{t('clu.morePages')}</p>}
    </Disclosure>
    <Dialog title={t('clu.newBase')} description={t('clu.newBaseDesc')} open={showForm} onClose={() => setShowForm(false)}
      footer={<><Button type="button" disabled={busy} onClick={() => setShowForm(false)}>{t('common.cancel')}</Button><Button form={createFormId} type="submit" variant="primary" disabled={busy || !name.trim()}>{t('clu.createBase')}</Button></>}>
      <form id={createFormId} data-ui="form" onSubmit={create}>
        <DraftIndicator draft={draft} disabled={busy} />
        <TextControl label={t('clu.baseName')} required value={name} onChange={event => setName(event.target.value)} maxLength={200} />
        <TextControl label={t('clu.description')} value={description} onChange={event => setDescription(event.target.value)} />
      </form>
    </Dialog>
    <Dialog title={t('clu.importTitle')} description={t('clu.importDesc')} open={showImport} onClose={() => setShowImport(false)} size="lg"
      footer={<><Button type="button" disabled={busy} onClick={() => setShowImport(false)}>{t('common.cancel')}</Button><Button form={importFormId} type="submit" variant="primary" disabled={busy || !baseId || !documentTitle.trim() || !documentContent.trim()}>{busy ? t('clu.building') : t('clu.buildLexical')}</Button></>}>
      <form id={importFormId} data-ui="form" onSubmit={importDocument}>
        <DraftIndicator draft={draft} disabled={busy} />
        <div data-ui="field-grid">
          <Select label={t('clu.base')} required value={baseId} onChange={event => setBaseId(event.target.value)}><option value="">{t('clu.chooseCollection')}</option>{bases.map(base => <option key={base.knowledge_base_id} value={base.knowledge_base_id}>{base.name}</option>)}</Select>
          <FileInput label={t('clu.textFile')} accept=".txt,.md,.csv,text/plain,text/markdown,text/csv" onChange={event => { void readDocument(event.target.files?.[0]); }} />
          <TextControl label={t('clu.docTitle')} required maxLength={255} value={documentTitle} onChange={event => setDocumentTitle(event.target.value)} />
          <TextControl label={t('clu.sourceUri')} hint={t('clu.sourceUriHint')} maxLength={512} value={sourceUri} onChange={event => setSourceUri(event.target.value)} placeholder={t('clu.sourceUriPlaceholder')} />
          <div data-span="full"><MultilineControl label={t('clu.docText')} required rows={8} maxLength={500000} value={documentContent} onChange={event => setDocumentContent(event.target.value)} /></div>
        </div>
      </form>
    </Dialog>
  </div>;
}
