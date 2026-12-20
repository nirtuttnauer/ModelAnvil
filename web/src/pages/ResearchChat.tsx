import { useEffect, useRef, useState } from 'react';
import './styles/research-chat.css';
import { Button, Disclosure, FileInput, MultilineControl, Notice, Section, Select, TextControl } from '../components/ui';
import { EmptyState, Feedback } from '../components/shared/Feedback';
import { DataInspector, TextContent } from '../components/shared/DataInspector';
import { ChatResponseContent } from '../components/shared/MarkdownResponse';
import { apiRequest, errorMessage } from '../api/client';
import { latestSearch, type WebSearchState } from '../api/research';
import { t } from '../i18n';

type Citation = { label: number; title: string; source_uri: string; span_start: number; span_end: number; chunk_id: string };
type Generation = { status: string; answer: string; citations: Citation[]; receipt: Record<string, unknown> };
type Session = { session_id: string; title: string; revision_no: number; evidence_available: boolean; memory: Record<string, unknown>;
  documents: { document_id: string; title: string; available: boolean; source_uri: string; metadata: Record<string, unknown> }[];
  turns: { question: string; generation: Generation }[]; research_steps: Record<string, unknown>[]; web_search?: WebSearchState };
type Catalog = { sessions: { session_id: string; title: string }[]; models: { id: string; name: string }[] };

export function ResearchChat({ token, refreshKey }: { token: string; refreshKey?: number }) {
  const [catalog, setCatalog] = useState<Catalog>({ sessions: [], models: [] });
  const [session, setSession] = useState<Session | null>(null);
  const [model, setModel] = useState(''), [title, setTitle] = useState(() => t('rchat.defaultTitle'));
  const [question, setQuestion] = useState(''), [urls, setUrls] = useState(''), [ocr, setOcr] = useState('');
  const [searchText, setSearchText] = useState(''), [indexSnippets, setIndexSnippets] = useState(true);
  const [maxTokens, setMaxTokens] = useState(64), [memoryTokens, setMemoryTokens] = useState(256);
  const [busy, setBusy] = useState(false), [loading, setLoading] = useState(true), [error, setError] = useState('');
  const abort = useRef<AbortController | null>(null);
  useEffect(() => {
    const c = new AbortController(); abort.current?.abort(); abort.current = c;
    setSession(null); setCatalog({ sessions: [], models: [] }); setModel(''); setQuestion(''); setUrls(''); setOcr(''); setSearchText(''); setError(''); setLoading(true); setBusy(false);
    void apiRequest<Catalog>('/api/v1/research-sessions/', token, { signal: c.signal }).then(data => {
      if (!c.signal.aborted) { setCatalog(data); setModel(data.models[0]?.id || ''); }
    }).catch(e => { if (!c.signal.aborted) setError(errorMessage(e)); }).finally(() => { if (!c.signal.aborted) setLoading(false); });
    return () => c.abort();
  }, [token, refreshKey]);
  async function load(id: string) {
    const c = new AbortController(); abort.current?.abort(); abort.current = c; setBusy(true); setError('');
    try { const value = await apiRequest<Session>(`/api/v1/research-sessions/${id}/`, token, { signal: c.signal }); if (!c.signal.aborted) setSession(value); }
    catch (e) { if (!c.signal.aborted) setError(errorMessage(e)); }
    finally { if (!c.signal.aborted) setBusy(false); }
  }
  async function mutate(path: string, data: Record<string, unknown> | FormData) {
    const c = new AbortController(); abort.current?.abort(); abort.current = c; setBusy(true); setError('');
    try {
      const value = await apiRequest<Session>(path, token, { method: 'POST', body: data instanceof FormData ? data : JSON.stringify(data), signal: c.signal });
      if (!c.signal.aborted) { setSession(value); setCatalog(current => ({ ...current, sessions: [{ session_id: value.session_id, title: value.title }, ...current.sessions.filter(s => s.session_id !== value.session_id)] })); }
    } catch (e) { if (!c.signal.aborted) setError(errorMessage(e)); }
    finally { if (!c.signal.aborted) setBusy(false); }
  }
  function action(name: string, data: Record<string, unknown> = {}) {
    if (session) return mutate(`/api/v1/research-sessions/${session.session_id}/${name}/`, { revision_no: session.revision_no, ...data });
  }
  return <div className="research-chat">
    <Section title={t('rchat.title')} description={t('rchat.desc')}>
      {error && <Notice role="alert" tone="error">{error}</Notice>}
      {loading ? <Feedback state="loading" title={t('rchat.loading')} /> : <>
        <div data-ui="field-grid">
          <Select label={t('rchat.saved')} disabled={busy} value={session?.session_id || ''} onChange={e => { if (e.target.value) void load(e.target.value); else setSession(null); }}><option value="">{t('rchat.newSession')}</option>{catalog.sessions.map(s => <option key={s.session_id} value={s.session_id}>{s.title}</option>)}</Select>
          {!session && <><TextControl label={t('rchat.sessionTitle')} value={title} maxLength={180} disabled={busy} onChange={e => setTitle(e.target.value)} />
            <Select label={t('rchat.model')} value={model} disabled={busy} onChange={e => setModel(e.target.value)}><option value="">{t('rchat.chooseModel')}</option>{catalog.models.map(m => <option key={m.id} value={m.id}>{m.name}</option>)}</Select></>}
        </div>
        {!session && <><p className="muted">{t('rchat.decoderNote')}</p>
          <div data-ui="actions"><Button type="button" variant="primary" disabled={busy || !model || !title.trim()} onClick={() => void mutate('/api/v1/research-sessions/', { title, model_version: model })}>{t('rchat.create')}</Button></div></>}
        {session && <div data-ui="actions"><Button type="button" disabled={busy} onClick={() => void load(session.session_id)}>{t('rchat.reload')}</Button><Button type="button" disabled={busy} onClick={() => setSession(null)}>{t('rchat.newSession')}</Button></div>}
      </>}
    </Section>
    {!loading && session && <>
      {!session.evidence_available && <Notice tone="caution">{t('rchat.evidenceMissing')}</Notice>}
      <Section title={t('rchat.sources')} description={t('rchat.sourcesDesc')}>
        <FileInput label={t('rchat.attach')} disabled={busy} accept=".pdf,.docx,.txt,.md,.py,.js,.ts,.tsx,.jsx,.json,.csv,.rs,.go,.java,.c,.cpp,.h,.css,.html,.sql,.sh,.yaml,.yml" onChange={e => {
          const file = e.target.files?.[0]; e.target.value = ''; if (!file) return;
          const data = new FormData(); data.set('file', file); data.set('revision_no', String(session.revision_no)); void mutate(`/api/v1/research-sessions/${session.session_id}/attach/`, data);
        }} />
        <Disclosure summary={t('rchat.ocr')} variant="quiet">
          <div data-ui="field-grid"><TextControl label={t('rchat.ocrId')} value={ocr} disabled={busy} onChange={e => setOcr(e.target.value)} /></div>
          <div data-ui="actions"><Button type="button" disabled={busy || !ocr.trim()} onClick={() => void action('attach-ocr', { request_id: ocr.trim() })}>{t('rchat.attachOcr')}</Button></div>
        </Disclosure>
        {session.web_search?.available ? <Disclosure summary={t('rchat.searchWith', { provider: session.web_search.provider ?? '' })} variant="quiet">
          <p className="muted"><span dir="auto">{session.web_search.sends}</span> {t('rchat.resultsFrom', { origin: session.web_search.origin ?? '' })}</p>
          <form data-ui="form" onSubmit={e => { e.preventDefault(); void action('search', { query: searchText.trim(), index_snippets: indexSnippets }); }}>
            <TextControl label={t('rchat.searchWeb')} value={searchText} maxLength={400} disabled={busy} onChange={e => setSearchText(e.target.value)} />
            <label className="research-search-option"><input type="checkbox" checked={indexSnippets} disabled={busy} onChange={e => setIndexSnippets(e.target.checked)} /> {t('rchat.addSnippets')}</label>
            <div data-ui="actions"><Button type="submit" disabled={busy || !searchText.trim()}>{t('rchat.search')}</Button></div>
          </form>
          {(() => { const found = latestSearch(session.research_steps); if (!found) return null;
            return found.results.length ? <ol className="research-search-results" aria-label={t('rchat.resultsFor', { query: found.query })}>{found.results.map(r => <li key={r.url}>
              <strong dir="auto">{r.title}</strong><TextContent text={r.url} />{r.snippet && <p className="muted" dir="auto">{r.snippet}</p>}
              <div data-ui="actions">{r.fetchable ? <Button type="button" size="sm" disabled={busy} onClick={() => void action('fetch', { urls: [r.url] })}>{t('rchat.fetchPage')}</Button>
                : <span className="muted">{t('rchat.approveOrigin', { origin: r.origin })}</span>}</div></li>)}</ol>
              : <EmptyState kind="search" title={t('rchat.noResults')} description={t('rchat.noResultsDesc', { provider: found.provider, query: found.query })} />; })()}
        </Disclosure> : session.web_search?.reason ? <p className="muted" dir="auto">{session.web_search.reason}</p> : null}
        <Disclosure summary={t('rchat.reviewedPages')} variant="quiet">
          <p className="muted">{t('rchat.fetchNote')}</p>
          <MultilineControl label={t('rchat.urls')} value={urls} disabled={busy} onChange={e => setUrls(e.target.value)} />
          <div data-ui="actions"><Button type="button" disabled={busy || !urls.trim()} onClick={() => void action('fetch', { urls: urls.split('\n').map(s => s.trim()).filter(Boolean) })}>{t('rchat.fetchPages')}</Button></div>
        </Disclosure>
        {session.documents.length ? <ul className="research-sources">{session.documents.map(d => <li key={d.document_id}><strong dir="auto">{d.title}</strong>{d.available ? <><TextContent text={d.source_uri} /><Disclosure summary={t('rchat.provenance')} variant="quiet"><DataInspector value={d.metadata} /></Disclosure><div data-ui="actions"><Button type="button" size="sm" disabled={busy} onClick={() => void action('remove-source', { document_id: d.document_id })}>{t('rchat.removeSource')}</Button></div></> : <p className="muted">{t('rchat.excluded')}</p>}</li>)}</ul>
          : <EmptyState kind="sources" title={t('rchat.noSources')} description={t('rchat.noSourcesDesc')} />}
        {!!session.research_steps.length && <Disclosure summary={t('rchat.steps')} variant="quiet"><DataInspector value={session.research_steps} /></Disclosure>}
      </Section>
      <Section title={t('rchat.ask')} description={t('rchat.askDesc')}>
        {session.turns.map((turn, i) => <article key={i} className="research-turn" aria-label={t('rchat.turn', { n: String(i + 1) })}><p><strong>{t('rchat.you')}</strong> <span dir="auto">{turn.question}</span></p>
          {turn.generation.answer ? <ChatResponseContent text={turn.generation.answer} /> : <p className="muted">{t('rchat.withheld', { status: turn.generation.status.replaceAll('_', ' ') })}</p>}
          {!!turn.generation.citations.length && <ul className="research-citations">{turn.generation.citations.map(c => <li key={c.chunk_id}>[{c.label}] <span dir="auto">{c.title}</span> — {t('rchat.characters', { start: String(c.span_start), end: String(c.span_end) })}<TextContent text={c.source_uri} /></li>)}</ul>}
          <Disclosure summary={t('rchat.receipt')} variant="quiet"><DataInspector value={turn.generation.receipt} /></Disclosure></article>)}
        <form data-ui="form" onSubmit={e => { e.preventDefault(); void action('ask', { question, max_tokens: maxTokens, memory_tokens: memoryTokens }); }}>
          <MultilineControl label={t('rchat.question')} value={question} maxLength={8192} disabled={busy} onChange={e => setQuestion(e.target.value)} />
          <div data-ui="field-grid"><TextControl label={t('rchat.outputLimit')} type="number" min={1} max={128} value={maxTokens} disabled={busy} onChange={e => setMaxTokens(Number(e.target.value))} /><TextControl label={t('rchat.historyLimit')} type="number" min={64} max={512} value={memoryTokens} disabled={busy} onChange={e => setMemoryTokens(Number(e.target.value))} /></div>
          <div data-ui="actions"><Button type="submit" variant="primary" disabled={busy || !question.trim() || !session.evidence_available || !session.documents.some(d => d.available)}>{busy ? t('rchat.working') : t('rchat.answer')}</Button></div>
        </form>
        <Disclosure summary={t('rchat.memory')} variant="quiet"><p className="muted">{t('rchat.memoryNote')}</p><DataInspector value={session.memory} /></Disclosure>
        <div data-ui="actions"><Button type="button" disabled={busy || !session.turns.length && session.evidence_available} onClick={() => void action('clear-memory')}>{t('rchat.clearMemory')}</Button></div>
      </Section>
    </>}
  </div>;
}
