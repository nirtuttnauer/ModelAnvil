import { EmptyState } from '../components/shared/Feedback';
import { TrafficCapture } from '../components/operations/TrafficCapture';
import { PanelRightOpen, RefreshCw } from 'lucide-react';
import { ContextTip } from '../components/shared/ContextTip';
import { Button, Checkbox, Disclosure, Field, FileInput, LinkButton, Notice, RecordTable, Section, Select, StatusBadge, TextControl, When } from '../components/ui';
import { apiRequest, apiPage, nextPagePath, errorMessage } from '../api/client';
import { resourceHash } from '../api/resource-routes';
import { useDraft, DraftIndicator } from '../components/shared/Draft';
import { DataInspector } from '../components/shared/DataInspector';
import { SegmentBar } from '../components/shared/Charts';
import { DatasetVersionInspector } from '../components/datasets/DatasetVersionInspector';
import { DatasetMixer } from '../components/datasets/DatasetMixer';
import { HubDatasetImport } from '../components/datasets/HubDatasetImport';
import { DeleteDataset } from '../components/deletion/DeleteDataset';
import { useCallback, useEffect, useId, useRef, useState } from 'react';
import type { FormEvent } from 'react';
import { DatasetClientError, loadDatasetFirstPages, prepareUploadedDataset } from '../api/datasets';
import type { PrepareUploadedDatasetOptions, Dataset, DatasetFirstPages, DatasetRevision, PreparedDataset, DatasetSourceFormat } from '../api/datasets';
import { t, tp } from '../i18n';
import './styles/datasets.css';
import { madeName } from '../api/made-names';

export interface DatasetsPageProps {
  token: string;
  refreshKey?: number;
}

function safeMessage(error: unknown): string {
  return error instanceof DatasetClientError ? error.message : t('data.failed');
}

const SAMPLE = [
  { schema_version: '1.0', sample_id: 'a0000000-0000-0000-0000-000000000001', source_group_id: 'sample-group-1', blocks: [{ block_id: 'prompt', type: 'text', text: 'Generate a vector search icon in clean SVG format.' }], provenance: { source_snapshot_ref: 'snap-1', source_record_key: 'rec-1', content_sha256: 'd9423de59862f0cabd8a79165d2cf9dab32ab2b7c3928b21c99f827cdf26ac28' } },
  { schema_version: '1.0', sample_id: 'a0000000-0000-0000-0000-000000000002', source_group_id: 'sample-group-1', blocks: [{ block_id: 'response', type: 'text', text: '<svg viewBox="0 0 24 24"><circle cx="11" cy="11" r="8"/><path d="m21 21-4.35-4.35"/></svg>' }], provenance: { source_snapshot_ref: 'snap-1', source_record_key: 'rec-2', content_sha256: '4797c843099942d81df4c5ad0e73b1e5799a97581a56bcaa499fe92a726e71c6' } },
];

export function DatasetsPage({ token, refreshKey }: DatasetsPageProps) {
  const formId = useId();
  const draft = useDraft('dataset-import', { name: '', sourceFormat: 'training' as DatasetSourceFormat, textField: 'text', groupField: '', chunkCharacters: '', splitSeed: '0', validationPercent: '10', testPercent: '10', detect: false as boolean, dedup: false as boolean, uploadProgress: '', query: '' });
  const [name, setName] = draft.field('name');
  const [detect, setDetect] = draft.field('detect'), [dedup, setDedup] = draft.field('dedup');
  const [uploadProgress, setUploadProgress] = draft.field('uploadProgress'), [query, setQuery] = draft.field('query');
  const [preview, setPreview] = useState<{ split_counts: Record<string, number>; source_group_count: number; recipe_digest: string; [key: string]: unknown } | null>(null);
  const [previewLoading, setPreviewLoading] = useState(false), [stage, setStage] = useState('');
  const previewRequest = useRef<AbortController | null>(null);
  const [file, setFile] = useState<File | null>(null);
  const [sourceFormat, setSourceFormat] = draft.field('sourceFormat');
  const [textField, setTextField] = draft.field('textField');
  const [groupField, setGroupField] = draft.field('groupField');
  const [chunkCharacters, setChunkCharacters] = draft.field('chunkCharacters');
  const [splitSeed, setSplitSeed] = draft.field('splitSeed');
  const [validationPercent, setValidationPercent] = draft.field('validationPercent');
  const [testPercent, setTestPercent] = draft.field('testPercent');
  const [pages, setPages] = useState<DatasetFirstPages | null>(null);
  const [listingLoading, setListingLoading] = useState(false);
  const [listError, setListError] = useState<string | null>(null);
  const [uploadLoading, setUploadLoading] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [prepared, setPrepared] = useState<PreparedDataset | null>(null);
  const [selectedRevision, setSelectedRevision] = useState<DatasetRevision | null>(null);
  const tokenRef = useRef(token);
  const listToken = useRef<string | null>(null);
  const preparedToken = useRef<string | null>(null);
  const mounted = useRef(false);
  const listRequest = useRef(0);
  const uploadLocked = useRef(false);
  const lastRefreshKey = useRef<number | undefined>(undefined);
  tokenRef.current = token;

  useEffect(() => { mounted.current = true; return () => { mounted.current = false; }; }, []);

  const refresh = useCallback(async () => {
    const requestNumber = ++listRequest.current;
    const requestToken = tokenRef.current;
    if (!requestToken?.trim()) { setListingLoading(false); setPages(null); setSelectedRevision(null); listToken.current = null; return; }
    setListingLoading(true); setListError(null); setPages(null); setSelectedRevision(null); listToken.current = null;
    try {
      const result = await loadDatasetFirstPages({ token: requestToken });
      if (!mounted.current || requestNumber !== listRequest.current) return;
      if (tokenRef.current !== requestToken) { setListError(t('data.credentialsChangedLoading')); return; }
      listToken.current = requestToken;
      setPages(result);
    } catch (error) {
      if (mounted.current && requestNumber === listRequest.current) setListError(safeMessage(error));
    } finally {
      if (mounted.current && requestNumber === listRequest.current) setListingLoading(false);
    }
  }, []);

  useEffect(() => {
    if (refreshKey !== undefined && refreshKey !== lastRefreshKey.current) { lastRefreshKey.current = refreshKey; void refresh(); }
  }, [refreshKey, refresh]);

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (uploadLocked.current || listingLoading) return;
    setPrepared(null); preparedToken.current = null; setUploadError(null);
    if (!file) { setUploadError(t('data.selectFile')); return; }
    if (!preview) { setUploadError(t('data.previewFirst')); return; }
    if (!validationPercent.trim() || !testPercent.trim()) { setUploadError(t('data.splitsRequired')); return; }
    const requestToken = tokenRef.current;
    uploadLocked.current = true; setUploadLoading(true);
    try {
      const result = await prepareUploadedDataset({
        file, name, token: requestToken, splitSeed, sourceFormat, detect, dedup,
        ...(uploadProgress ? { resume: JSON.parse(uploadProgress) as PrepareUploadedDatasetOptions['resume'] } : {}),
        onProgress: (state, message) => { setUploadProgress(JSON.stringify(state)); if (mounted.current) setStage(message); },
        textField: sourceFormat === 'csv' || sourceFormat === 'json' ? textField : 'text',
        groupField: sourceFormat === 'csv' || sourceFormat === 'json' ? groupField : '',
        chunkCharacters: chunkCharacters ? Number(chunkCharacters) : undefined,
        validationPercent: Number(validationPercent), testPercent: Number(testPercent),
      });
      if (!mounted.current) return;
      if (tokenRef.current !== requestToken) { setUploadError(t('data.credentialsChangedPreparing')); return; }
      preparedToken.current = requestToken;
      // Clearing the preview disables Prepare until the user previews again, so one click cannot publish twice.
      setUploadProgress(''); setStage(''); setPrepared(result); setPreview(null);
      void refresh();
    } catch (error) {
      if (mounted.current) {
        const partial = error instanceof DatasetClientError && error.step !== 'Input validation';
        setUploadError(safeMessage(error) + (partial ? ` ${t('data.partial')}` : ''));
      }
    } finally {
      uploadLocked.current = false;
      if (mounted.current) setUploadLoading(false);
    }
  }

  function useExampleFile() {
    setSourceFormat('jsonl');
    setFile(new File([SAMPLE.map(row => JSON.stringify(row)).join('\n') + '\n'], 'sample-envelopes.jsonl', { type: 'application/x-ndjson' }));
    setName(`Interactive SVG Sample (${Date.now().toString().slice(-4)})`);
  }

  const preparationOptions = () => ({ split_seed: splitSeed, source_format: sourceFormat,
    text_field: sourceFormat === 'csv' || sourceFormat === 'json' ? textField : 'text',
    group_field: sourceFormat === 'csv' || sourceFormat === 'json' ? groupField || null : null,
    chunk_characters: chunkCharacters ? Number(chunkCharacters) : null,
    validation_percent: Number(validationPercent), test_percent: Number(testPercent), detect, dedup });
  useEffect(() => { previewRequest.current?.abort(); setPreview(null); setPreviewLoading(false); return () => previewRequest.current?.abort(); }, [file, sourceFormat, textField, groupField, chunkCharacters, splitSeed, validationPercent, testPercent, detect, dedup]);
  async function previewSource() {
    if (!file) { setUploadError(t('data.selectToPreview')); return; }
    const c = new AbortController(); previewRequest.current?.abort(); previewRequest.current = c;
    setPreviewLoading(true); setUploadError(null);
    const form = new FormData(); form.append('file', file); form.append('configuration', JSON.stringify(preparationOptions()));
    try { const result = await apiRequest<NonNullable<typeof preview>>('/api/v1/datasets/preview/', token, { method: 'POST', body: form, signal: c.signal }); if (!c.signal.aborted) setPreview(result); }
    catch (e) { if (!c.signal.aborted) setUploadError(errorMessage(e)); } finally { if (!c.signal.aborted) setPreviewLoading(false); }
  }
  async function more(kind: 'datasets' | 'revisions') {
    if (!pages?.[kind].next) return;
    setListingLoading(true); setListError(null);
    const path = kind === 'datasets' ? '/api/v1/datasets/' : '/api/v1/dataset-revisions/';
    try {
      const page = await apiPage<Dataset | DatasetRevision>(nextPagePath(pages[kind].next!, path), token);
      setPages(current => current ? { ...current, [kind]: { ...page, results: [...current[kind].results, ...page.results] } } : current);
    } catch (e) { setListError(errorMessage(e)); } finally { setListingLoading(false); }
  }
  const visiblePages = listToken.current === token ? pages : null;
  const visiblePrepared = preparedToken.current === token ? prepared : null;
  const visibleRevision = visiblePages ? selectedRevision : null;
  const busy = listingLoading || uploadLoading;
  const validation = Number(validationPercent), test = Number(testPercent);
  const validSplits = validationPercent.trim() !== '' && testPercent.trim() !== '' && Number.isInteger(validation) && Number.isInteger(test) && validation >= 0 && test >= 0 && validation + test < 100;
  const structured = sourceFormat === 'csv' || sourceFormat === 'json';
  const needle = query.trim().toLowerCase();
  const datasets = visiblePages?.datasets.results.filter(item => `${item.name} ${madeName(item.name)} ${item.dataset_id}`.toLowerCase().includes(needle)) ?? [];
  const revisions = visiblePages?.revisions.results.filter(item => `${item.revision_id} ${item.dataset} ${item.dataset_name ?? ""} ${madeName(item.dataset_name ?? "")} ${item.revision_no}`.toLowerCase().includes(needle)) ?? [];
  // current_revision is the revision's database key, not its version number.
  const currentVersionLabel = (item: Dataset) => {
    if (item.current_revision == null) return t('common.none');
    const revision = visiblePages?.revisions.results.find(candidate => candidate.id === item.current_revision);
    return revision ? t('data.version', { number: revision.revision_no }) : t('data.published');
  };
  const emptyMessage = listingLoading ? t('run.loading') : listError ? t('data.couldNotLoad') : t('data.nothingLoaded');

  const library = <>
    <Section title={t('data.datasets')} description={t('data.datasetsDescription')} aria-busy={listingLoading} actions={<>
      <div className="datasets-toolbar"><label className="datasets-search"><span className="datasets-visually-hidden">{t('data.search')}</span><Field type="search" placeholder={t('data.search')} value={query} onChange={e => setQuery(e.target.value)} /></label>
      <Button type="button" onClick={() => void refresh()} disabled={busy || !token.trim()}><RefreshCw size={15} aria-hidden="true" />{listingLoading ? t('run.loading') : t('run.refresh')}</Button></div>
    </>}>
      {listError && <Notice tone="error" role="alert">{listError}</Notice>}
      <div className="table-scroll" role="region" aria-label={t('data.datasetsTable')} tabIndex={0}>
        <RecordTable>
          <caption>{visiblePages && (needle || datasets.length) ? t('data.datasetsCount', { shown: datasets.length, total: visiblePages.datasets.results.length }) : t('data.datasets')}</caption>
          <thead><tr><th scope="col">{t('data.set')}</th><th scope="col">{t('data.currentVersion')}</th><th scope="col">{t('run.created')}</th><th scope="col"><span className="datasets-visually-hidden">{t('common.actions')}</span></th></tr></thead>
          <tbody>{datasets.map(item => <tr key={item.dataset_id}>
            <td><strong>{madeName(item.name)}</strong>{item.description && <small className="muted">{item.description}</small>}</td>
            <td>{currentVersionLabel(item)}</td><td><When value={item.created_at} /></td>
            <td className="datasets-row-end"><DeleteDataset token={token} id={item.dataset_id} name={madeName(item.name)} onDeleted={() => void refresh()} /></td>
          </tr>)}{!datasets.length && <tr><td colSpan={4}>{visiblePages ? <EmptyState kind={visiblePages.datasets.results.length ? 'search' : 'datasets'} title={visiblePages.datasets.results.length ? t('data.noMatch') : t('data.noDatasets')} /> : <span className="muted">{emptyMessage}</span>}</td></tr>}</tbody>
        </RecordTable>
      </div>
      {visiblePages?.datasets.next && <div data-ui="actions"><Button disabled={listingLoading} onClick={() => void more('datasets')}>{t('data.moreDatasets')}</Button></div>}
      <Section title={t('data.versions')} level={3} description={t('data.versionsDescription')} className="datasets-versions">
        <div className={`datasets-split${visibleRevision ? ' datasets-split-open' : ''}`}>
          <div className="table-scroll" role="region" aria-label={t('data.versionsTable')} tabIndex={0}>
            <RecordTable>
              <caption>{visiblePages && (needle || revisions.length) ? t('data.versionsCount', { shown: revisions.length, total: visiblePages.revisions.results.length }) : t('data.versions')}</caption>
              <thead><tr><th scope="col">{t('train.details.version')}</th><th scope="col">{t('data.set')}</th><th scope="col">{t('data.examples')}</th><th scope="col">{t('train.col.status')}</th><th scope="col">{t('data.published')}</th><th scope="col"><span className="sr-only">{t('data.inspect')}</span></th></tr></thead>
              <tbody>{revisions.map(item => <tr key={item.revision_id} className={visibleRevision?.revision_id === item.revision_id ? 'datasets-selected-row' : undefined}>
                <td>{t('data.version', { number: item.revision_no })}</td><td>{madeName(item.dataset_name ?? '') || t('data.datasetNumber', { id: item.dataset })}</td><td>{item.row_count ?? t('data.notPrepared')}</td><td><StatusBadge status={item.state} /></td>
                <td>{item.published_at ? <When value={item.published_at} /> : t('data.notPublished')}</td>
                <td className="datasets-row-end"><Button type="button" variant="quiet" size="sm" icon onClick={() => setSelectedRevision(item)} aria-label={t('data.inspectVersion', { number: item.revision_no })} title={t('data.inspect')}><PanelRightOpen size={16} aria-hidden="true" /></Button></td>
              </tr>)}{!revisions.length && <tr><td colSpan={6}>{visiblePages ? <EmptyState kind={visiblePages.revisions.results.length ? 'search' : 'datasets'} title={visiblePages.revisions.results.length ? t('data.noVersionMatch') : t('data.noVersions')} /> : <span className="muted">{emptyMessage}</span>}</td></tr>}</tbody>
            </RecordTable>
          </div>
          {visibleRevision && <DatasetVersionInspector key={visibleRevision.revision_id} revision={visibleRevision} onClose={() => setSelectedRevision(null)} />}
        </div>
        {visiblePages?.revisions.next && <div data-ui="actions"><Button disabled={listingLoading} onClick={() => void more('revisions')}>{t('data.moreVersions')}</Button></div>}
      </Section>
    </Section>
  </>;
  // Returning users come here for their datasets, so the library leads once there is one; new users start with import and upload.
  const libraryFirst = (visiblePages?.datasets.results.length ?? 0) > 0;

  return <div className="datasets-page">
    <ContextTip id="datalab-versions">{t('data.tip')}</ContextTip>
    {libraryFirst && library}
    <HubDatasetImport token={token} disabled={uploadLoading} onUse={(hubFile, hubName) => { setUploadProgress(''); setStage(''); setSourceFormat('training'); setFile(hubFile); setName(hubName); }} />
    <Section variant="card" title={t('data.upload.title')} description={t('data.upload.description')}>
      {!token.trim() && <p className="muted">{t('data.connectFirst')}</p>}
      <form onSubmit={event => void submit(event)} aria-busy={uploadLoading} className="datasets-form">
        <fieldset disabled={uploadLoading} className="datasets-fieldset">
          <div className="datasets-grid">
            <TextControl label={t('guided.datasetName')} id={`${formId}-name`} name="dataset-name" value={name} onChange={event => setName(event.target.value)} required autoComplete="off" />
            <Select label={t('data.format')} id={`${formId}-format`} value={sourceFormat} onChange={event => setSourceFormat(event.target.value as DatasetSourceFormat)}>
              <option value="training">{t('data.format.training')}</option><option value="jsonl">{t('data.format.jsonl')}</option><option value="csv">{t('data.format.csv')}</option>
              <option value="json">{t('data.format.json')}</option><option value="docx">{t('data.format.docx')}</option><option value="pdf">{t('data.format.pdf')}</option>
            </Select>
            {structured && <>
              <TextControl label={t('data.textField')} id={`${formId}-text-field`} value={textField} onChange={event => setTextField(event.target.value)} required maxLength={128} />
              <TextControl label={t('data.groupField')} hint={t('data.groupFieldHint')} id={`${formId}-group-field`} value={groupField} onChange={event => setGroupField(event.target.value)} maxLength={128} />
            </>}
            <FileInput className="datasets-wide" label={t('data.sourceFile')} selectedName={file?.name ?? null} id={`${formId}-file`} name="dataset-file" accept={sourceFormat === 'training' ? '.jsonl,.json,.csv' : `.${sourceFormat}`}
              hint={t('data.sourceFileHint')} onChange={event => setFile(event.target.files?.[0] ?? null)} />
          </div>
          <Disclosure summary={t('data.splitOptions')}>
            <div className="datasets-grid">
              <TextControl label={t('data.validationPercent')} id={`${formId}-validation`} name="validation-percent" type="number" min="0" max="99" step="1" required value={validationPercent} onChange={event => setValidationPercent(event.target.value)} />
              <TextControl label={t('data.testPercent')} id={`${formId}-test`} name="test-percent" type="number" min="0" max="99" step="1" required value={testPercent} onChange={event => setTestPercent(event.target.value)} />
              <TextControl label={t('data.splitSeed')} id={`${formId}-seed`} name="split-seed" value={splitSeed} onChange={event => setSplitSeed(event.target.value)} autoComplete="off" />
              <Select label={t('data.chunk')} hint={t('data.chunkHint')} id={`${formId}-chunk`} value={chunkCharacters} onChange={event => setChunkCharacters(event.target.value)}>
                <option value="">{t('data.keepRows')}</option>{[128, 256, 512, 1024, 2048, 4096].map(size => <option key={size} value={size}>{t('data.characters', { count: size })}</option>)}
              </Select>
              <Checkbox label={t('data.detect')} checked={detect} onChange={e => setDetect(e.target.checked)} />
              <Checkbox label={t('data.dedup')} checked={dedup} onChange={e => setDedup(e.target.checked)} />
            </div>
            {validSplits ? <SegmentBar data={[{ label: t('guided.split.train'), value: 100 - validation - test }, { label: t('guided.split.validation'), value: validation }, { label: t('guided.split.test'), value: test }]} unit={t('chart.percent')} /> : <p className="datasets-error" role="status">{t('data.wholePercent')}</p>}
            <p className="muted">{t('data.targetsOnly')}</p>
          </Disclosure>
          <Disclosure summary={t('data.formats')} variant="quiet">
            <ul className="muted datasets-formats">
              <li>{t('data.formats.chat')} <code>messages</code>, <code>prompt</code>/<code>response</code>, <code>text</code></li>
              <li>{t('data.formats.envelope')}</li>
              <li>{t('data.formats.docx')}</li>
              <li>{t('data.formats.pdf')}</li>
            </ul>
          </Disclosure>
          <div className="datasets-actions">
            <DraftIndicator draft={draft} disabled={uploadLoading} />
            <div data-ui="actions">
              <Button type="button" variant="quiet" onClick={useExampleFile}>{t('data.example')}</Button>
              <Button type="button" disabled={!file || previewLoading || uploadLoading} onClick={() => void previewSource()}>{previewLoading ? t('data.parsing') : t('data.preview')}</Button>
              {uploadProgress && <Button type="button" onClick={() => { setUploadProgress(''); setStage(''); }}>{t('data.newImport')}</Button>}
              <Button variant="primary" type="submit" disabled={!token.trim() || !preview}>{uploadLoading ? t('data.preparing') : uploadProgress ? t('data.retryImport') : t('data.prepare')}</Button>
            </div>
          </div>
        </fieldset>
      </form>
      {stage && <p role="status" className="muted">{stage}</p>}
      {uploadError && <Notice tone="error" role="alert">{uploadError}</Notice>}
      {preview && <div className="datasets-preview">
        <p><strong>{tp('data.sourceGroups', preview.source_group_count)}</strong> · {Object.entries(preview.split_counts).map(([key, value]) => `${key} ${value}`).join(' · ')}</p>
        {((Number(validationPercent) > 0 && !preview.split_counts.validation) || (Number(testPercent) > 0 && !preview.split_counts.test)) && <Notice tone="caution" role="alert">{t('data.emptyHeldOut')}</Notice>}
        {structured && !groupField && <p className="muted">{t('data.rowsSplitAlone')}</p>}
        <Disclosure summary={t('data.rawPreview')} variant="quiet"><DataInspector value={preview} /></Disclosure>
      </div>}
      {visiblePrepared && <Notice tone="success" role="status">
        <span><strong>{t('data.publishedVersion', { number: visiblePrepared.revision.revision_no })}</strong> {madeName(visiblePrepared.dataset.name)} · {visiblePrepared.revision.row_count == null ? t('train.form.unknownExamples') : t('train.form.examples', { count: visiblePrepared.revision.row_count })}</span>
        <span data-ui="actions"><LinkButton variant="primary" href={`#training?dataset_revision=${encodeURIComponent(visiblePrepared.revision.revision_id)}`}>{t('data.fineTuneWith')}</LinkButton><LinkButton href={resourceHash('dataset-revision', visiblePrepared.revision.revision_id)}>{t('data.openVersion')}</LinkButton></span>
      </Notice>}
    </Section>

    <DatasetMixer token={token} revisions={visiblePages?.revisions.results ?? []} onPublished={() => void refresh()} />
    <TrafficCapture token={token} />

    {!libraryFirst && library}
  </div>;
}

export default DatasetsPage;
