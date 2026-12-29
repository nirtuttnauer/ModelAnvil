import { Fragment, useEffect, useRef, useState } from 'react';
import { Button, Checkbox, Disclosure, FileInput, KeyValueList, SegmentedControl, Select, TextControl } from '../ui';
import { useDraft, DraftIndicator } from '../shared/Draft';
import { Identifier } from '../shared/Identifier';
import { ModelHardwareFit } from './ModelHardwareFit';
import { useHardwareInventory } from '../training/useHardwareInventory';
import { savedModelFiles, validateModelFiles, type ModelFileRef } from '../../api/model-files';
import { workerHardware, type ModelMemory } from '../../api/model-hardware';
import { apiRequest, errorMessage, getActiveProjectId } from '../../api/client';
import type { ModelPreset } from '../../api/model-hub';
import { t, tp } from '../../i18n';

interface HubModel { repo_id: string; revision: string; task: string; license: string; gated: boolean; architecture: string }
interface Plan extends HubModel { format: string; byte_size: number; parameters_count: number | null; files: Record<string, unknown>; training_supported: boolean; memory_requirements?: ModelMemory }
interface Imported { candidate_id: string | null }

const COMMIT = /^[a-f0-9]{40}$/;

/** The "Add a model" form: search the Hub or upload local files, then import a verified snapshot. */
export function AddModelForm({ token, onImported, preset }: { token: string; onImported(message: string): void; preset?: ModelPreset }) {
  const hardware = useHardwareInventory(token);
  const workers = hardware.workers.filter(worker => worker.connection_state === 'connected' && worker.capabilities.model_import && ['available', 'busy'].includes(worker.status));
  const pools = [...new Map(workers.map(worker => [worker.pool, worker])).values()];
  const draft = useDraft('model-import', { mode: 'local' as 'hub' | 'local', query: 'SmolLM2', repo: '', revision: '', format: 'safetensors', filename: '', name: '', license: '', pool: '', importKey: '', uploadedJSON: '{}' });
  const actionRequest = useRef<AbortController | null>(null);
  const [uploadedJSON, setUploadedJSON] = draft.field('uploadedJSON');
  const uploaded = savedModelFiles(uploadedJSON);
  const setUploaded = (refs: Record<string, ModelFileRef>) => setUploadedJSON(JSON.stringify(refs));
  const [mode, setMode] = draft.field('mode');
  const [query, setQuery] = draft.field('query');
  const [results, setResults] = useState<HubModel[]>([]);
  const [repo, setRepo] = draft.field('repo');
  const [revision, setRevision] = draft.field('revision');
  const [format, setFormat] = draft.field('format');
  const [filename, setFilename] = draft.field('filename');
  const [name, setName] = draft.field('name');
  const [plan, setPlan] = useState<Plan | null>(null);
  const [license, setLicense] = draft.field('license');
  const [accepted, setAccepted] = useState(false);
  const [files, setFiles] = useState<File[]>([]);
  const localSizes = new Map([...Object.entries(uploaded).map(([file, ref]) => [file, ref.byte_size] as const), ...files.map(file => [file.name, file.size] as const)]);
  const localWeightBytes = [...localSizes].filter(([file]) => file.endsWith('.safetensors') || file.endsWith('.gguf')).reduce((sum, [, size]) => sum + size, 0);
  const [pool, setPool] = draft.field('pool');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [progress, setProgress] = useState('');
  const [importKey, setImportKey] = draft.field('importKey');
  useEffect(() => () => actionRequest.current?.abort(), []);
  // Any connected computer that can download will do; the choice is under Technical details.
  useEffect(() => { if (mode === 'hub' && !pool && pools.length) setPool(String(pools[0].pool)); }, [mode, pool, pools, setPool]);
  function changed() { setPlan(null); setAccepted(false); setImportKey(''); }
  async function search(event: React.FormEvent) {
    event.preventDefault(); setBusy(true); setError('');
    try { setResults((await apiRequest<{ results: HubModel[] }>(`/api/v1/model-imports/search/?q=${encodeURIComponent(query)}`, token)).results); }
    catch (e) { setError(errorMessage(e)); } finally { setBusy(false); }
  }
  async function inspect(target = { repo, revision, format, filename }) {
    setBusy(true); setError(''); setAccepted(false);
    try {
      const result = await apiRequest<Plan>('/api/v1/model-imports/inspect/', token, { method: 'POST', body: JSON.stringify({ repo_id: target.repo, revision: target.revision, format: target.format, ...(target.format === 'gguf' ? { filename: target.filename } : {}) }) });
      setPlan(result); setLicense(result.license); setImportKey(crypto.randomUUID());
    } catch (e) { setError(errorMessage(e)); } finally { setBusy(false); }
  }
  /** The commit a repository is at now, so nobody has to look one up. */
  async function latestCommit(id: string) {
    setBusy(true);
    try {
      const found = (await apiRequest<{ results: HubModel[] }>(`/api/v1/model-imports/search/?q=${encodeURIComponent(id)}`, token)).results.find(item => item.repo_id === id)?.revision || '';
      if (!found) setError(t('addm.noCommit'));
      return found;
    } catch (e) { setError(errorMessage(e)); return ''; } finally { setBusy(false); }
  }
  async function check() {
    setError('');
    const pinned = revision || await latestCommit(repo.trim());
    if (!COMMIT.test(pinned)) return;
    setRevision(pinned);
    await inspect({ repo: repo.trim(), revision: pinned, format, filename });
  }
  const presetApplied = useRef(false);
  useEffect(() => {
    // A model chosen in the hub fills the form, pins the latest commit and checks the snapshot right away.
    if (!preset || presetApplied.current || !token.trim()) return;
    presetApplied.current = true;
    setMode('hub'); changed(); setRepo(preset.repo); setName(preset.name); setFormat(preset.format); setFilename(preset.filename || '');
    void (async () => {
      let pinned = preset.revision || '';
      if (!COMMIT.test(pinned)) pinned = await latestCommit(preset.repo);
      setRevision(pinned);
      if (COMMIT.test(pinned)) await inspect({ repo: preset.repo, revision: pinned, format: preset.format, filename: preset.filename || '' });
    })();
  }, [preset, token]);
  async function acquire(event: React.FormEvent) {
    event.preventDefault(); setBusy(true); setError('');
    const controller = new AbortController(); actionRequest.current = controller; const project = getActiveProjectId();
    const key = importKey || crypto.randomUUID(); setImportKey(key);
    try {
      const refs: Record<string, ModelFileRef> = { ...uploaded };
      if (mode === 'local') {
        validateModelFiles(files.filter(file => !refs[file.name]), refs);
        if (files.some(file => refs[file.name])) throw new Error(t('addm.alreadyVerified'));
        for (const file of files) {
          if (controller.signal.aborted || getActiveProjectId() !== project) return;
          setProgress(t('addm.verifying', { name: file.name }));
          const form = new FormData(); form.append('file', file);
          const ref = await apiRequest<ModelFileRef>('/api/v1/model-imports/upload-file/', token, { method: 'POST', body: form, signal: controller.signal });
          if (controller.signal.aborted) return;
          // The import accepts exactly the three immutable artifact reference fields.
          refs[file.name] = { artifact_id: ref.artifact_id, sha256: ref.sha256, byte_size: ref.byte_size };
          setUploaded({ ...refs });
        }
      }
      if (controller.signal.aborted || getActiveProjectId() !== project) return;
      const imported = await apiRequest<Imported>('/api/v1/model-imports/', token, { method: 'POST', signal: controller.signal, body: JSON.stringify({ name, accepted_license: license, idempotency_key: key,
        ...(mode === 'local' ? { files: refs, ...(format === 'mlx' ? { format } : {}) } : { repo_id: repo, revision, format, pool: Number(pool), ...(format === 'gguf' ? { filename } : {}) }) }) });
      if (controller.signal.aborted) return;
      draft.discard(); setFiles([]);
      onImported(imported.candidate_id ? t('addm.imported') : t('addm.queued'));
    } catch (e) { if (!controller.signal.aborted) setError(errorMessage(e)); }
    finally { if (!controller.signal.aborted) { setBusy(false); setProgress(''); } if (actionRequest.current === controller) actionRequest.current = null; }
  }
  const canImport = accepted && !!token.trim() && (mode === 'hub' ? !!plan && !!pool : files.length > 0 || Object.keys(uploaded).length > 0);
  return <div data-ui="form">
    <DraftIndicator draft={draft} disabled={busy} />
    <SegmentedControl label={t('addm.source')} value={mode} onChange={value => { setMode(value); changed(); }} options={[{ value: 'hub', label: 'Hugging Face' }, { value: 'local', label: t('addm.localFiles') }]} />
    {error && <p className="error-text" role="alert">{error}</p>}
    {hardware.error && <p className="muted" role="status">{t('addm.hardwareUnavailable', { error: hardware.error })}</p>}
    {mode === 'hub' && !preset && <>
      <form className="models-search-form" onSubmit={search}>
        <TextControl label={t('addm.searchHub')} value={query} maxLength={120} onChange={event => setQuery(event.target.value)} required />
        <Button disabled={busy || !token.trim()}>{t('hub.search')}</Button>
      </form>
      {results.length > 0 && <ul className="models-results">{results.map(item => <li key={item.repo_id}>
        <Button type="button" size="sm" disabled={busy} onClick={() => { changed(); setRepo(item.repo_id); setRevision(item.revision || ''); setName(item.repo_id.split('/')[1]); }}>{item.repo_id}</Button>
        <span>{item.architecture || item.task || t('addm.checkCompat')} · {item.license || t('hub.license.none')}{item.gated ? ` · ${t('hubdata.gated')}` : ''}</span>
      </li>)}</ul>}
    </>}
    <form data-ui="form" onSubmit={acquire}>
      <div data-ui="field-grid">
        <TextControl label={t('manual.modelName')} value={name} maxLength={180} onChange={event => { setName(event.target.value); setImportKey(''); }} required disabled={busy} />
        {mode === 'hub' ? <Fragment key="hub">
          <TextControl label={t('addm.repository')} value={repo} onChange={event => { setRepo(event.target.value); setRevision(''); changed(); }} placeholder="owner/model" required disabled={busy} />
          <Select label={t('addm.format')} value={format} onChange={event => { setFormat(event.target.value); changed(); }} disabled={busy}
            options={[{ value: 'safetensors', label: 'Safetensors' }, { value: 'gguf', label: 'GGUF' }, { value: 'mlx', label: 'MLX' }]} />
          {format === 'gguf' && <TextControl label={t('addm.ggufFile')} value={filename} onChange={event => { setFilename(event.target.value); changed(); }} required disabled={busy} />}
          <div data-span="full"><Disclosure summary={t('models.technical')} variant="quiet">
            <p className="muted">{t('addm.choicesHint')}</p>
            <div data-ui="field-grid">
              <TextControl label={t('addm.revision')} hint={t('addm.revisionHint')} value={revision} onChange={event => { setRevision(event.target.value); changed(); }} maxLength={40} disabled={busy} />
              <Select label={t('addm.pool')} value={pool} onChange={event => { setPool(event.target.value); setImportKey(''); }} disabled={busy}>
                <option value="">{t('addm.selectPool')}</option>{pools.map(worker => <option key={worker.pool} value={worker.pool}>{worker.pool_name}</option>)}
              </Select>
            </div>
          </Disclosure></div>
        </Fragment> : <Fragment key="local">
          <Select label={t('addm.localRuntime')} value={format === 'mlx' ? 'mlx' : 'safetensors'} onChange={event => { setFormat(event.target.value); changed(); }} disabled={busy}
            options={[{ value: 'safetensors', label: t('addm.automatic') }, { value: 'mlx', label: 'MLX' }]} />
          <TextControl label={t('addm.license')} value={license} maxLength={200} onChange={event => { setLicense(event.target.value); setAccepted(false); setImportKey(''); }} required disabled={busy} placeholder="apache-2.0" />
          <div data-span="full"><FileInput label={t('addm.files')} buttonLabel={t('addm.chooseFiles')} emptyLabel={t('addm.noFiles')} hint={t('addm.filesHint')} multiple accept=".safetensors,.gguf,.json,.model,.txt" disabled={busy}
            onChange={event => { setFiles(Array.from(event.target.files || [])); changed(); }} required={!Object.keys(uploaded).length} /></div>
        </Fragment>}
      </div>
      {mode === 'hub' && <div data-ui="actions">
        <Button type="button" disabled={busy || !repo || (!!revision && !COMMIT.test(revision))} onClick={() => void check()}>{t('addm.check')}</Button>
        {workers.length === 0 && <span className="muted">{t('addm.workerBefore')} <a href="#infrastructure">{t('nav.infrastructure')}</a> {t('addm.workerAfter')}</span>}
      </div>}
      {mode === 'hub' && plan && <>
        <KeyValueList columns={2} items={[
          { label: t('models.architecture'), value: plan.architecture || plan.task || plan.format },
          { label: t('hub.filter.size'), value: `${(plan.byte_size / 1024 ** 2).toFixed(1)} MiB · ${tp('dl.files', Object.keys(plan.files).length)}` },
          { label: t('models.parameters'), value: plan.parameters_count ? plan.parameters_count.toLocaleString() : t('common.notReported') },
          { label: t('models.license'), value: `${plan.license}${plan.gated ? ` · ${t('addm.needsHubAccess')}` : ''}` },
          { label: t('addm.training'), value: plan.training_supported ? t('addm.trainable') : t('addm.inferenceChecked') },
        ]} />
        <ModelHardwareFit headingLevel={3} memory={plan.memory_requirements} targets={hardware.workers.map(worker => workerHardware(worker, hardware.reportedAt))} />
      </>}
      {mode === 'local' && Object.keys(uploaded).length > 0 && <ul className="models-verified">{Object.entries(uploaded).map(([file, ref]) => <li key={file}>
        <strong>{file}</strong><span>{t('addm.verifiedBytes', { bytes: ref.byte_size.toLocaleString() })}</span><Identifier value={ref.sha256} label={t('addm.shaFor', { name: file })} />
        <Button type="button" size="sm" variant="quiet" disabled={busy} aria-label={t('addm.removeRef', { name: file })} onClick={() => { const refs = { ...uploaded }; delete refs[file]; setUploaded(refs); setImportKey(''); }}>{t('common.remove')}</Button>
      </li>)}</ul>}
      {mode === 'local' && !!localSizes.size && <ModelHardwareFit headingLevel={3} memory={{ weights_bytes: localWeightBytes || null, training: null }} />}
      <Checkbox label={t('addm.accept')} checked={accepted} onChange={event => setAccepted(event.target.checked)} disabled={busy || (mode === 'hub' && !plan)} required />
      <div data-ui="actions">
        <Button variant="primary" disabled={busy || !canImport}>{busy ? t('addm.importing') : t('addm.import')}</Button>
        {progress && <span role="status">{progress}</span>}
      </div>
    </form>
  </div>;
}
