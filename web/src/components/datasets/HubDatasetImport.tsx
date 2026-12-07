import { useState } from 'react';
import { CheckCircle2, Download, ExternalLink, Search } from 'lucide-react';
import { Badge, Button, Field, Notice, Section } from '../ui';
import { apiRequest, errorMessage } from '../../api/client';
import { formatMemory } from '../../api/model-hardware';
import { licenseLabel } from '../../api/model-hub';
import { datasetReference, defaultFile, fetchDatasetFile, fileDescription, importName, inspectPath, type HubDataset, type HubDatasetFile } from '../../api/hub-datasets';

/** Paste a Hugging Face dataset, pick one file at a pinned commit, and load it into the import form below. */
export function HubDatasetImport({ token, disabled, onUse }: { token: string; disabled?: boolean; onUse(file: File, name: string, source: string): void }) {
  const [query, setQuery] = useState('');
  const [dataset, setDataset] = useState<HubDataset | null>(null);
  const [choice, setChoice] = useState('');
  const [busy, setBusy] = useState<'' | 'inspect' | 'fetch'>('');
  const [error, setError] = useState('');
  const [loaded, setLoaded] = useState('');

  async function inspect() {
    const repo = datasetReference(query);
    if (!repo) { setError('Paste a Hugging Face dataset link, or owner/name.'); return; }
    setBusy('inspect'); setError(''); setDataset(null); setLoaded('');
    try { const value = await apiRequest<HubDataset>(inspectPath(repo), token); setDataset(value); setChoice(defaultFile(value)?.filename || ''); }
    catch (e) { setError(errorMessage(e)); }
    finally { setBusy(''); }
  }
  const selected: HubDatasetFile | undefined = dataset?.files.find(file => file.filename === choice && file.importable);
  async function use() {
    if (!dataset || !selected) return;
    setBusy('fetch'); setError('');
    try {
      const file = await fetchDatasetFile(token, dataset, selected);
      const source = `${dataset.repo_id}@${dataset.revision.slice(0, 7)}/${selected.filename}`;
      onUse(file, importName(dataset, selected), source);
      setLoaded(source);
    } catch (e) { setError(errorMessage(e)); }
    finally { setBusy(''); }
  }

  return <Section variant="card" title="Import from Hugging Face" description="Bring in a public, private or gated dataset. The file is pinned to the current commit, then prepared like any upload.">
    <form className="hub-dataset-search" onSubmit={event => { event.preventDefault(); void inspect(); }}>
      <Search size={16} aria-hidden="true" className="hub-dataset-search-icon" />
      <Field aria-label="Hugging Face dataset" placeholder="huggingface.co/datasets/owner/name, or owner/name" value={query} maxLength={300} onChange={event => setQuery(event.target.value)} disabled={disabled} />
      <Button type="submit" disabled={disabled || busy !== '' || !token.trim() || !query.trim()}>{busy === 'inspect' ? 'Looking…' : 'Find dataset'}</Button>
    </form>
    {error && <Notice tone="error" role="alert">{error}</Notice>}
    {dataset && <div className="hub-dataset">
      <div className="hub-dataset-head">
        <div>
          <h3>{dataset.pretty_name || dataset.repo_id.split('/')[1]}</h3>
          <a className="hub-dataset-repo" href={`https://huggingface.co/datasets/${dataset.repo_id}`} target="_blank" rel="noreferrer">{dataset.repo_id}<ExternalLink size={12} aria-hidden="true" /></a>
        </div>
        <div className="hub-dataset-badges">
          <Badge>{licenseLabel(dataset.license)}</Badge>
          {dataset.private && <Badge tone="info">Private</Badge>}
          {dataset.gated && <Badge tone="caution">Access required</Badge>}
          <Badge title={dataset.revision}>commit {dataset.revision.slice(0, 7)}</Badge>
        </div>
      </div>
      {!dataset.files.length ? <p className="muted">This dataset has no JSONL, JSON, CSV or Parquet files to import.</p> : <>
        <fieldset className="hub-dataset-files" disabled={disabled || busy !== ''}>
          <legend>Choose a file <span className="muted">· up to {formatMemory(dataset.max_bytes)} and {dataset.max_rows.toLocaleString()} examples</span></legend>
          {dataset.files.slice(0, 12).map(file => <label key={file.filename} className="hub-dataset-file" data-selected={file.filename === choice || undefined} data-blocked={!file.importable || undefined}>
            <input type="radio" name="hub-dataset-file" value={file.filename} checked={file.filename === choice} disabled={!file.importable} onChange={() => setChoice(file.filename)} />
            <span className="hub-dataset-file-name"><code>{file.filename}</code><small>{file.reason || fileDescription(file)}</small></span>
            <span className="hub-dataset-file-size">{file.byte_size ? formatMemory(file.byte_size) : '–'}</span>
          </label>)}
          {dataset.file_count > 12 && <p className="muted">{dataset.file_count - 12} more files are not shown. Paste a link to a smaller dataset, or pick from the first files.</p>}
        </fieldset>
        <div className="hub-dataset-actions">
          {loaded && <span className="hub-dataset-loaded" role="status"><CheckCircle2 size={15} aria-hidden="true" />Loaded into the form below. Preview it, then prepare.</span>}
          <Button type="button" variant="primary" disabled={!selected || disabled || busy !== ''} onClick={() => void use()}>
            <Download size={15} aria-hidden="true" />{busy === 'fetch' ? 'Fetching…' : selected ? `Use ${selected.filename.split('/').pop()}` : 'Choose a file'}
          </Button>
        </div>
      </>}
    </div>}
  </Section>;
}
