import { useMemo, useState } from 'react';
import { Blend, Plus, X } from 'lucide-react';
import { Badge, Button, LinkButton, Notice, RecordTable, Section, SegmentedControl, Select, TextControl } from '../ui';
import { SegmentBar } from '../Charts';
import { apiRequest, errorMessage } from '../../api/client';
import { CURRICULUM_LABELS, mixNotes, mixRequest, plannedShares, type Curriculum, type MixComponent, type MixPreview } from '../../api/dataset-mixing';
import type { DatasetRevision } from '../../api/datasets';
import '../dataset-mixer.css';

const trainRows = (revision: DatasetRevision) => {
  const counts = (revision.metadata as { split_counts?: Record<string, number> } | undefined)?.split_counts;
  return typeof counts?.train === 'number' ? counts.train : null;
};
const labelOf = (revision: DatasetRevision) => `${revision.dataset_name || `Dataset ${revision.dataset}`} v${revision.revision_no}`;

/** Combine published datasets with weights: e.g. 75% task data and 25% general chat so a small model keeps its manners. */
export function DatasetMixer({ token, revisions, onPublished }: { token: string; revisions: DatasetRevision[]; onPublished(revision: DatasetRevision): void }) {
  const published = revisions.filter(revision => revision.state === 'published' && typeof revision.id === 'number');
  const [picked, setPicked] = useState<Array<{ id: number; weight: string }>>([]);
  const [size, setSize] = useState('');
  const [curriculum, setCurriculum] = useState<Curriculum>('shuffle');
  const [maxRepeat, setMaxRepeat] = useState('2');
  const [name, setName] = useState('');
  const [preview, setPreview] = useState<MixPreview | null>(null);
  const [previewFor, setPreviewFor] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [done, setDone] = useState<DatasetRevision | null>(null);

  const components: MixComponent[] = picked.map(item => {
    const revision = published.find(value => value.id === item.id)!;
    return { revision: item.id, label: labelOf(revision), weight: Number(item.weight), trainRows: trainRows(revision) };
  }).filter(item => item.label);
  const total = size.trim() ? Number(size) : null;
  const sizeError = total !== null && (!Number.isInteger(total) || total < 1 || total > 10000) ? 'Enter 1–10,000 training rows, or leave empty to use every row once.' : '';
  const weightError = components.some(item => !Number.isFinite(item.weight) || item.weight <= 0 || item.weight > 100) ? 'Weights must be above 0 and at most 100.' : '';
  const request = mixRequest(components, { total, curriculum, maxRepeat: Number(maxRepeat) });
  const fingerprint = JSON.stringify(request);
  const stale = !!preview && previewFor !== fingerprint;
  const shares = useMemo(() => plannedShares(components, total), [fingerprint]);
  const available = published.filter(revision => !picked.some(item => item.id === revision.id));
  const ready = components.length >= 2 && !sizeError && !weightError;

  function add(id: number) { setPicked(current => [...current, { id, weight: current.length ? '1' : '3' }]); setDone(null); }
  function update(id: number, weight: string) { setPicked(current => current.map(item => item.id === id ? { ...item, weight } : item)); }
  function remove(id: number) { setPicked(current => current.filter(item => item.id !== id)); }

  async function check() {
    setBusy(true); setError('');
    try { setPreview(await apiRequest<MixPreview>('/api/v1/dataset-revisions/mix/', token, { method: 'POST', body: fingerprint })); setPreviewFor(fingerprint); }
    catch (e) { setPreview(null); setError(errorMessage(e)); } finally { setBusy(false); }
  }
  async function publish() {
    setBusy(true); setError('');
    try {
      const result = await apiRequest<{ revision: DatasetRevision }>('/api/v1/dataset-revisions/mix/', token, { method: 'POST', body: JSON.stringify({ ...request, name: name.trim(), confirm: true }) });
      setDone(result.revision); setPreview(null); setPicked([]); setName(''); onPublished(result.revision);
    } catch (e) { setError(errorMessage(e)); } finally { setBusy(false); }
  }

  return <Section variant="card" title={<span className="dataset-mixer-title"><Blend size={18} aria-hidden="true" /> Mix datasets</span>}
    description="Blend published datasets by weight into one training set. Each dataset keeps its own held-out rows, so evaluation stays honest.">
    <div className="dataset-mixer">
      <div className="dataset-mixer-sources">
        {components.map((item, index) => <div key={item.revision} className="dataset-mixer-row">
          <span className="dataset-mixer-swatch" data-series={index % 4} aria-hidden="true" />
          <div className="dataset-mixer-name"><strong>{item.label}</strong><small className="muted">{item.trainRows != null ? `${item.trainRows.toLocaleString()} training rows` : 'Training rows unknown'}</small></div>
          <TextControl label="Weight" type="number" min="0.1" max="100" step="0.5" value={picked[index].weight} onChange={event => update(item.revision, event.target.value)} disabled={busy} />
          <Button type="button" variant="quiet" icon aria-label={`Remove ${item.label}`} onClick={() => remove(item.revision)} disabled={busy}><X size={16} aria-hidden="true" /></Button>
        </div>)}
        {available.length > 0 && picked.length < 8 && <Select label={picked.length ? 'Add another dataset' : 'Add a dataset'} value="" disabled={busy} onChange={event => event.target.value && add(Number(event.target.value))}>
          <option value="">{picked.length ? 'Choose a dataset version…' : 'Start with your task dataset…'}</option>
          {available.map(revision => <option key={revision.revision_id} value={revision.id}>{labelOf(revision)}{trainRows(revision) != null ? ` · ${trainRows(revision)} training rows` : ''}</option>)}
        </Select>}
        {!published.length && <p className="muted">Publish at least two datasets to mix them.</p>}
        {picked.length === 1 && <p className="muted"><Plus size={14} aria-hidden="true" /> Add a second dataset, for example general chat data so the model does not forget how to converse.</p>}
      </div>
      {components.length >= 2 && <>
        <div className="dataset-mixer-plan">
          <SegmentBar data={shares.map((share, index) => ({ label: share.label, value: share.rows, color: index }))} unit="training rows" />
        </div>
        <div className="dataset-mixer-options">
          <TextControl label="Training rows" hint="Leave empty to use every row once." type="number" min="1" max="10000" placeholder={String(components.reduce((sum, item) => sum + (item.trainRows ?? 0), 0))} value={size} onChange={event => setSize(event.target.value)} error={sizeError || undefined} disabled={busy} />
          <Select label="Repeat small datasets" hint="Lets a small dataset reach its share by repeating rows." value={maxRepeat} onChange={event => setMaxRepeat(event.target.value)} disabled={busy}
            options={[{ value: '1', label: 'Never' }, { value: '2', label: 'Up to 2×' }, { value: '3', label: 'Up to 3×' }, { value: '4', label: 'Up to 4×' }]} />
          <div className="dataset-mixer-order">
            <span className="dataset-mixer-order-label" aria-hidden="true">Order</span>
            <SegmentedControl<Curriculum> label="Order" value={curriculum} onChange={setCurriculum} options={(Object.keys(CURRICULUM_LABELS) as Curriculum[]).map(value => ({ value, label: CURRICULUM_LABELS[value].label }))} />
            <small className="muted">{CURRICULUM_LABELS[curriculum].hint}</small>
          </div>
        </div>
        {weightError && <p role="alert" className="dataset-mixer-error">{weightError}</p>}
        <div data-ui="actions"><Button type="button" onClick={() => void check()} disabled={busy || !ready}>{busy && !preview ? 'Checking…' : preview && !stale ? 'Check again' : 'Preview mixture'}</Button></div>
      </>}
      {error && <Notice tone="error" role="alert">{error}</Notice>}
      {preview && <div className="dataset-mixer-result" aria-live="polite">
        {stale && <Notice tone="caution" role="status">Settings changed since the preview. Preview again before publishing.</Notice>}
        <div className="table-scroll" tabIndex={0}><RecordTable><caption>Training rows taken from each dataset.</caption>
          <thead><tr><th>Dataset</th><th>Share</th><th>Wanted</th><th>Used</th><th>Repeated</th></tr></thead>
          <tbody>{preview.report.sources.map(source => <tr key={source.label}><td>{source.name}</td><td>{Math.round((preview.report.shares[source.label] ?? 0) * 100)}%</td>
            <td>{source.requested.toLocaleString()}</td><td>{source.used.toLocaleString()}{source.shortfall > 0 && <> <Badge tone="caution">{source.shortfall} short</Badge></>}</td><td>{source.repeated || '—'}</td></tr>)}</tbody>
        </RecordTable></div>
        <p className="muted">{preview.report.train_rows.toLocaleString()} training rows, with {preview.report.validation_rows} validation and {preview.report.test_rows} test rows kept from the source datasets.</p>
        {mixNotes(preview.report).map(note => <Notice key={note} tone="neutral" role="status">{note}</Notice>)}
        <div className="dataset-mixer-publish">
          <TextControl label="New dataset name" value={name} maxLength={200} onChange={event => setName(event.target.value)} placeholder="Support + general chat" disabled={busy} />
          <Button type="button" variant="primary" onClick={() => void publish()} disabled={busy || stale || !name.trim()}>{busy ? 'Publishing…' : 'Publish mixture'}</Button>
        </div>
      </div>}
      {done && <Notice tone="success" role="status">Published {done.dataset_name || 'the mixture'} v{done.revision_no} with {done.row_count?.toLocaleString()} rows.
        <span data-ui="actions"><LinkButton variant="primary" href={`#training?dataset_revision=${encodeURIComponent(done.revision_id)}`}>Fine-tune with this mixture</LinkButton></span></Notice>}
    </div>
  </Section>;
}
