import { useMemo, useState } from 'react';
import { Blend, Plus, X } from 'lucide-react';
import { Badge, Button, LinkButton, Notice, RecordTable, Section, SegmentedControl, Select, TextControl } from '../ui';
import { SegmentBar } from '../shared/Charts';
import { apiRequest, errorMessage } from '../../api/client';
import { CURRICULUM_LABELS, mixNotes, mixRequest, plannedShares, type Curriculum, type MixComponent, type MixPreview } from '../../api/dataset-mixing';
import type { DatasetRevision } from '../../api/datasets';
import { t } from '../../i18n';
import './dataset-mixer.css';
import { madeName } from '../../api/made-names';

const trainRows = (revision: DatasetRevision) => {
  const counts = (revision.metadata as { split_counts?: Record<string, number> } | undefined)?.split_counts;
  return typeof counts?.train === 'number' ? counts.train : null;
};
const labelOf = (revision: DatasetRevision) => `${madeName(revision.dataset_name ?? '') || t('data.datasetNumber', { id: revision.dataset })} v${revision.revision_no}`;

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

  const components: MixComponent[] = picked.flatMap(item => {
    // A refresh clears the revision list for one render; keep the pick and drop it from the preview until it returns.
    const revision = published.find(value => value.id === item.id);
    return revision ? [{ revision: item.id, label: labelOf(revision), weight: Number(item.weight), trainRows: trainRows(revision) }] : [];
  }).filter(item => item.label);
  const total = size.trim() ? Number(size) : null;
  const sizeError = total !== null && (!Number.isInteger(total) || total < 1 || total > 10000) ? t('mix.sizeError') : '';
  const weightError = components.some(item => !Number.isFinite(item.weight) || item.weight <= 0 || item.weight > 100) ? t('mix.weightError') : '';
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

  return <Section variant="card" title={<span className="dataset-mixer-title"><Blend size={18} aria-hidden="true" /> {t('mix.title')}</span>}
    description={t('mix.description')}>
    <div className="dataset-mixer">
      <div className="dataset-mixer-sources">
        {components.map((item, index) => <div key={item.revision} className="dataset-mixer-row">
          <span className="dataset-mixer-swatch" data-series={index % 4} aria-hidden="true" />
          <div className="dataset-mixer-name"><strong>{item.label}</strong><small className="muted">{item.trainRows != null ? t('mix.trainingRows', { count: item.trainRows }) : t('mix.rowsUnknown')}</small></div>
          <TextControl label={t('mix.weight')} type="number" min="0.1" max="100" step="0.5" value={picked[index].weight} onChange={event => update(item.revision, event.target.value)} disabled={busy} />
          <Button type="button" variant="quiet" icon aria-label={t('mix.remove', { name: item.label })} onClick={() => remove(item.revision)} disabled={busy}><X size={16} aria-hidden="true" /></Button>
        </div>)}
        {available.length > 0 && picked.length < 8 && <Select label={picked.length ? t('mix.addAnother') : t('mix.add')} value="" disabled={busy} onChange={event => event.target.value && add(Number(event.target.value))}>
          <option value="">{picked.length ? t('mix.chooseVersion') : t('mix.startWithTask')}</option>
          {available.map(revision => <option key={revision.revision_id} value={revision.id}>{labelOf(revision)}{trainRows(revision) != null ? ` · ${t('mix.trainingRows', { count: trainRows(revision)! })}` : ''}</option>)}
        </Select>}
        {!published.length && <p className="muted">{t('mix.needTwo')}</p>}
        {picked.length === 1 && <p className="muted"><Plus size={14} aria-hidden="true" /> {t('mix.addSecond')}</p>}
      </div>
      {components.length >= 2 && <>
        <div className="dataset-mixer-plan">
          <SegmentBar data={shares.map((share, index) => ({ label: share.label, value: share.rows, color: index }))} unit={t('mix.unitRows')} />
        </div>
        <div className="dataset-mixer-options">
          <TextControl label={t('mix.rows')} hint={t('mix.rowsHint')} type="number" min="1" max="10000" placeholder={String(components.reduce((sum, item) => sum + (item.trainRows ?? 0), 0))} value={size} onChange={event => setSize(event.target.value)} error={sizeError || undefined} disabled={busy} />
          <Select label={t('mix.repeat')} hint={t('mix.repeatHint')} value={maxRepeat} onChange={event => setMaxRepeat(event.target.value)} disabled={busy}
            options={[{ value: '1', label: t('mix.never') }, ...['2', '3', '4'].map(value => ({ value, label: t('mix.upTo', { times: value }) }))]} />
          <div className="dataset-mixer-order">
            <span className="dataset-mixer-order-label" aria-hidden="true">{t('mix.order')}</span>
            <SegmentedControl<Curriculum> label={t('mix.order')} value={curriculum} onChange={setCurriculum} options={(Object.keys(CURRICULUM_LABELS) as Curriculum[]).map(value => ({ value, label: CURRICULUM_LABELS[value].label }))} />
            <small className="muted">{CURRICULUM_LABELS[curriculum].hint}</small>
          </div>
        </div>
        {weightError && <p role="alert" className="dataset-mixer-error">{weightError}</p>}
        <div data-ui="actions"><Button type="button" onClick={() => void check()} disabled={busy || !ready}>{busy && !preview ? t('common.checking') : preview && !stale ? t('mix.checkAgain') : t('mix.preview')}</Button></div>
      </>}
      {error && <Notice tone="error" role="alert">{error}</Notice>}
      {preview && <div className="dataset-mixer-result" aria-live="polite">
        {stale && <Notice tone="caution" role="status">{t('mix.stale')}</Notice>}
        <div className="table-scroll" tabIndex={0}><RecordTable><caption>{t('mix.caption')}</caption>
          <thead><tr><th>{t('data.set')}</th><th>{t('mix.share')}</th><th>{t('mix.wanted')}</th><th>{t('mix.used')}</th><th>{t('mix.repeated')}</th></tr></thead>
          <tbody>{preview.report.sources.map(source => <tr key={source.label}><td>{madeName(source.name)}</td><td>{Math.round((preview.report.shares[source.label] ?? 0) * 100)}%</td>
            <td>{source.requested.toLocaleString()}</td><td>{source.used.toLocaleString()}{source.shortfall > 0 && <> <Badge tone="caution">{t('mix.short', { count: source.shortfall })}</Badge></>}</td><td>{source.repeated || '—'}</td></tr>)}</tbody>
        </RecordTable></div>
        <p className="muted">{t('mix.summary', { train: preview.report.train_rows, validation: preview.report.validation_rows, test: preview.report.test_rows })}</p>
        {mixNotes(preview.report).map(note => <Notice key={note} tone="neutral" role="status">{note}</Notice>)}
        <div className="dataset-mixer-publish">
          <TextControl label={t('mix.newName')} value={name} maxLength={200} onChange={event => setName(event.target.value)} placeholder={t('mix.namePlaceholder')} disabled={busy} />
          <Button type="button" variant="primary" onClick={() => void publish()} disabled={busy || stale || !name.trim()}>{busy ? t('mix.publishing') : t('mix.publish')}</Button>
        </div>
      </div>}
      {done && <Notice tone="success" role="status">{t('mix.published', { name: done.dataset_name || t('mix.theMixture'), version: done.revision_no, rows: done.row_count ?? 0 })}
        <span data-ui="actions"><LinkButton variant="primary" href={`#training?dataset_revision=${encodeURIComponent(done.revision_id)}`}>{t('mix.fineTune')}</LinkButton></span></Notice>}
    </div>
  </Section>;
}
