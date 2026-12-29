import { useState } from 'react';
import { HardDrive, MessageSquare, Pause, Play, Sparkles, Trash2 } from 'lucide-react';
import { Badge, Button, LinkButton, Section } from '../ui';
import { resourceHash } from '../../api/resource-routes';
import { runHash } from '../../api/runs';
import { PHASE_LABEL, diskShare, downloadPhase, formatBytes, formatEta, formatRate, importProgress, type StorageStatus } from '../../api/model-downloads';
import type { ModelImport } from './useModelImports';
import { t, tp } from '../../i18n';

const PHASE_TONE = { queued: 'neutral', downloading: 'info', verifying: 'info', paused: 'caution', failed: 'error', done: 'success' } as const;

/** Downloads with live bytes, speed and time left; pause and resume; disk use; and the next step once a model is ready. */
export function ModelImports({ imports, storage, busy, error, onChange, onClearPartials }: {
  imports: ModelImport[]; storage?: StorageStatus | null; busy: boolean; error?: string;
  onChange(item: ModelImport, action: 'cancel' | 'resume'): void; onClearPartials?(): Promise<string>;
}) {
  const [notice, setNotice] = useState('');
  const hasPartials = !!storage?.partial_files;
  if (!imports.length && !error && !hasPartials) return null;
  return <Section title={t('dl.title')} description={t('dl.description')}>
    {error && <p className="error-text" role="alert">{error}</p>}
    {storage && <StorageBar storage={storage} busy={busy} notice={notice} onClear={onClearPartials && (async () => setNotice(await onClearPartials()))} />}
    {imports.length > 0 && <ul className="downloads">{imports.map(item => <DownloadRow key={item.import_id} item={item} busy={busy} onChange={onChange} />)}</ul>}
  </Section>;
}

function DownloadRow({ item, busy, onChange }: { item: ModelImport; busy: boolean; onChange(item: ModelImport, action: 'cancel' | 'resume'): void }) {
  const phase = downloadPhase(item);
  const progress = importProgress(item);
  const job = item.job_status || '';
  const percent = Math.round(progress.fraction * 100);
  const files = Object.keys(item.files).length;
  const live = phase === 'downloading' || phase === 'verifying';
  const detail = progress.byFiles
    ? t('dl.filesVerified', { done: String(progress.done), total: String(progress.total) })
    : phase === 'done' ? `${formatBytes(progress.total)} · ${tp('dl.files', files)}` : t('dl.bytesOf', { done: formatBytes(progress.done), total: formatBytes(progress.total) });
  const speed = live && phase === 'downloading' ? [formatRate(item.progress?.rate_bps), formatEta(item.progress?.eta_seconds), (item.progress?.parallel ?? 1) > 1 ? t('dl.parallel', { count: String(item.progress?.parallel) }) : ''].filter(Boolean).join(' · ') : '';
  return <li className="download" data-phase={phase}>
    <div className="download-head">
      <div className="download-title"><strong>{item.name}</strong>{item.repo_id && <span className="download-repo">{item.repo_id}{item.format ? ` · ${item.format.toUpperCase()}` : ''}</span>}</div>
      <Badge tone={PHASE_TONE[phase]}>{PHASE_LABEL[phase]}</Badge>
    </div>
    {phase !== 'done' && <div className="download-bar" role="progressbar" aria-label={t('dl.progressLabel', { name: item.name })} aria-valuemin={0} aria-valuemax={100} aria-valuenow={percent}>
      <span style={{ width: `${percent}%` }} />
    </div>}
    <div className="download-meta">
      <span>{phase === 'done' ? detail : `${percent}% · ${detail}`}</span>
      {speed && <span>{speed}</span>}
      {phase === 'verifying' && <span>{t('dl.verifying')}</span>}
      {phase === 'paused' && <span>{t('dl.pausedHint')}</span>}
      <span className="download-actions" data-ui="actions">
        {['queued', 'running'].includes(job) && <Button type="button" size="sm" variant="quiet" disabled={busy} onClick={() => onChange(item, 'cancel')}><Pause size={14} aria-hidden="true" />{t('dl.pause')}</Button>}
        {['failed', 'interrupted', 'cancelled'].includes(job) && <Button type="button" size="sm" disabled={busy} onClick={() => onChange(item, 'resume')}><Play size={14} aria-hidden="true" />{t('dl.resume')}</Button>}
        {item.candidate_id && <>
          <LinkButton size="sm" variant="primary" href={`#chat?model_version=${encodeURIComponent(item.candidate_id)}`}><MessageSquare size={14} aria-hidden="true" />{t('models.op.chat')}</LinkButton>
          <LinkButton size="sm" href={`#training?model_version=${encodeURIComponent(item.candidate_id)}`}><Sparkles size={14} aria-hidden="true" />{t('models.trainIt')}</LinkButton>
          <LinkButton size="sm" variant="quiet" href={resourceHash('model-version', item.candidate_id)}>{t('dl.open')}</LinkButton>
        </>}
        {item.job_id && <a href={runHash('job', item.job_id)} className="download-job">{t('dl.job')}</a>}
      </span>
    </div>
  </li>;
}

function StorageBar({ storage, busy, notice, onClear }: { storage: StorageStatus; busy: boolean; notice: string; onClear?: () => void }) {
  const share = diskShare(storage);
  return <div className="downloads-storage">
    <div className="downloads-storage-head">
      <span className="downloads-storage-title"><HardDrive size={16} aria-hidden="true" />{storage.free_bytes != null ? <><strong>{formatBytes(storage.free_bytes)}</strong>&nbsp;{storage.total_bytes ? t('dl.freeOf', { total: formatBytes(storage.total_bytes) }) : t('dl.free')}</> : t('dl.diskUnknown')}</span>
      <span className="downloads-storage-legend">
        <span data-key="models">{t('dl.models', { size: formatBytes(storage.models_bytes) })}</span>
        {storage.partial_files > 0 && <span data-key="partial">{t('dl.partial', { size: formatBytes(storage.partial_bytes) })}</span>}
      </span>
      {onClear && storage.partial_files > 0 && <Button type="button" size="sm" variant="quiet" disabled={busy} onClick={onClear}><Trash2 size={14} aria-hidden="true" />{t('dl.clearPartial')}</Button>}
    </div>
    {share && <div className="downloads-disk" role="img" aria-label={t('dl.diskUsed', { percent: String(Math.round(share.used * 100)) })}>
      <span data-key="other" style={{ width: `${Math.max(0, share.used - share.models - share.partial) * 100}%` }} />
      <span data-key="models" style={{ width: `${share.models * 100}%` }} />
      <span data-key="partial" style={{ width: `${share.partial * 100}%` }} />
    </div>}
    {notice && <p className="muted" role="status">{notice}</p>}
  </div>;
}
