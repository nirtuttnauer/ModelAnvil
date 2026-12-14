import { Identifier } from '../shared/Identifier';
import { Button } from '../ui';
import { useEffect, useRef, useState } from 'react';
import { apiRequest, errorMessage } from '../../api/client';
import type { SpecialistJob, SpecialistResult } from '../../api/specialists';
import { t } from '../../i18n';
import { statusLabel } from '../../api/status';

export function SpecialistJobs({ token, selected, onSelect, onResult }: {
  token: string; selected: string; onSelect: (id: string) => void;
  onResult: (result: SpecialistResult, kind: string) => void;
}) {
  const [recent, setRecent] = useState<SpecialistJob[]>([]);
  const [job, setJob] = useState<SpecialistJob | null>(null);
  const [error, setError] = useState('');
  const [mutating, setMutating] = useState(false);
  const delivered = useRef('');
  const callback = useRef(onResult); callback.current = onResult;
  useEffect(() => {
    if (!token.trim()) return;
    const controller = new AbortController(); let timer: ReturnType<typeof setTimeout>;
    setJob(null); delivered.current = ''; setError('');
    async function poll() {
      try {
        const list = await apiRequest<SpecialistJob[]>('/api/v1/specialists/jobs/', token, { signal: controller.signal });
        const status = selected ? await apiRequest<SpecialistJob>(`/api/v1/specialists/jobs/${selected}/`, token, { signal: controller.signal }) : null;
        if (controller.signal.aborted) return;
        setRecent(list); setJob(status); setError('');
        if (status?.result && delivered.current !== status.request_id) {
          delivered.current = status.request_id;
          callback.current(status.result, status.kind || 'ocr');
        }
      } catch (e) { if (!controller.signal.aborted) setError(errorMessage(e)); }
      if (!controller.signal.aborted) timer = setTimeout(() => void poll(), 2500);
    }
    void poll();
    return () => { controller.abort(); clearTimeout(timer); };
  }, [token, selected]);

  async function action(name: 'cancel' | 'retry') {
    if (mutating || !selected) return;
    setMutating(true); setError('');
    try { await apiRequest(`/api/v1/specialists/jobs/${selected}/${name}/`, token, { method:'POST' }); }
    catch (e) { setError(errorMessage(e)); }
    finally { setMutating(false); }
  }

  return <section className="specialist-jobs"><h3>{t('sjobs.title')}</h3>
    <p className="muted">{t('sjobs.hint')}</p>
    {error && <p role="alert" className="error-text">{error}</p>}
    <label>{t('sjobs.recent')}<select value={selected} onChange={e => onSelect(e.target.value)}>
      <option value="">{t('sjobs.select')}</option>
      {recent.map((r, index) => <option key={r.request_id} value={r.request_id}>{t('sjobs.option', { kind: r.kind?.toUpperCase() ?? '', n: String(index + 1), status: statusLabel(r.status) })}</option>)}
    </select></label>
    {job && <div><p role="status">{t('sjobs.attempt', { status: statusLabel(job.status), attempt: String(job.attempt_count), max: String(job.max_attempts) })}{job.desired_action === 'cancel' ? t('jobs.recentCancel') : ''}</p>
      <span>{t('sjobs.request')} <Identifier value={job.request_id} label={t('sjobs.requestId')} /> {t('jobs.col.job')} <Identifier value={job.job_id} label={t('jobs.jobId')} /></span>
      {job.page_count && <p>{t('sjobs.pages', { done: String(job.completed_pages?.length || 0), total: String(job.page_count) })}</p>}
      {job.error && <p role="alert">{job.error}</p>}
      <div className="specialist-actions">
        <Button disabled={mutating || !['queued','running','interrupted'].includes(job.status) || job.desired_action === 'cancel'} onClick={() => void action('cancel')}>{t('sjobs.cancel')}</Button>
        <Button disabled={mutating || !['failed','interrupted'].includes(job.status) || job.desired_action === 'cancel' || job.attempt_count >= job.max_attempts} onClick={() => void action('retry')}>{t('sjobs.retry')}</Button>
      </div>
    </div>}
  </section>;
}

export function LayoutRegions({ result }: { result: SpecialistResult }) {
  return <>{result.pages?.filter(p => p.regions?.length).map(page => <section key={page.page} className="layout-regions">
    <h4>{t('sjobs.page', { n: String(page.page) })}</h4>
    <svg role="img" aria-label={t('sjobs.map', { n: String(page.page) })} viewBox={`0 0 ${page.image_dimensions.join(' ')}`}>
      {page.regions?.map(region => <g key={region.region_id}>
        <title>{region.order}. {region.label} · {(region.confidence * 100).toFixed(1)}% · {region.text || t('sjobs.visual')}</title>
        <rect x={region.box[0]} y={region.box[1]} width={region.box[2]-region.box[0]} height={region.box[3]-region.box[1]} />
        <text x={region.box[0]+5} y={region.box[1]+22}>{region.order}</text>
      </g>)}
    </svg>
    <ol>{page.regions?.map(region => <li key={region.region_id}><strong>{region.order}. {region.label}</strong> · {(region.confidence*100).toFixed(1)}%<br /><span dir="auto">{region.text || t('sjobs.visualNoText')}</span><br /><small>{t('sjobs.box', { box: region.box.join(', ') })}</small></li>)}</ol>
  </section>)}</>;
}
