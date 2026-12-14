import { useEffect, useRef, useState, type FormEvent } from 'react';
import { apiPage, apiRequest, authHeaders, errorMessage, getActiveProjectId } from '../api/client';
import { statusLabel } from '../api/status';
import { Button, Disclosure, KeyValueList, MultilineControl, Notice, Section, Select, StatusBadge, TextControl } from '../components/ui';
import { DataInspector } from '../components/shared/DataInspector';
import { t } from '../i18n';
import './styles/ml-pages.css';
import './styles/specialists.css';

type Model = { id: string; name: string; trained: boolean };
type Job = { request_id: string; job_id: string; status: string; desired_action?: string; error?: string;
  result?: { report: { duration_seconds: number; frames: number; sample_rate: number }; [key: string]: unknown } };

export function AudioPage({ token, refreshKey }: { token: string; refreshKey?: number }) {
  const [models, setModels] = useState<Model[]>([]);
  const [pools, setPools] = useState<{ id: number; name: string }[]>([]);
  const [policies, setPolicies] = useState<{ policy_id: string; name: string }[]>([]);
  const [model, setModel] = useState(''), [pool, setPool] = useState(''), [budget, setBudget] = useState('');
  const [text, setText] = useState('Hello world.'), [seed, setSeed] = useState(42), [seconds, setSeconds] = useState(6);
  const [jobs, setJobs] = useState<Job[]>([]), [selected, setSelected] = useState(''), [job, setJob] = useState<Job | null>(null);
  const [busy, setBusy] = useState(false), [error, setError] = useState(''), [audio, setAudio] = useState('');
  const pending = useRef(false);
  useEffect(() => {
    const c = new AbortController();
    void Promise.all([
      apiRequest<{ models: Model[] }>('/api/v1/audio/', token, { signal: c.signal }),
      apiPage<{ id: number; name: string }>('/api/v1/worker-pools/', token, c.signal),
      apiPage<{ policy_id: string; name: string; unit: string; enabled: boolean; currency: string }>('/api/v1/budget-policies/', token, c.signal),
    ]).then(([catalog, p, b]) => {
      if (c.signal.aborted) return;
      setModels(catalog.models); setModel(catalog.models[0]?.id || ''); setPools(p.results);
      setPolicies(b.results.filter(v => v.enabled && v.unit === 'audio_samples' && !v.currency));
    }).catch(e => { if (!c.signal.aborted) setError(errorMessage(e)); });
    return () => c.abort();
  }, [token, refreshKey]);
  useEffect(() => {
    const c = new AbortController(); let timer: ReturnType<typeof setTimeout>;
    async function poll() {
      try {
        const list = await apiRequest<Job[]>('/api/v1/audio/jobs/', token, { signal: c.signal });
        const detail = selected ? await apiRequest<Job>(`/api/v1/audio/jobs/${selected}/`, token, { signal: c.signal }) : null;
        if (!c.signal.aborted) { setJobs(list); setJob(detail); }
      } catch (e) { if (!c.signal.aborted) setError(errorMessage(e)); }
      if (!c.signal.aborted) timer = setTimeout(poll, 2000);
    }
    void poll(); return () => { c.abort(); clearTimeout(timer); };
  }, [token, selected, refreshKey]);
  useEffect(() => {
    const c = new AbortController(); let url = ''; setAudio('');
    if (job?.status === 'succeeded') {
      const headers = authHeaders(token), project = getActiveProjectId();
      if (project) headers.set('X-Project-ID', project);
      void fetch(`/api/v1/audio/jobs/${job.request_id}/audio/`, { headers, signal: c.signal, redirect: 'error' }).then(async r => {
        if (!r.ok || !r.headers.get('Content-Type')?.startsWith('audio/wav')) throw new Error(t('audio.downloadFailed'));
        const blob = await r.blob(); if (blob.size > 200000) throw new Error(t('audio.tooLarge'));
        if (!c.signal.aborted) { url = URL.createObjectURL(blob); setAudio(url); }
      }).catch(e => { if (!c.signal.aborted) setError(errorMessage(e)); });
    }
    return () => { c.abort(); if (url) URL.revokeObjectURL(url); };
  }, [token, job?.request_id, job?.status]);
  async function submit(e: FormEvent) {
    e.preventDefault(); if (pending.current) return; pending.current = true; setBusy(true); setError('');
    try {
      const queued = await apiRequest<Job>('/api/v1/audio/jobs/', token, { method: 'POST', body: JSON.stringify({ model, text, seed,
        max_seconds: seconds, pool: Number(pool), budget_policy: budget, idempotency_key: crypto.randomUUID() }) });
      setSelected(queued.request_id); setJob(queued);
    } catch (e) { setError(errorMessage(e)); }
    finally { pending.current = false; setBusy(false); }
  }
  const cancelable = job ? ['queued', 'running', 'interrupted'].includes(job.status) : false;
  return <div className="ml-page">
    <Section title={t('audio.title')} description={t('audio.hint')}>
      {error && <Notice tone="error" role="alert">{error}</Notice>}
      <Notice tone="info">{t('audio.info')}</Notice>
      {!models.length && <Notice tone="caution">{t('audio.noModel')}</Notice>}
      <form data-ui="form" onSubmit={submit}>
        <fieldset disabled={busy || !models.length} className="specialist-fields">
          <div data-ui="field-grid">
            <Select label={t('audio.model')} required value={model} onChange={e => setModel(e.target.value)}><option value="">{t('audio.selectModel')}</option>{models.map(m => <option key={m.id} value={m.id}>{m.name}{m.trained ? t('audio.trainedDraft') : t('audio.base')}</option>)}</Select>
            <Select label={t('infra.workerPool')} required value={pool} onChange={e => setPool(e.target.value)}><option value="">{t('audio.selectPool')}</option>{pools.map(p => <option key={p.id} value={p.id}>{p.name}</option>)}</Select>
            <Select label={t('audio.quota')} required value={budget} onChange={e => setBudget(e.target.value)}><option value="">{t('audio.selectPolicy')}</option>{policies.map(p => <option key={p.policy_id} value={p.policy_id}>{p.name}</option>)}</Select>
            <TextControl label={t('audio.maxSeconds')} required type="number" min={1} max={6} step={1} value={seconds} onChange={e => setSeconds(Number(e.target.value))} />
            <TextControl label={t('audio.seed')} required type="number" min={0} max={2147483647} step={1} value={seed} onChange={e => setSeed(Number(e.target.value))} />
            <div data-span="full"><MultilineControl label={t('audio.text')} required maxLength={96} rows={3} value={text} onChange={e => setText(e.target.value)} dir="auto"
              hint={t('audio.textHint')} /></div>
          </div>
          <div data-ui="actions"><Button variant="primary" disabled={busy || !model || !pool || !budget}>{busy ? t('audio.queuing') : t('audio.generate')}</Button></div>
        </fieldset>
      </form>
    </Section>
    <Section title={t('audio.jobs')} description={t('audio.jobsHint')}>
      <div data-ui="field-grid">
        <Select label={t('audio.job')} value={selected} onChange={e => { setSelected(e.target.value); setJob(null); }}><option value="">{t('audio.selectJob')}</option>{jobs.map((j, index) => <option key={j.request_id} value={j.request_id}>{t('audio.jobN', { n: String(index + 1), status: statusLabel(j.status) })}</option>)}</Select>
      </div>
      {job && <div aria-live="polite" data-ui="form">
        <div data-ui="actions"><StatusBadge status={job.status} />{job.status === 'running' && <span className="muted">{t('audio.generating')}</span>}</div>
        {job.error && <Notice tone="error">{job.error}</Notice>}
        {cancelable && <div data-ui="actions"><Button type="button" disabled={busy || job.desired_action === 'cancel'} onClick={() => {
          setBusy(true); void apiRequest(`/api/v1/audio/jobs/${job.request_id}/cancel/`, token, { method: 'POST' }).catch(e => setError(errorMessage(e))).finally(() => setBusy(false));
        }}>{t('audio.cancel')}</Button></div>}
        {job.result && <>
          <KeyValueList columns={2} items={[
            { label: t('audio.duration'), value: t('audio.durationValue', { n: job.result.report.duration_seconds.toFixed(2) }) },
            { label: t('audio.sampleRate'), value: t('audio.sampleRateValue', { n: job.result.report.sample_rate.toLocaleString() }) },
            { label: t('audio.samples'), value: job.result.report.frames.toLocaleString() },
          ]} />
          {audio && <><audio controls preload="metadata" src={audio} aria-label={t('audio.generated')} /><p><a href={audio} download="speech.wav">{t('audio.download')}</a></p></>}
          <Disclosure summary={t('audio.provenance')} variant="quiet"><DataInspector value={job.result} /></Disclosure>
        </>}
      </div>}
    </Section>
  </div>;
}
