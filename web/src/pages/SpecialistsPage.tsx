import { Identifier } from '../components/shared/Identifier';
import { Button, Checkbox, Dialog, Disclosure, FileInput, MultilineControl, Notice, Section, SegmentedControl, Select } from '../components/ui';
import { Feedback } from '../components/shared/Feedback';
import { DataInspector, TextContent } from '../components/shared/DataInspector';
import { useEffect, useId, useRef, useState, type FormEvent } from 'react';
import { apiPage, apiRequest, errorMessage } from '../api/client';
import { questionInput, queueSpecialist, uploadOcrImage, type SpecialistCatalog, type SpecialistKind, type SpecialistResult } from '../api/specialists';
import { LayoutRegions, SpecialistJobs } from '../components/specialists/SpecialistJobs';
import { DesktopWorkerStatus } from '../components/DesktopWorkerStatus';
import { t } from '../i18n';
import './styles/ml-pages.css';
import './styles/specialists.css';

export function SpecialistsPage({ token, refreshKey }: { token: string; refreshKey?: number }) {
  const acquireFormId = useId();
  const [catalog, setCatalog] = useState<SpecialistCatalog | null>(null);
  const [pools, setPools] = useState<{ id: number; name: string }[]>([]);
  const [datasets, setDatasets] = useState<{ dataset_id: string; name: string }[]>([]);
  const [pool, setPool] = useState('');
  const [kind, setKind] = useState<SpecialistKind>('ocr');
  const [licenseAccepted, setLicenseAccepted] = useState(false);
  const [acquireOpen, setAcquireOpen] = useState(false);
  const [ocrModel, setOcrModel] = useState('');
  const [layaModel, setLayaModel] = useState('');
  const [device, setDevice] = useState('mps:0');
  const [file, setFile] = useState<File | null>(null);
  const [maxTokens, setMaxTokens] = useState(512);
  const [layoutModel, setLayoutModel] = useState('');
  const [durable, setDurable] = useState(true);
  const [jobPool, setJobPool] = useState('');
  const [budget, setBudget] = useState('');
  const [policies, setPolicies] = useState<{ policy_id: string; name: string }[]>([]);
  const [selectedJob, setSelectedJob] = useState('');
  const [state, setState] = useState('I was charged twice for March. Please refund the duplicate charge.');
  const [questionType, setQuestionType] = useState<'choice' | 'score' | 'noul'>('choice');
  const [instructions, setInstructions] = useState('Which department should handle this ticket?');
  const [options, setOptions] = useState('billing: Invoices, payments and refunds\ntechnical: Bugs, outages and system errors\nsales: Pricing and new contracts');
  const [ocrResult, setOcrResult] = useState<SpecialistResult | null>(null);
  const [layaResult, setLayaResult] = useState<SpecialistResult | null>(null);
  const [dataset, setDataset] = useState('');
  const [reviewed, setReviewed] = useState(false);
  const [busy, setBusy] = useState('');
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const controller = useRef<AbortController | null>(null);
  const lock = useRef(false);

  useEffect(() => {
    setSelectedJob(''); setOcrResult(null); setLayaResult(null); setReviewed(false);
    setJobPool(''); setBudget('');
  }, [token]);

  useEffect(() => {
    if (!token.trim()) return;
    const c = new AbortController();
    void Promise.all([
      apiRequest<SpecialistCatalog>('/api/v1/specialists/', token, { signal: c.signal }),
      apiPage<{ id: number; name: string }>('/api/v1/worker-pools/', token, c.signal),
      apiPage<{ dataset_id: string; name: string }>('/api/v1/datasets/', token, c.signal),
      apiPage<{ policy_id: string; name: string; unit: string; enabled: boolean; currency: string }>('/api/v1/budget-policies/', token, c.signal),
    ]).then(([models, poolPage, datasetPage, policyPage]) => {
      if (c.signal.aborted) return;
      const specialistPolicies = policyPage.results.filter(p => p.enabled && p.unit === 'specialist_attempts' && !p.currency);
      setCatalog(models); setPools(poolPage.results); setDatasets(datasetPage.results);
      setPolicies(specialistPolicies);
      setJobPool(current => current || (poolPage.results.length === 1 ? String(poolPage.results[0].id) : ''));
      setBudget(current => current || (specialistPolicies.length === 1 ? specialistPolicies[0].policy_id : ''));
      setOcrModel(models.models.find(m => m.kind === 'ocr')?.id || '');
      setLayaModel(models.models.find(m => m.kind === 'laya')?.id || '');
    }).catch(e => { if (!c.signal.aborted) setError(errorMessage(e)); });
    return () => { c.abort(); controller.current?.abort(); };
  }, [token, refreshKey]);

  async function run(label: string, operation: (signal: AbortSignal) => Promise<void>) {
    if (lock.current) return;
    lock.current = true;
    const c = new AbortController(); controller.current = c;
    setBusy(label); setError(''); setNotice('');
    try { await operation(c.signal); }
    catch (e) { if (!c.signal.aborted) setError(errorMessage(e)); }
    finally { if (!c.signal.aborted) setBusy(''); lock.current = false; }
  }

  function acquire(e: FormEvent) {
    e.preventDefault();
    if (!catalog || !licenseAccepted) return;
    void run(t('spec.queuingAcq'), async signal => {
      const r = await apiRequest<{ job_id: string }>('/api/v1/specialists/acquire/', token, { method: 'POST', signal,
        body: JSON.stringify({ kind, name: `${catalog.catalog[kind].name} ${Date.now()}`, pool: Number(pool), accepted_license: catalog.catalog[kind].license, idempotency_key: crypto.randomUUID() }) });
      if (!signal.aborted) { setAcquireOpen(false); setNotice(t('spec.acqQueued', { job: r.job_id })); }
    });
  }

  function recognize(e: FormEvent) {
    e.preventDefault();
    if (!file || !ocrModel) return;
    setOcrResult(null); setReviewed(false);
    void run(durable ? t('spec.queuingDoc') : t('spec.recognizing'), async signal => {
      const uploaded = await uploadOcrImage(token, file, signal);
      const request = { model: ocrModel, image_artifact: uploaded.artifact_id, device: 'mlx:0', max_tokens: maxTokens,
        ...(layoutModel ? { layout_model: layoutModel } : {}) };
      if (durable) {
        const queued = await queueSpecialist(token, 'ocr', request, jobPool, budget, signal);
        if (!signal.aborted) { setSelectedJob(queued.request_id); setNotice(t('spec.docQueued', { job: queued.job_id })); }
        return;
      }
      const result = await apiRequest<SpecialistResult>('/api/v1/specialists/ocr/', token, {
        method: 'POST', signal, body: JSON.stringify(request),
      });
      if (!signal.aborted) setOcrResult(result);
    });
  }

  function decide(e: FormEvent) {
    e.preventDefault(); setLayaResult(null);
    void run(t('spec.evaluating'), async signal => {
      const question = questionInput(questionType, instructions, options);
      const request = { model: layaModel, device, state, questions: { answer: question } };
      if (durable) {
        const queued = await queueSpecialist(token, 'laya', request, jobPool, budget, signal);
        if (!signal.aborted) { setSelectedJob(queued.request_id); setNotice(t('spec.decisionQueued', { job: queued.job_id })); }
        return;
      }
      const result = await apiRequest<SpecialistResult>('/api/v1/specialists/decisions/', token, {
        method: 'POST', signal, body: JSON.stringify(request),
      });
      if (!signal.aborted) setLayaResult(result);
    });
  }

  const disabled = Boolean(busy) || !token.trim();
  const missingAdmission = durable && (!jobPool || !budget);
  const entry = catalog?.catalog[kind];
  return <div className="ml-page">
    <Section title={t('spec.title')} description={t('spec.hint')} actions={<Button type="button" variant="primary" disabled={disabled || !catalog} onClick={() => setAcquireOpen(true)}>{t('spec.add')}</Button>}>
      <DesktopWorkerStatus token={token} kind="specialists" />
      {error && <Notice tone="error" role="alert">{error}</Notice>}
      {notice && <Notice tone="success" role="status">{notice}</Notice>}
      {busy && <p role="status" className="muted">{t('spec.busy', { label: busy })}</p>}
      {!catalog && !error && token.trim() && <Feedback state="loading" title={t('spec.loading')} />}
      <Disclosure summary={t('spec.execution')} variant="quiet">
        <fieldset disabled={disabled} className="specialist-fields">
          <SegmentedControl label={t('spec.execution')} value={durable ? 'worker' : 'preview'} onChange={value => setDurable(value === 'worker')} options={[{ value: 'worker', label: t('spec.durable') }, { value: 'preview', label: t('spec.preview') }]} />
          {durable && <div data-ui="field-grid">
            <Select label={t('spec.pool')} value={jobPool} onChange={e => setJobPool(e.target.value)}><option value="">{t('jobs.selectPool')}</option>{pools.map(p => <option key={p.id} value={p.id}>{p.name}</option>)}</Select>
            <Select label={t('spec.quota')} value={budget} onChange={e => setBudget(e.target.value)}><option value="">{t('spec.selectQuota')}</option>{policies.map(p => <option key={p.policy_id} value={p.policy_id}>{p.name}</option>)}</Select>
          </div>}
          {durable && <p className="muted">{t('spec.quotaNote')}</p>}
        </fieldset>
      </Disclosure>
      <div className="ml-charts">
        <section className="ml-run" aria-label={t('spec.ocrTitle')}>
          <h3>{t('spec.ocrTitle')}</h3>
          <p className="muted">{t('spec.ocrHint')}</p>
          <form onSubmit={recognize}>
            <fieldset disabled={disabled} className="specialist-fields">
              <Select label={t('spec.ocrModel')} required value={ocrModel} onChange={e => { setOcrModel(e.target.value); setOcrResult(null); }}><option value="">{t('spec.selectAcquired')}</option>{catalog?.models.filter(m => m.kind === 'ocr').map(m => <option key={m.id} value={m.id}>{m.name}</option>)}</Select>
              <FileInput label={t('spec.source')} accept="image/png,image/jpeg,application/pdf" required onChange={e => { setFile(e.target.files?.[0] || null); setOcrResult(null); setReviewed(false); }} />
              <Select label={t('spec.layout')} value={layoutModel} onChange={e => { setLayoutModel(e.target.value); setOcrResult(null); setReviewed(false); }}><option value="">{t('spec.wholePage')}</option>{catalog?.models.filter(m => m.kind === 'layout').map(m => <option key={m.id} value={m.id}>{t('spec.ordered', { name: m.name })}</option>)}</Select>
              <Select label={t('spec.maxTokens')} value={String(maxTokens)} onChange={e => { setMaxTokens(Number(e.target.value)); setOcrResult(null); setReviewed(false); }} options={['256', '512', '1024'].map(value => ({ value, label: value }))} />
              <div data-ui="actions"><Button variant="primary" disabled={disabled || missingAdmission || !file || !ocrModel}>{durable ? t('spec.queueDoc') : t('spec.recognize')}</Button></div>
            </fieldset>
          </form>
          {ocrResult && <div className="specialist-result">
            <h4>{t('spec.extracted')}</h4>
            <TextContent text={ocrResult.text} label={t('spec.extracted')} />
            <LayoutRegions result={ocrResult} />
            <p className="muted">{t('spec.secondsDevice', { n: ocrResult.elapsed_seconds.toFixed(2), device: ocrResult.device })}</p>
            <Select label={t('spec.publishTo')} disabled={disabled} value={dataset} onChange={e => setDataset(e.target.value)}><option value="">{t('spec.selectExisting')}</option>{datasets.map(d => <option key={d.dataset_id} value={d.dataset_id}>{d.name}</option>)}</Select>
            <Checkbox label={t('spec.reviewed')} disabled={disabled} checked={reviewed} onChange={e => setReviewed(e.target.checked)} />
            <div data-ui="actions"><Button type="button" disabled={disabled || !reviewed || !dataset} onClick={() => void run(t('spec.publishing'), async signal => {
              const r = await apiRequest<{ revision_id: string; row_count: number }>(`/api/v1/datasets/${dataset}/prepare/`, token, { method: 'POST', signal,
                body: JSON.stringify({ input_artifact_id: ocrResult.output_artifact?.artifact_id,
                  chunk_characters: ocrResult.pages?.some(p => p.regions?.length) ? null : 128, detect: true, dedup: true }) });
              if (!signal.aborted) setNotice(t('spec.published', { id: r.revision_id, n: String(r.row_count) }));
            })}>{t('spec.publish')}</Button></div>
            <Disclosure summary={t('spec.ocrEvidence')} variant="quiet"><DataInspector value={ocrResult} /></Disclosure>
          </div>}
        </section>
        <section className="ml-run" aria-label={t('spec.layaTitle')}>
          <h3>{t('spec.layaTitle')}</h3>
          <p className="muted">{t('spec.layaHint')}</p>
          <form onSubmit={decide}>
            <fieldset disabled={disabled} className="specialist-fields">
              <Select label={t('spec.layaModel')} required value={layaModel} onChange={e => { setLayaModel(e.target.value); setLayaResult(null); }}><option value="">{t('spec.selectAcquired')}</option>{catalog?.models.filter(m => m.kind === 'laya').map(m => <option key={m.id} value={m.id}>{m.name}</option>)}</Select>
              <Select label={t('spec.device')} value={device} onChange={e => { setDevice(e.target.value); setLayaResult(null); }} options={[{ value: 'mps:0', label: t('rec.appleGpu') }, { value: 'cpu', label: 'CPU' }]} />
              <MultilineControl label={t('spec.state')} dir="auto" required rows={4} value={state} onChange={e => { setState(e.target.value); setLayaResult(null); }} />
              <Select label={t('spec.answerType')} value={questionType} onChange={e => { setQuestionType(e.target.value as typeof questionType); setLayaResult(null); }} options={[{ value: 'choice', label: t('spec.choice') }, { value: 'score', label: t('spec.score') }, { value: 'noul', label: t('spec.yesNo') }]} />
              <MultilineControl label={t('spec.question')} dir="auto" required rows={2} value={instructions} onChange={e => { setInstructions(e.target.value); setLayaResult(null); }} />
              {questionType !== 'noul' && <MultilineControl label={questionType === 'score' ? t('spec.levels') : t('spec.options')} hint={t('spec.optionsHint')} dir="auto" required rows={4} value={options} onChange={e => { setOptions(e.target.value); setLayaResult(null); }} />}
              <div data-ui="actions"><Button variant="primary" disabled={disabled || missingAdmission || !layaModel}>{durable ? t('spec.queueDecision') : t('spec.evaluate')}</Button></div>
            </fieldset>
          </form>
          {layaResult && <div className="specialist-result">
            <h4>{t('spec.typed')}</h4>
            <DataInspector value={layaResult.answers} />
            <p className="muted">{t('spec.secondsDevice', { n: layaResult.elapsed_seconds.toFixed(2), device: layaResult.device })}{t('spec.noGeneration')}</p>
            <Disclosure summary={t('spec.layaEvidence')} variant="quiet"><DataInspector value={layaResult} /></Disclosure>
          </div>}
        </section>
      </div>
      <Disclosure summary={t('spec.recent')} variant="card" open={!!selectedJob}>
        <SpecialistJobs token={token} selected={selectedJob} onSelect={setSelectedJob} onResult={(result, resultKind) => {
          if (resultKind === 'laya') setLayaResult(result); else { setOcrResult(result); setReviewed(false); }
        }} />
      </Disclosure>
    </Section>
    <Dialog title={t('spec.add')} description={t('spec.addHint')} open={acquireOpen} onClose={() => setAcquireOpen(false)}
      footer={<><Button type="button" disabled={Boolean(busy)} onClick={() => setAcquireOpen(false)}>{t('common.cancel')}</Button><Button form={acquireFormId} type="submit" variant="primary" disabled={disabled || !catalog || !pool || !licenseAccepted}>{t('spec.download')}</Button></>}>
      <form id={acquireFormId} data-ui="form" onSubmit={acquire}>
        <div data-ui="field-grid">
          <Select label={t('spec.specialist')} value={kind} onChange={e => { setKind(e.target.value as SpecialistKind); setLicenseAccepted(false); }} options={[{ value: 'ocr', label: 'GLM-OCR' }, { value: 'laya', label: 'Laya' }, { value: 'layout', label: 'PP-DocLayoutV3' }]} />
          <Select label={t('spec.importPool')} required value={pool} onChange={e => setPool(e.target.value)}><option value="">{t('jobs.selectPool')}</option>{pools.map(p => <option key={p.id} value={p.id}>{p.name}</option>)}</Select>
        </div>
        {entry && <p className="muted">{entry.repo_id} · {(entry.byte_size / 1024**3).toFixed(2)} GiB · {entry.license} · {t('spec.revision')} <Identifier value={entry.revision} label={t('spec.pinnedRevision')} display="code" /></p>}
        <Checkbox label={t('spec.acceptLicense')} checked={licenseAccepted} onChange={e => setLicenseAccepted(e.target.checked)} />
      </form>
    </Dialog>
  </div>;
}
