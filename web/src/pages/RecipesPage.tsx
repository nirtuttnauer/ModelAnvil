import { shownModel } from '../api/model-names';
import { Identifier } from '../components/shared/Identifier';
import { Button, Checkbox, Disclosure, FileInput, KeyValueList, LinkButton, MultilineControl, Notice, Section, Select, StatusBadge, TextControl } from '../components/ui';
import { useEffect, useRef, useState } from 'react';
import { apiRequest, errorMessage } from '../api/client';
import { allResources } from '../api/resources';
import { resourceHash } from '../api/resource-routes';
import { runHash } from '../api/runs';
import { pluginContributions, type Contributions } from '../api/plugins';
import { PluginPanels } from '../components/plugins/PluginPanels';
import { DesktopWorkerStatus } from '../components/DesktopWorkerStatus';
import { documentQaRecipe, graphErrors, importRecipe, newStep, starterRecipe, uploadRecipeSource, type RecipeDefinition, type RecipeKind, type RecipeRun, type RecipeStep } from '../api/recipes';
import { t } from '../i18n';
import './styles/ml-pages.css';
import './styles/recipes.css';

const STEP_KINDS: RecipeKind[] = ['source', 'sample', 'chunk', 'expression', 'template', 'generate', 'validate', 'merge'];

export function RecipesPage({token,refreshKey}: {token:string;refreshKey?:number}) {
  const [recipe,setRecipe] = useState<RecipeDefinition>(() => starterRecipe());
  const [version,setVersion] = useState(''); const [versions,setVersions] = useState<{artifact_id:string;name:string;sha256:string}[]>([]);
  const [files,setFiles] = useState<Record<string,File>>({}); const [sources,setSources] = useState<Record<string,string>>({});
  const [models,setModels] = useState<{id:string;name:string}[]>([]); const [model,setModel] = useState(''); const [device,setDevice] = useState('mps:0');
  const [pools,setPools] = useState<{id:number;name:string}[]>([]); const [pool,setPool] = useState('');
  const [policies,setPolicies] = useState<{policy_id:string;name:string}[]>([]); const [policy,setPolicy] = useState('');
  const [datasets,setDatasets] = useState<{dataset_id:string;name:string}[]>([]); const [dataset,setDataset] = useState('');
  const [recent,setRecent] = useState<RecipeRun[]>([]); const [selected,setSelected] = useState(''); const [status,setStatus] = useState<RecipeRun|null>(null);
  const [protectedSources,setProtectedSources] = useState<string[]>([]);
  const [protectedOptions,setProtectedOptions] = useState<{artifact_id:string;object_key:string;sha256:string;metadata:{kind?:string}}[]>([]);
  const [preview,setPreview] = useState(''); const [reviewed,setReviewed] = useState(false); const [addType,setAddType] = useState<RecipeKind>('validate');
  const [busy,setBusy] = useState(false); const [error,setError] = useState(''); const [notice,setNotice] = useState('');
  const [plugins,setPlugins] = useState<Contributions|null>(null);
  const lock = useRef(false); const delivery = useRef(''); const ordinal = useRef(1);
  const needsModel = recipe.steps.some(s => s.type === 'generate'); const errors = graphErrors(recipe);

  useEffect(() => {
    if (!token.trim()) return;
    let live = true;
    pluginContributions(token).then(value => { if (live) setPlugins(value); }).catch(() => { if (live) setPlugins(null); });
    return () => { live = false; };
  }, [token,refreshKey]);

  useEffect(() => {
    if (!token.trim()) return;
    const c = new AbortController();
    void Promise.all([
      apiRequest<typeof versions>('/api/v1/recipes/',token,{signal:c.signal}),
      apiRequest<{data:typeof models}>('/api/v1/inference/models/',token,{signal:c.signal}),
      allResources<{id:number;name:string;status:string}>('/api/v1/worker-pools/',token,c.signal),
      allResources<{policy_id:string;name:string;unit:string;enabled:boolean;currency:string}>('/api/v1/budget-policies/',token,c.signal),
      allResources<{dataset_id:string;name:string}>('/api/v1/datasets/',token,c.signal),
      allResources<{artifact_id:string;object_key:string;sha256:string;media_type:string;metadata:{kind?:string}}>('/api/v1/artifacts/',token,c.signal),
    ]).then(([v,m,p,b,d,a]) => {if (!c.signal.aborted) {
      const activePools = p.filter(x => x.status === 'active');
      const recipePolicies = b.filter(x => x.enabled && x.unit === 'recipe_attempts' && !x.currency);
      setVersions(v);setModels(m.data);setPools(activePools);
      setPolicies(recipePolicies);setDatasets(d);
      setPool(current => current || (activePools.length === 1 ? String(activePools[0].id) : ''));
      setPolicy(current => current || (recipePolicies.length === 1 ? recipePolicies[0].policy_id : ''));
      setProtectedOptions(a.filter(x => x.media_type==='application/x-ndjson' || x.metadata.kind==='prepared_dataset'));
    }}).catch(e => {if (!c.signal.aborted) setError(errorMessage(e));});
    return () => c.abort();
  },[token,refreshKey]);

  useEffect(() => {
    if (!token.trim()) return;
    const c = new AbortController();let timer:ReturnType<typeof setTimeout>;
    delivery.current='';setStatus(null);
    async function poll() {
      try {
        const list = await apiRequest<RecipeRun[]>('/api/v1/recipes/runs/',token,{signal:c.signal});
        const run = selected ? await apiRequest<RecipeRun>(`/api/v1/recipes/runs/${selected}/`,token,{signal:c.signal}) : null;
        if (c.signal.aborted) return;
        setRecent(list);setStatus(run);
        if (run?.result && delivery.current !== run.run_id) {
          delivery.current = run.run_id;
          setRecipe(run.definition);setVersion(run.bindings.recipe);setSources(run.bindings.sources);
          setModel(run.bindings.model || '');setDevice(run.bindings.device);setPool(String(run.bindings.pool));setPolicy(run.bindings.budget_policy);
          setProtectedSources(run.bindings.protected_sources);setPreview(run.preview ? run.run_id : '');setReviewed(false);
        }
      } catch(e) {if (!c.signal.aborted) setError(errorMessage(e));}
      if (!c.signal.aborted) timer=setTimeout(() => void poll(),2500);
    }
    void poll();return () => {c.abort();clearTimeout(timer);};
  },[token,selected]);

  function change(next:RecipeDefinition) {
    const reusable = new Set(next.steps.filter(s => s.type==='source' && recipe.steps.some(old => old.type==='source' && old.id===s.id && old.format===s.format)).map(s => s.id));
    setSources(current => Object.fromEntries(Object.entries(current).filter(([id]) => reusable.has(id))));
    setFiles(current => Object.fromEntries(Object.entries(current).filter(([id]) => reusable.has(id))));
    setRecipe(next);setVersion('');setPreview('');setReviewed(false);setSelected('');setNotice('');
  }
  function update(index:number,fields:Partial<RecipeStep>) {
    const steps=recipe.steps.map((s,i) => i===index ? {...s,...fields} : s);change({...recipe,steps});
  }
  async function operation(action:()=>Promise<void>) {
    if (lock.current) return;lock.current=true;setBusy(true);setError('');setNotice('');
    try {await action();} catch(e) {setError(errorMessage(e));} finally {setBusy(false);lock.current=false;}
  }
  async function save() {
    const ref = await apiRequest<{artifact_id:string;sha256:string}>('/api/v1/recipes/',token,{method:'POST',body:JSON.stringify(recipe)});
    setVersion(ref.artifact_id);setVersions(current => [{...ref,name:recipe.name},...current.filter(v => v.artifact_id !== ref.artifact_id)]);
    return ref.artifact_id;
  }
  function queue(isPreview:boolean) {
    void operation(async () => {
      const recipeId=version || await save();const refs={...sources};
      for (const step of recipe.steps.filter(s => s.type==='source')) {
        if (!Object.hasOwn(refs,step.id)) {
          if (!Object.hasOwn(files,step.id)) throw new Error(t('rec.chooseSource', { id: step.id }));
          refs[step.id]=(await uploadRecipeSource(token,files[step.id],step.format || 'json')).artifact_id;
        }
      }
      setSources(refs);
      const run=await apiRequest<RecipeRun>('/api/v1/recipes/runs/',token,{method:'POST',body:JSON.stringify({recipe:recipeId,sources:refs,
        ...(needsModel ? {model} : {}),device:needsModel ? device : 'cpu',pool:Number(pool),budget_policy:policy,
        idempotency_key:crypto.randomUUID(),preview:isPreview,protected_sources:protectedSources,
        ...(!isPreview ? {dataset,preview_run:preview,reviewed_preview:reviewed} : {})})});
      setSelected(run.run_id);setNotice(t(isPreview ? 'rec.queuedPreview' : 'rec.queuedFull', { job: run.job_id }));
    });
  }
  function exportDefinition() {
    const url=URL.createObjectURL(new Blob([JSON.stringify(recipe,null,2)],{type:'application/json'}));const link=document.createElement('a');link.href=url;link.download='modelanvil-recipe.json';link.click();setTimeout(() => URL.revokeObjectURL(url),1000);
  }
  function addStep() {
    const steps=[...recipe.steps];const next=newStep(addType,`step_${ordinal.current++}`,steps.at(-2)?.id || '');steps.splice(steps.length-1,0,next);steps[steps.length-1]={...steps.at(-1)!,input:next.id};change({...recipe,steps});
  }
  const canQueue=token.trim() && pool && policy && !errors.length && (!needsModel || model) && recipe.steps.filter(s => s.type==='source').every(s => Object.hasOwn(sources,s.id) || Object.hasOwn(files,s.id));
  const runLabel = (run: RecipeRun, index: number) => `${run.preview ? t('rec.preview') : t('rec.fullRun')} ${index + 1}`;
  const selectedIndex = recent.findIndex(r => r.run_id === selected);

  return <div className="ml-page">
    <Section title={t('rec.title')} description={t('rec.hint')} actions={<>
      <Button type="button" disabled={busy} onClick={() => change(starterRecipe(false))}>{t('rec.prepare')}</Button>
      <Button type="button" disabled={busy} onClick={() => change(starterRecipe())}>{t('rec.summaries')}</Button>
      <Button type="button" disabled={busy} onClick={() => change(documentQaRecipe())}>{t('rec.qa')}</Button>
      <Button type="button" variant="quiet" disabled={busy} onClick={exportDefinition}>{t('rec.export')}</Button>
    </>}>
      <DesktopWorkerStatus token={token} kind="recipes" />
      {!!plugins?.recipes.length && <div className="recipe-plugins" role="group" aria-label={t('rec.fromPluginsLabel')}>
        <span>{t('rec.fromPlugins')}</span>
        {plugins.recipes.map(item => <Button key={`${item.plugin}/${item.id}`} type="button" size="sm" variant="secondary" disabled={busy} title={`${item.description} (${item.plugin_name} ${item.version})`}
          onClick={() => { change(item.recipe); setNotice(t('rec.loaded', { name: item.name, plugin: item.plugin_name })); }}>{item.name}</Button>)}
      </div>}
      {error && <Notice tone="error" role="alert">{error}</Notice>}
      {notice && <Notice tone="success" role="status">{notice}</Notice>}
      <fieldset disabled={busy} className="recipe-step">
        <div data-ui="field-grid">
          <TextControl label={t('rec.name')} maxLength={100} value={recipe.name} onChange={e => change({...recipe,name:e.target.value})} />
          <Select label={t('rec.versions')} value={version} onChange={e => void operation(async () => {
            const id=e.target.value;if (!id) return;
            const v=await apiRequest<{definition:RecipeDefinition}>(`/api/v1/recipes/versions/${id}/`,token);change(v.definition);setVersion(id);setSources({});setFiles({});
          })}><option value="">{t('rec.selectVersion')}</option>{versions.map((v, index) => <option key={v.artifact_id} value={v.artifact_id}>{t('rec.versionN', { name: v.name, n: String(index + 1) })}</option>)}</Select>
          <FileInput label={t('rec.import')} accept="application/json" onChange={e => {
            const file=e.target.files?.[0];if (file) void operation(async () => {if (file.size>64000) throw new Error(t('rec.tooBig'));change(importRecipe(await file.text()));setSources({});setFiles({});});
          }} />
        </div>
      </fieldset>
      <Disclosure summary={t('rec.map')} variant="quiet">
        <svg className="recipe-graph" role="img" aria-label={t('rec.mapLabel')} viewBox={`0 0 480 ${recipe.steps.length*72}`}>
          {recipe.steps.map((step,i) => <g key={i}>
            {(step.type==='merge' ? step.inputs || [] : step.input ? [step.input] : []).map(input => {
              const parent=recipe.steps.findIndex(s => s.id===input);return parent>=0 ? <path key={input} d={`M 240 ${parent*72+48} C 450 ${parent*72+55},450 ${i*72-7},240 ${i*72}`} /> : null;
            })}
            <rect x={70} y={i*72} width={340} height={48} rx={8} /><text x={85} y={i*72+29}>{step.id} · {step.type}</text>
          </g>)}
        </svg>
      </Disclosure>
      <ol className="recipe-steps">{recipe.steps.map((step,index) => <li key={index}>
        <Disclosure summary={`${index+1}. ${step.type} · ${step.id}`} variant="card" open={index === 0}>
          <fieldset disabled={busy} className="recipe-step">
            <div data-ui="field-grid">
              <TextControl label={t('rec.stepId')} value={step.id} pattern="[a-z][a-z0-9_\-]{0,31}" onChange={e => update(index,{id:e.target.value})} />
              {step.type!=='source' && step.type!=='merge' && <Select label={t('rec.input')} value={step.input || ''} onChange={e => update(index,{input:e.target.value})}><option value="">{t('rec.selectEarlier')}</option>{recipe.steps.slice(0,index).map((s,i) => <option key={i} value={s.id}>{s.id} · {s.type}</option>)}</Select>}
              {step.type==='source' && <>
                <Select label={t('rec.format')} value={step.format} onChange={e => {update(index,{format:e.target.value,...(['docx','pdf'].includes(e.target.value) ? {text_field:'text',group_field:null} : {})});setSources(current => {const next={...current};delete next[step.id];return next;});}} options={['json','csv','jsonl','docx','pdf'].map(f => ({ value: f, label: f }))} />
                {['json','csv'].includes(step.format || '') && <TextControl label={t('rec.textField')} value={step.text_field || 'text'} onChange={e => update(index,{text_field:e.target.value})} />}
                <FileInput label={t('rec.sourceFile')} hint={Object.hasOwn(sources,step.id) ? t('rec.bound', { id: sources[step.id] }) : undefined} onChange={e => {
                  const f=e.target.files?.[0];if (f) {setFiles(current => ({...current,[step.id]:f}));setSources(current => {const next={...current};delete next[step.id];return next;});setPreview('');setSelected('');setReviewed(false);}
                }} />
              </>}
              {step.type==='sample' && <><TextControl label={t('rec.sampleLimit')} type="number" min={1} max={32} value={step.limit} onChange={e => update(index,{limit:Number(e.target.value)})} /><TextControl label={t('rec.samplerSeed')} type="number" min={0} value={step.seed} onChange={e => update(index,{seed:Number(e.target.value)})} /></>}
              {step.type==='chunk' && <><TextControl label={t('rec.passage')} hint={t('rec.passageHint')} type="number" min={200} max={4000} value={step.max_characters} onChange={e => update(index,{max_characters:Number(e.target.value)})} /><TextControl label={t('rec.overlap')} type="number" min={0} max={Math.floor((step.max_characters || 200)/2)} value={step.overlap || 0} onChange={e => update(index,{overlap:Number(e.target.value)})} /></>}
              {step.type==='output' && <Select label={t('rec.publishAs')} hint={step.format==='chat' ? t('rec.chatHint') : undefined} value={step.format || 'sample'} onChange={e => update(index,{format:e.target.value === 'sample' ? undefined : e.target.value})} options={[{ value: 'sample', label: t('rec.generatedRows') }, { value: 'chat', label: t('rec.chatPairs') }]} />}
              {step.type==='expression' && <><Select label={t('rec.operation')} value={step.operation} onChange={e => update(index,{operation:e.target.value})} options={['strip','lower','upper','replace'].map(v => ({ value: v, label: v }))} />{step.operation==='replace' && <><TextControl label={t('rec.find')} value={step.find || ''} onChange={e => update(index,{find:e.target.value})} /><TextControl label={t('rec.replacement')} value={step.replace || ''} onChange={e => update(index,{replace:e.target.value})} /></>}</>}
              {step.type==='template' && <div data-span="full"><MultilineControl label={t('rec.template')} hint={t('rec.templateHint')} rows={3} value={step.template} onChange={e => update(index,{template:e.target.value})} /></div>}
              {step.type==='generate' && <><Select label={t('rec.output')} value={step.output} onChange={e => update(index,{output:e.target.value})} options={[{ value: 'text', label: t('rec.out.text') }, { value: 'json', label: t('rec.out.json') }, { value: 'code', label: t('rec.out.code') }]} /><TextControl label={t('rec.maxTokens')} type="number" min={1} max={256} value={step.max_tokens} onChange={e => update(index,{max_tokens:Number(e.target.value)})} /><TextControl label={t('rec.genSeed')} hint={t('rec.genSeedHint')} type="number" min={0} value={step.seed} onChange={e => update(index,{seed:Number(e.target.value)})} /></>}
              {step.type==='validate' && <><TextControl label={t('rec.minChars')} type="number" min={0} value={step.min_characters || 0} onChange={e => update(index,{min_characters:Number(e.target.value)})} /><MultilineControl label={t('rec.literals')} rows={3} value={(step.contains || []).join('\n')} onChange={e => update(index,{contains:e.target.value.split('\n').filter(Boolean)})} /><MultilineControl label={t('rec.keys')} rows={3} value={(step.required_keys || []).join('\n')} onChange={e => update(index,{required_keys:e.target.value.split('\n').filter(Boolean)})} /></>}
              {step.type==='merge' && <div className="recipe-merge" data-span="full"><span data-ui="control-label">{t('rec.mergeInputs')}</span>{recipe.steps.slice(0,index).map((s,i) => <Checkbox key={i} label={s.id} checked={step.inputs?.includes(s.id) || false} onChange={e => update(index,{inputs:e.target.checked ? [...step.inputs || [],s.id] : step.inputs?.filter(v => v!==s.id)})} />)}</div>}
            </div>
            {step.type!=='output' && <div data-ui="actions"><Button type="button" variant="quiet" size="sm" onClick={() => change({...recipe,steps:recipe.steps.filter((_,i) => i!==index)})}>{t('rec.removeStep', { n: String(index + 1) })}</Button></div>}
          </fieldset>
        </Disclosure>
      </li>)}</ol>
      {errors.length>0 && <Notice tone="error" role="alert"><ul>{errors.map((message,i) => <li key={i}>{message}</li>)}</ul></Notice>}
      <div data-ui="actions">
        <Select aria-label={t('rec.addStepLabel')} disabled={busy} value={addType} onChange={e => setAddType(e.target.value as RecipeKind)} options={STEP_KINDS.map(v => ({ value: v, label: v }))} />
        <Button type="button" disabled={busy || recipe.steps.length>=12} onClick={addStep}>{t('rec.addStep')}</Button>
        <Button type="button" disabled={busy || Boolean(errors.length)} onClick={() => void operation(async () => {await save();setNotice(t('rec.saved'));})}>{t('rec.save')}</Button>
      </div>
      <Disclosure summary={t('rec.execution')} variant="card">
        <fieldset disabled={busy} className="recipe-step">
          <div data-ui="field-grid">
            {needsModel && <><Select label={t('rec.generator')} value={model} onChange={e => {setModel(e.target.value);setPreview('');setReviewed(false);}}><option value="">{t('rec.selectLocal')}</option>{models.map(m => <option key={m.id} value={m.id}>{shownModel(m)}</option>)}</Select><Select label={t('rec.device')} value={device} onChange={e => {setDevice(e.target.value);setPreview('');setReviewed(false);}} options={[{ value: 'mps:0', label: t('rec.appleGpu') }, { value: 'cpu', label: 'CPU' }, { value: 'mlx:0', label: 'MLX Metal' }]} /></>}
            <Select label={t('rec.pool')} value={pool} onChange={e => setPool(e.target.value)}><option value="">{t('jobs.selectPool')}</option>{pools.map(p => <option key={p.id} value={p.id}>{p.name}</option>)}</Select>
            <Select label={t('rec.quota')} value={policy} onChange={e => setPolicy(e.target.value)}><option value="">{t('rec.selectQuota')}</option>{policies.map(p => <option key={p.policy_id} value={p.policy_id}>{p.name}</option>)}</Select>
            <div data-span="full"><Select label={t('rec.protected')} hint={t('rec.protectedHint')} multiple value={protectedSources} onChange={e => {setProtectedSources([...e.target.selectedOptions].map(o => o.value));setPreview('');setReviewed(false);}}>{protectedOptions.map((a, index) => <option key={a.artifact_id} value={a.artifact_id}>{t('rec.sourceN', { kind: a.metadata.kind || t('rec.canonical'), n: String(index + 1) })}</option>)}</Select></div>
            <Select label={t('rec.outputDataset')} value={dataset} onChange={e => setDataset(e.target.value)}><option value="">{t('rec.selectDataset')}</option>{datasets.map(d => <option key={d.dataset_id} value={d.dataset_id}>{d.name}</option>)}</Select>
            <div data-span="full"><Checkbox label={t('rec.reviewed')} checked={reviewed} disabled={!preview} onChange={e => setReviewed(e.target.checked)} /></div>
          </div>
          <p className="muted">{t('rec.attemptsNote')}</p>
          <div data-ui="actions">
            <Button type="button" variant="primary" disabled={!canQueue} onClick={() => queue(true)}>{t('rec.queuePreview')}</Button>
            <Button type="button" disabled={!canQueue || !preview || !reviewed || !dataset} onClick={() => queue(false)}>{t('rec.publish')}</Button>
          </div>
        </fieldset>
      </Disclosure>
    </Section>
    <Section title={t('rec.runs')} description={t('rec.runsHint')} actions={<Select aria-label={t('rec.recent')} value={selected} onChange={e => {setSelected(e.target.value);setReviewed(false);}}><option value="">{t('rec.selectRun')}</option>{recent.map((r, index) => <option key={r.run_id} value={r.run_id}>{runLabel(r, index)} · {r.status}</option>)}</Select>}>
      {status ? <div className="ml-run">
        <div className="ml-run-head"><h3>{runLabel(status, selectedIndex < 0 ? recent.length : selectedIndex)}</h3><StatusBadge status={status.status} /><span role="status" className="muted">{t('rec.attemptLine', { attempt: String(status.attempt_count), max: String(status.max_attempts), steps: String(status.completed_steps.length), rows: String(status.saved_rows) })}</span></div>
        {status.error && <p role="alert" className="error-text">{status.error}</p>}
        <div data-ui="actions">
          <Button type="button" size="sm" disabled={busy || !['queued','running','interrupted'].includes(status.status) || status.desired_action==='cancel'} onClick={() => void operation(async () => {await apiRequest(`/api/v1/recipes/runs/${selected}/cancel/`,token,{method:'POST'});})}>{t('rec.cancel')}</Button>
          <Button type="button" size="sm" disabled={busy || !['failed','interrupted'].includes(status.status) || status.desired_action==='cancel' || status.attempt_count>=status.max_attempts} onClick={() => void operation(async () => {await apiRequest(`/api/v1/recipes/runs/${selected}/retry/`,token,{method:'POST'});})}>{t('rec.retry')}</Button>
          {status.job_id && <LinkButton size="sm" href={runHash('job', status.job_id)}>{t('rec.openJob')}</LinkButton>}
        </div>
        {status.result && <>
          <KeyValueList columns={2} items={[
            { label: t('rec.accepted'), value: status.publication.row_count },
            { label: t('rec.rejected'), value: status.publication.rejected_count },
            ...(status.publication.usage ? [{ label: t('rec.calls'), value: status.publication.usage.completed_generation_calls }, { label: t('rec.tokens'), value: status.publication.usage.total_tokens }] : []),
            ...(status.publication.revision_id ? [{ label: t('rec.publishedVersion'), value: <a href={resourceHash('dataset-revision', status.publication.revision_id)}>{t('rec.openVersion')}</a> }] : []),
            { label: t('rec.runId'), value: <Identifier value={status.run_id} label={t('rec.runIdLabel')} display="code" /> },
          ]} />
          <Disclosure summary={t('rec.acceptedRows')} variant="quiet" open><pre className="recipe-pre" tabIndex={0} aria-label={t('rec.acceptedRowsLabel')}>{JSON.stringify(status.result.rows,null,2)}</pre></Disclosure>
          <Disclosure summary={t('rec.rejections')} variant="quiet"><pre className="recipe-pre" tabIndex={0} aria-label={t('rec.rejectionsLabel')}>{JSON.stringify(status.result.rejected,null,2)}</pre></Disclosure>
        </>}
      </div> : <p className="muted">{recent.length ? t('rec.selectToFollow') : t('rec.queueToStart')}</p>}
    </Section>
    <PluginPanels token={token} placement="recipes" contributions={plugins} />
  </div>;
}
