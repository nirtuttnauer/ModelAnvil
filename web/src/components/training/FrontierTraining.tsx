import { useCallback, useEffect, useMemo, useState } from 'react';
import { ArrowUpRight, Copy, Download, Gauge, Plus, Trash2 } from 'lucide-react';
import { Badge, Button, Card, Disclosure, Notice, SegmentedControl, Select, TextControl } from '../ui';
import { errorMessage } from '../../api/client';
import { formatGiB, formatParameters } from '../../api/training-advice';
import {
  bundleFileOrder, deleteCustomRunner, deleteFrontierPlan, downloadText, getFrontierCapacity, loadCustomRunners, loadFrontierBundle,
  loadFrontierCatalog, loadFrontierPlan, loadFrontierPlans, parseParameterTarget, previewFrontierPlan, saveCustomRunner,
  saveFrontierPlan, sizeFrontierModel,
  type CustomRunner, type FrontierBundle, type FrontierCapacity, type FrontierCapacitySuggestion, type FrontierCatalog,
  type FrontierPlan, type FrontierPlanSummary, type FrontierSizedModel,
} from '../../api/frontier';
import { t } from '../../i18n';

type Source = 'tier' | 'size';
type Pattern = 'default' | 'mla' | 'linear' | 'interleaved';

function patternOptions(kind: 'dense' | 'moe'): Array<{ value: Pattern; label: string }> {
  const options: Array<{ value: Pattern; label: string }> = [
    { value: 'default', label: t('frontier.pattern.default') },
    { value: 'mla', label: t('frontier.pattern.mla') },
    { value: 'linear', label: t('frontier.pattern.linear') },
  ];
  if (kind === 'moe') options.push({ value: 'interleaved', label: t('frontier.pattern.interleaved') });
  return options;
}

function patternSettings(pattern: Pattern): Record<string, unknown> {
  if (pattern === 'mla') return { attention: 'mla' };
  if (pattern === 'linear') return { linear_attention_fraction: 0.75, linear_kind: 'gated_deltanet' };
  if (pattern === 'interleaved') return { moe_layer_frequency: 2, local_attention_fraction: 0.5, sliding_window: 4096, qk_norm: true };
  return {};
}

function stageLabel(state: string): string {
  if (state === 'implemented') return t('frontier.stage.built');
  if (state === 'partial') return t('frontier.stage.partial');
  return t('frontier.stage.notBuilt');
}

function limitLabel(reason: string): string {
  if (reason === 'memory') return t('frontier.limit.memory');
  if (reason === 'wall_time') return t('frontier.limit.wallTime');
  if (reason === 'cost') return t('frontier.limit.cost');
  if (reason === 'ceiling') return t('frontier.limit.ceiling');
  return reason;
}

function shortNumber(value: number, digits = 1): string {
  if (value >= 1e12) return `${Number((value / 1e12).toFixed(digits))}T`;
  if (value >= 1e9) return `${Number((value / 1e9).toFixed(digits))}B`;
  if (value >= 1e6) return `${Number((value / 1e6).toFixed(digits))}M`;
  return `${Math.round(value)}`;
}

function duration(days: number): string {
  if (days < 1) return `${Number((days * 24).toFixed(1))} ${t('frontier.hoursUnit')}`;
  return `${Number(days.toFixed(days < 10 ? 1 : 0))} ${t('frontier.daysUnit')}`;
}

function money(value: number): string {
  return value >= 1000 ? `$${Math.round(value).toLocaleString('en-US')}` : `$${value.toFixed(2)}`;
}

function parallelText(plan: FrontierPlan): string {
  const p = plan.parallel;
  if (!p) return '—';
  return `DP ${p.data} · TP ${p.tensor} · PP ${p.pipeline} · EP ${p.expert} · CP ${p.context}`;
}

function PlanCard({ plan, bundle }: { plan: FrontierPlan; bundle: FrontierBundle | null }) {
  const [file, setFile] = useState('');
  const files = bundle ? bundleFileOrder(bundle.files) : [];
  const chosen = file && bundle?.files[file] !== undefined ? file : files[0] ?? '';
  const [copied, setCopied] = useState('');
  async function copy() {
    if (!bundle || !chosen) return;
    try {
      await navigator.clipboard.writeText(bundle.files[chosen]);
      setCopied(t('frontier.copied'));
    } catch {
      setCopied(t('frontier.copyFailed'));
    }
  }
  const memory = plan.memory, compute = plan.compute, parallel = plan.parallel;
  return <Card padded className="frontier-plan" aria-label={t('frontier.plan')}>
    <div className="frontier-plan-head">
      <h3>{plan.model.name}</h3>
      <Badge tone={plan.feasible ? 'success' : 'error'}>{plan.feasible ? t('frontier.feasible') : t('frontier.infeasible')}</Badge>
    </div>
    <dl className="frontier-facts">
      <div><dt>{t('frontier.params')}</dt><dd>{formatParameters(plan.model.breakdown.total)}{plan.model.breakdown.active < plan.model.breakdown.total ? ` (${formatParameters(plan.model.breakdown.active)} ${t('frontier.activeShort')})` : ''}</dd></div>
      {compute && <div><dt>{plan.media ? plan.media.unit : t('frontier.tokens')}</dt><dd>{shortNumber(compute.tokens, 2)} · {compute.steps.toLocaleString('en-US')} {t('frontier.steps')}</dd></div>}
      <div><dt>{t('frontier.cluster')}</dt><dd>{plan.cluster.nodes} × {plan.cluster.gpus_per_node} × {plan.cluster.accelerator.name}{plan.cluster.runtime.can_train ? '' : ` · ${plan.cluster.runtime.name}`}</dd></div>
      {parallel && <div><dt>{t('frontier.parallel')}</dt><dd>{parallelText(plan)}</dd></div>}
      {memory && <div><dt>{t('frontier.memoryPerGpu')}</dt><dd>{formatGiB(memory.total_bytes)} / {formatGiB(memory.usable_bytes)} ({Math.round(memory.utilization * 100)}%)</dd></div>}
      {compute && <div><dt>{t('frontier.wallTime')}</dt><dd>{duration(compute.wall_days)} · {money(compute.cost_usd)}</dd></div>}
      {plan.checkpoints && <div><dt>{t('frontier.checkpoints')}</dt><dd>{plan.checkpoints.count} × {plan.checkpoints.gib_per_checkpoint.toLocaleString('en-US')} GiB ({Math.round(plan.checkpoints.overhead_fraction * 100)}% {t('frontier.overhead')})</dd></div>}
      {plan.data && <div><dt>{t('frontier.data')}</dt><dd>{plan.data.tokenized_gib.toLocaleString('en-US')} GiB · {Math.round(plan.data.repeat * 100) / 100}× · {plan.data.shards_1gib.toLocaleString('en-US')} {t('frontier.shards')}</dd></div>}
    </dl>
    {plan.warnings.length > 0 && <Disclosure summary={`${t('frontier.warnings')} (${plan.warnings.length})`}><ul className="frontier-list">{plan.warnings.map((warning, index) => <li key={index}>{warning}</li>)}</ul></Disclosure>}
    {plan.advice.length > 0 && <Notice tone={plan.feasible ? 'info' : 'caution'}><strong>{t('frontier.advice')}</strong><ul className="frontier-list">{plan.advice.map((tip, index) => <li key={index}>{tip}</li>)}</ul></Notice>}
    {plan.execution.blocking_gaps.length > 0 && <p className="frontier-muted">{t('frontier.blockedPrefix')} {plan.execution.blocking_gaps.join(', ')}</p>}
    {bundle && chosen && <div className="frontier-bundle">
      <div className="frontier-bundle-bar">
        <Select label={t('frontier.bundleFile')} value={chosen} onChange={event => setFile(event.target.value)} options={files.map(name => ({ value: name, label: name }))} />
        <Button type="button" size="sm" onClick={() => void copy()}><Copy size={14} aria-hidden="true" />{copied || t('frontier.copy')}</Button>
        <Button type="button" size="sm" onClick={() => downloadText(`${bundle.job_name}-${chosen}`, bundle.files[chosen])}><Download size={14} aria-hidden="true" />{t('frontier.download')}</Button>
      </div>
      {chosen === bundle.scratch?.entrypoint
        ? <Notice tone="info">
          {t('frontier.scriptHint')} <code>bash {bundle.job_name}-{chosen} inspect</code>
          <br />{t('frontier.demoHint')} <code>bash {bundle.job_name}-{chosen} demo output/tiny-demo</code>
        </Notice>
        : <p className="frontier-muted">{bundle.execution.reason}</p>}
      {bundle.scratch && !bundle.scratch.entrypoint && !plan.media && <Notice tone="caution">
        <strong>{t('frontier.scriptUnavailable')}</strong> · {bundle.scratch.reasons.join(', ')}
      </Notice>}
      <pre className="frontier-code" tabIndex={0} aria-label={chosen}>{bundle.files[chosen]}</pre>
    </div>}
  </Card>;
}

function CapacityCard({ capacity }: { capacity: FrontierCapacity }) {
  function line(kind: 'dense' | 'moe', item: FrontierCapacitySuggestion | null) {
    if (!item) return <span className="frontier-muted">{t('frontier.capacityNone')}</span>;
    return <span>{formatParameters(item.target_parameters)}{kind === 'moe' ? ` (${formatParameters(item.active_parameters)} ${t('frontier.activeShort')})` : ''} · {duration(item.summary.compute.wall_days)} · {money(item.summary.compute.cost_usd)} · {t('frontier.limitedBy')} {limitLabel(item.limited_by)}</span>;
  }
  return <Card padded className="frontier-capacity" aria-label={t('frontier.capacity')}>
    <h3><Gauge size={16} aria-hidden="true" />{t('frontier.capacityResult')}</h3>
    {capacity.recommendation ? <Notice tone="success" role="status">{t('frontier.recommendation')}: <strong>{capacity.recommendation.kind === 'moe' ? t('frontier.kindMoe') : t('frontier.kindDense')} {formatParameters(capacity.recommendation.target_parameters)}</strong> {t('frontier.on')} {capacity.recommendation.cluster_label}</Notice>
      : <Notice tone="caution">{t('frontier.capacityNoneCluster')}</Notice>}
    <div className="frontier-table-wrap"><table className="frontier-table">
      <thead><tr><th>{t('frontier.cluster')}</th><th>{t('frontier.largestDense')}</th><th>{t('frontier.largestMoe')}</th></tr></thead>
      <tbody>{capacity.clusters.map(row => <tr key={row.index}>
        <td><strong>{row.label}</strong><div className="frontier-muted">{row.world_size} GPUs · {money(row.hourly_rate_per_gpu)}/{t('frontier.gpuHour')}</div></td>
        <td>{line('dense', row.largest_dense)}</td>
        <td>{line('moe', row.largest_moe)}</td>
      </tr>)}</tbody>
    </table></div>
    {capacity.clusters.some(row => row.memory_only_max_dense) && <p className="frontier-muted">{t('frontier.memoryOnly')}: {capacity.clusters.map(row => row.memory_only_max_dense ? `${row.label} ${formatParameters(row.memory_only_max_dense.target_parameters)}` : '').filter(Boolean).join(' · ')}</p>}
    <p className="frontier-muted">{capacity.notes.join(' ')}</p>
  </Card>;
}

/** From-scratch model creation at any size, inside the Training page: plan, size, cluster advice and launch bundles. */
export function FrontierTraining({ token }: { token: string }) {
  const [catalog, setCatalog] = useState<FrontierCatalog | null>(null);
  const [loadError, setLoadError] = useState('');
  const [runners, setRunners] = useState<CustomRunner[]>([]);
  const [saved, setSaved] = useState<FrontierPlanSummary[]>([]);
  const [error, setError] = useState('');
  const [busy, setBusy] = useState('');
  const [source, setSource] = useState<Source>('tier');
  const [tier, setTier] = useState('pilot');
  const [target, setTarget] = useState('7B');
  const [kind, setKind] = useState<'dense' | 'moe'>('dense');
  const [pattern, setPattern] = useState<Pattern>('default');
  const [sized, setSized] = useState<FrontierSizedModel | null>(null);
  const [flavorId, setFlavorId] = useState('');
  const [runtimeId, setRuntimeId] = useState('nebius');
  const [acceleratorId, setAcceleratorId] = useState('h200-sxm-141');
  const [nodes, setNodes] = useState('8');
  const [gpusPerNode, setGpusPerNode] = useState('8');
  const [precision, setPrecision] = useState('bf16');
  const [tokens, setTokens] = useState('');
  const [mfu, setMfu] = useState('');
  const [maxDays, setMaxDays] = useState('30');
  const [maxCost, setMaxCost] = useState('');
  const [runnerId, setRunnerId] = useState('');
  const [planName, setPlanName] = useState('');
  const [plan, setPlan] = useState<FrontierPlan | null>(null);
  const [bundle, setBundle] = useState<FrontierBundle | null>(null);
  const [capacity, setCapacity] = useState<FrontierCapacity | null>(null);
  const [runnerName, setRunnerName] = useState('');
  const [runnerKind, setRunnerKind] = useState('ssh');
  const [runnerCommand, setRunnerCommand] = useState('');
  const [runnerSecrets, setRunnerSecrets] = useState('');
  const [runnerNotes, setRunnerNotes] = useState('');

  const refreshLists = useCallback(async (signal?: AbortSignal) => {
    try {
      const [runnersNow, plansNow] = await Promise.all([loadCustomRunners(token, signal), loadFrontierPlans(token)]);
      if (signal?.aborted) return;
      setRunners(runnersNow); setSaved(plansNow);
    } catch { /* lists refresh on the next action */ }
  }, [token]);

  useEffect(() => {
    if (!token.trim()) return;
    const controller = new AbortController();
    setLoadError('');
    loadFrontierCatalog(token, controller.signal).then(found => {
      if (controller.signal.aborted) return;
      setCatalog(found);
      setTier(current => found.tiers.some(item => item.tier === current) ? current : found.tiers[0]?.tier || 'pilot');
      if (found.flavors_error) setLoadError(found.flavors_error);
    }).catch(reason => { if (!controller.signal.aborted) setLoadError(errorMessage(reason)); });
    void refreshLists(controller.signal);
    return () => controller.abort();
  }, [token, refreshLists]);

  const trainableRuntimes = useMemo(() => (catalog?.runtimes || []).filter(item => item.can_train), [catalog]);
  const accelerators = useMemo(() => (catalog?.accelerators || []).filter(item => (catalog?.runtimes.find(r => r.id === runtimeId)?.gpu_classes || []).includes(item.id)), [catalog, runtimeId]);
  const runnersForRuntime = useMemo(() => runners, [runners]);

  function modelChoice(): string | Record<string, unknown> | null {
    if (source === 'tier') return tier;
    const targetParameters = parseParameterTarget(target);
    if (!targetParameters) { setError(t('frontier.badTarget')); return null; }
    return { target_parameters: targetParameters, kind, ...patternSettings(pattern) };
  }

  function trainingChoice(): Record<string, unknown> | null {
    const value: Record<string, unknown> = { precision };
    if (tokens.trim() && !isMediaTier) {
      const parsed = parseParameterTarget(tokens);
      if (!parsed) { setError(t('frontier.badTokens')); return null; }
      value.tokens = parsed;
    }
    if (mfu.trim()) {
      const rate = Number(mfu);
      if (!Number.isFinite(rate) || rate <= 0 || rate >= 1) { setError(t('frontier.badMfu')); return null; }
      value.mfu = rate;
    }
    return value;
  }

  function clusterChoice(): Record<string, unknown> | null {
    if (flavorId) return null;
    const nodeCount = Number(nodes), gpuCount = Number(gpusPerNode);
    if (!Number.isInteger(nodeCount) || nodeCount < 1 || !Number.isInteger(gpuCount) || gpuCount < 1) { setError(t('frontier.badCluster')); return null; }
    return { runtime: runtimeId, accelerator: acceleratorId, nodes: nodeCount, gpus_per_node: gpuCount };
  }

  function requestBody(includeBundle: boolean): Record<string, unknown> | null {
    const model = modelChoice(), training = trainingChoice();
    if (!model || !training) return null;
    const body: Record<string, unknown> = { model, training };
    if (includeBundle) body.include_bundle = true;
    if (flavorId) {
      body.flavor = flavorId;
      if (runnerId) body.cluster = { ...(clusterChoice() || {}), runtime: runnerKindOf(runnerId) };
    } else {
      const cluster = clusterChoice();
      if (!cluster) return null;
      body.cluster = cluster;
    }
    if (runnerId) body.runner_id = runnerId;
    return body;
  }

  function runnerKindOf(id: string): string {
    const kind = runners.find(item => item.runner_id === id)?.kind;
    return kind === 'slurm' ? 'slurm' : kind === 'kubernetes' ? 'kubernetes' : 'custom';
  }

  async function runSize() {
    const parsed = parseParameterTarget(target);
    if (!parsed) { setError(t('frontier.badTarget')); return; }
    setBusy('size'); setError(''); setSized(null);
    try { setSized(await sizeFrontierModel(token, { target_parameters: parsed, kind, ...patternSettings(pattern) })); }
    catch (reason) { setError(errorMessage(reason)); }
    finally { setBusy(''); }
  }

  async function runPreview() {
    const body = requestBody(true);
    if (!body) return;
    setBusy('preview'); setError(''); setPlan(null); setBundle(null);
    try {
      const result = await previewFrontierPlan(token, body);
      setPlan(result.plan); setBundle(result.bundle ?? null);
    } catch (reason) { setError(errorMessage(reason)); }
    finally { setBusy(''); }
  }

  async function savePlan() {
    const body = requestBody(false);
    if (!body || !planName.trim()) { if (!planName.trim()) setError(t('frontier.needName')); return; }
    setBusy('save'); setError('');
    try {
      const created = await saveFrontierPlan(token, { ...body, name: planName.trim() });
      setBundle(null); setPlan(created.plan); await refreshLists();
      try { setBundle(await loadFrontierBundle(token, created.plan_id, 'frontier-run')); } catch { /* bundle can be fetched later */ }
    } catch (reason) { setError(errorMessage(reason)); }
    finally { setBusy(''); }
  }

  async function openPlan(id: string) {
    setBusy('open'); setError('');
    try {
      const found = await loadFrontierPlan(token, id);
      setBundle(null); setPlan(found.plan); setPlanName(found.name);
      try { setBundle(await loadFrontierBundle(token, id, 'frontier-run')); } catch { setBundle(null); }
    } catch (reason) { setError(errorMessage(reason)); }
    finally { setBusy(''); }
  }

  async function removePlan(id: string) {
    setBusy('delete'); setError('');
    try {
      await deleteFrontierPlan(token, id); await refreshLists();
      if (plan && saved.find(item => item.plan_id === id && item.name === planName)) { setPlan(null); setBundle(null); }
    }
    catch (reason) { setError(errorMessage(reason)); }
    finally { setBusy(''); }
  }

  async function runCapacity() {
    setBusy('capacity'); setError(''); setCapacity(null);
    const constraints: Record<string, unknown> = { precision };
    const dayLimit = Number(maxDays), costLimit = Number(maxCost);
    if (maxDays.trim() && (!Number.isFinite(dayLimit) || dayLimit <= 0)) { setError(t('frontier.badLimits')); setBusy(''); return; }
    if (maxCost.trim() && (!Number.isFinite(costLimit) || costLimit < 0)) { setError(t('frontier.badLimits')); setBusy(''); return; }
    if (maxDays.trim()) constraints.max_wall_days = dayLimit;
    if (maxCost.trim()) constraints.max_cost_usd = costLimit;
    try {
      if (flavorId) setCapacity(await getFrontierCapacity(token, { flavors: [flavorId], constraints }));
      else {
        const cluster = clusterChoice();
        if (!cluster) { setBusy(''); return; }
        setCapacity(await getFrontierCapacity(token, { clusters: [cluster], constraints }));
      }
    } catch (reason) { setError(errorMessage(reason)); }
    finally { setBusy(''); }
  }

  async function addRunner() {
    setBusy('runner'); setError('');
    try {
      const secrets = runnerSecrets.split(',').map(item => item.trim()).filter(Boolean);
      await saveCustomRunner(token, { name: runnerName.trim(), kind: runnerKind, command_template: runnerCommand, secret_env: secrets, notes: runnerNotes });
      setRunnerName(''); setRunnerCommand(''); setRunnerSecrets(''); setRunnerNotes('');
      await refreshLists();
    } catch (reason) { setError(errorMessage(reason)); }
    finally { setBusy(''); }
  }

  async function removeRunner(id: string) {
    setBusy('runner'); setError('');
    try { await deleteCustomRunner(token, id); if (runnerId === id) setRunnerId(''); await refreshLists(); }
    catch (reason) { setError(errorMessage(reason)); }
    finally { setBusy(''); }
  }

  const locked = !!busy;
  const runtimes = catalog?.runtimes || [];
  const mediaPresets = catalog?.media?.presets || [];
  const isMediaTier = source === 'tier' && mediaPresets.some(item => item.id === tier);
  const selectedTierDescription = source === 'tier'
    ? catalog?.tiers.find(item => item.tier === tier)?.description || (() => { const found = mediaPresets.find(item => item.id === tier); return found ? `${found.description} ${found.unit_note}` : ''; })()
    : '';
  const activeRuntime = runtimes.find(item => item.id === runtimeId) || trainableRuntimes[0];

  return <div className="frontier-workspace">
    <Notice tone="info">
      <strong>{t('frontier.planTitle')}</strong> {t('frontier.planBody')}
    </Notice>
    {loadError && <Notice tone="error" role="alert">{loadError}</Notice>}
    {error && <Notice tone="error" role="alert">{error}</Notice>}
    {catalog && <Card padded className="frontier-readiness" aria-label={t('frontier.readiness')}>
      <h3>{t('frontier.readiness')}</h3>
      <p className="frontier-muted">{catalog.readiness.note}</p>
      <div className="frontier-stages">{catalog.readiness.stages.map(stage => <span key={stage.id} className={`frontier-stage frontier-stage-${stage.state}`} title={stage.note}>
        {stageLabel(stage.state)}: {stage.name}
      </span>)}</div>
      <p className="frontier-muted">{t('frontier.sizingRange')}: {formatParameters(catalog.sizing.min_parameters)} – {formatParameters(catalog.sizing.max_parameters)} · {catalog.pricing_note}</p>
    </Card>}

    <Card padded className="frontier-builder">
      <h3>{t('frontier.builder')}</h3>
      <div className="frontier-grid">
        <div className="frontier-field">
          <span className="frontier-label">{t('frontier.model')}</span>
          <SegmentedControl<Source> label={t('frontier.model')} value={source} onChange={setSource} options={[{ value: 'tier', label: t('frontier.tier') }, { value: 'size', label: t('frontier.size') }]} />
          {source === 'tier' ? <><Select label={t('frontier.tier')} value={tier} onChange={event => setTier(event.target.value)} disabled={locked} options={[...(catalog?.tiers || []).map(item => ({ value: item.tier, label: `${item.label} — ${formatParameters(item.breakdown.total)} (${formatParameters(item.breakdown.active)} ${t('frontier.activeShort')})` })), ...mediaPresets.map(item => ({ value: item.id, label: `${item.label} — ${formatParameters(item.breakdown.total)} (${item.unit})` }))]} />{selectedTierDescription && <p className="frontier-muted">{selectedTierDescription}</p>}</>
            : <>
              <div className="frontier-row">
                <TextControl label={t('frontier.size')} hint={t('frontier.sizeHint')} value={target} onChange={event => setTarget(event.target.value)} disabled={locked} />
                <Select label={t('frontier.shape')} value={kind} onChange={event => { const next = event.target.value as 'dense' | 'moe'; setKind(next); if (next === 'dense' && pattern === 'interleaved') setPattern('default'); }} disabled={locked} options={[{ value: 'dense', label: t('frontier.kindDense') }, { value: 'moe', label: t('frontier.kindMoe') }]} />
                <Button type="button" onClick={() => void runSize()} disabled={locked}>{busy === 'size' ? t('frontier.working') : t('frontier.sizeAction')}</Button>
              </div>
              <Select label={t('frontier.pattern')} value={pattern} onChange={event => setPattern(event.target.value as Pattern)} disabled={locked} options={patternOptions(kind)} />
              {sized && <Notice tone={sized.relative_error < 0.02 ? 'success' : 'caution'} role="status">{t('frontier.sizedResult', { total: formatParameters(sized.actual_parameters), active: formatParameters(sized.active_parameters), error: `${(sized.relative_error * 100).toFixed(2)}%` })} {sized.notes[0]}{sized.patterns && sized.patterns.length > 0 ? ` ${t('frontier.patterns')}: ${sized.patterns.join(', ')}.` : ''}</Notice>}
            </>}
        </div>
        <div className="frontier-field">
          <span className="frontier-label">{t('frontier.cluster')}</span>
          <Select label={t('frontier.flavor')} value={flavorId} onChange={event => { setFlavorId(event.target.value); const picked = catalog?.flavors.find(item => item.id === event.target.value); if (picked) {
              setPrecision(String(picked.training.precision || 'bf16'));
              if (source === 'tier' && !isMediaTier) setTier(picked.tier);
            } }} disabled={locked}
            options={[{ value: '', label: t('frontier.customCluster') }, ...(catalog?.flavors || []).map(item => ({ value: item.id, label: `${item.label} (${item.nodes} × ${item.gpus_per_node})` }))]} />
          {flavorId ? <p className="frontier-muted">{catalog?.flavors.find(item => item.id === flavorId)?.description} {t('frontier.secretsUsed')}: {(catalog?.flavors.find(item => item.id === flavorId)?.secret_env || []).join(', ') || t('frontier.noSecrets')}</p>
            : <>
              <div className="frontier-row">
                <Select label={t('frontier.runtime')} value={runtimeId} onChange={event => { const id = event.target.value; setRuntimeId(id); const found = catalog?.runtimes.find(item => item.id === id); const first = catalog?.accelerators.find(item => found?.gpu_classes.includes(item.id))?.id; if (first) setAcceleratorId(first); const limit = found?.max_gpus_per_node || 8; setGpusPerNode(String(Math.min(Number(gpusPerNode) || limit, limit))); }} disabled={locked}
                  options={runtimes.map(item => ({ value: item.id, label: item.can_train ? item.name : `${item.name} — ${t('frontier.noGpu')}` }))} />
                <Select label={t('frontier.accelerator')} value={acceleratorId} onChange={event => setAcceleratorId(event.target.value)} disabled={locked || !activeRuntime?.can_train} options={accelerators.map(item => ({ value: item.id, label: `${item.name} · ${item.memory_gib} GiB` }))} />
              </div>
              <div className="frontier-row">
                <TextControl label={t('frontier.nodes')} type="number" min={1} value={nodes} onChange={event => setNodes(event.target.value)} disabled={locked} />
                <TextControl label={t('frontier.gpusPerNode')} type="number" min={1} value={gpusPerNode} onChange={event => setGpusPerNode(event.target.value)} disabled={locked} />
              </div>
              {activeRuntime && <p className="frontier-muted">{activeRuntime.note}</p>}
            </>}
        </div>
        <div className="frontier-field">
          <span className="frontier-label">{t('frontier.training')}</span>
          <div className="frontier-row">
            <Select label={t('frontier.precision')} value={precision} onChange={event => setPrecision(event.target.value)} disabled={locked} options={[{ value: 'bf16', label: 'bf16' }, { value: 'fp8', label: 'fp8' }]} />
            <TextControl label={isMediaTier ? t('frontier.samplesOptional') : t('frontier.tokensOptional')} placeholder={isMediaTier ? '2000000' : '15T'} value={tokens} onChange={event => setTokens(event.target.value)} disabled={locked || isMediaTier} />
            <TextControl label={t('frontier.mfuOptional')} placeholder="0.35" value={mfu} onChange={event => setMfu(event.target.value)} disabled={locked} />
          </div>
          <div className="frontier-row">
            <TextControl label={t('frontier.maxDays')} type="number" min={1} value={maxDays} onChange={event => setMaxDays(event.target.value)} disabled={locked} />
            <TextControl label={t('frontier.maxCost')} type="number" min={0} value={maxCost} onChange={event => setMaxCost(event.target.value)} disabled={locked} />
          </div>
        </div>
        <div className="frontier-field">
          <span className="frontier-label">{t('frontier.runner')}</span>
          <Select label={t('frontier.runner')} value={runnerId} onChange={event => setRunnerId(event.target.value)} disabled={locked}
            options={[{ value: '', label: t('frontier.runnerNone') }, ...runnersForRuntime.map(item => ({ value: item.runner_id, label: `${item.name} (${item.kind})` }))]} />
          <p className="frontier-muted">{t('frontier.runnerHint')}</p>
          <div className="frontier-row">
            <TextControl label={t('frontier.planName')} value={planName} onChange={event => setPlanName(event.target.value)} disabled={locked} />
          </div>
        </div>
      </div>
      <div className="frontier-actions">
        <Button type="button" variant="primary" onClick={() => void runPreview()} disabled={locked || !catalog}>{busy === 'preview' ? t('frontier.working') : t('frontier.preview')}</Button>
        <Button type="button" onClick={() => void savePlan()} disabled={locked || !catalog || !planName.trim()}>{busy === 'save' ? t('frontier.working') : t('frontier.savePlan')}</Button>
        <Button type="button" onClick={() => void runCapacity()} disabled={locked || !catalog}><Gauge size={14} aria-hidden="true" />{busy === 'capacity' ? t('frontier.working') : t('frontier.capacityAction')}</Button>
      </div>
    </Card>

    {capacity && <CapacityCard capacity={capacity} />}
    {plan && <PlanCard plan={plan} bundle={bundle} />}

    {(saved.length > 0 || catalog) && <Card padded className="frontier-saved">
      <h3>{t('frontier.savedPlans')}</h3>
      {saved.length === 0 ? <p className="frontier-muted">{t('frontier.noSavedPlans')}</p> : <ul className="frontier-list frontier-saved-list">
        {saved.map(item => <li key={item.plan_id}><span><strong>{item.name}</strong> · {item.model_name} · {item.accelerator} · {item.runtime} <Badge tone={item.feasible ? 'success' : 'error'}>{item.feasible ? t('frontier.feasible') : t('frontier.infeasible')}</Badge></span>
          <span className="frontier-row"><Button type="button" size="sm" onClick={() => void openPlan(item.plan_id)} disabled={locked}><ArrowUpRight size={14} aria-hidden="true" />{t('frontier.open')}</Button>
            <Button type="button" size="sm" variant="quiet" onClick={() => void removePlan(item.plan_id)} disabled={locked} aria-label={t('frontier.deletePlan')}><Trash2 size={14} aria-hidden="true" /></Button></span></li>)}
      </ul>}
    </Card>}

    <Card padded className="frontier-runners">
      <h3>{t('frontier.customRunners')}</h3>
      <p className="frontier-muted">{t('frontier.customRunnersHint')}</p>
      {runners.length > 0 && <ul className="frontier-list frontier-saved-list">{runners.map(item => <li key={item.runner_id}>
        <span><strong>{item.name}</strong> · {item.kind} · {item.secret_env.length > 0 ? `${t('frontier.secretsUsed')}: ${item.secret_env.join(', ')}` : t('frontier.noSecrets')}</span>
        <span className="frontier-row"><Button type="button" size="sm" variant="quiet" onClick={() => setRunnerId(item.runner_id)} disabled={locked}>{t('frontier.useRunner')}</Button>
          <Button type="button" size="sm" variant="quiet" onClick={() => void removeRunner(item.runner_id)} disabled={locked} aria-label={t('frontier.deleteRunner')}><Trash2 size={14} aria-hidden="true" /></Button></span></li>)}</ul>}
      <Disclosure summary={t('frontier.newRunner')}>
        <div className="frontier-grid">
          <TextControl label={t('frontier.runnerName')} value={runnerName} onChange={event => setRunnerName(event.target.value)} disabled={locked} />
          <Select label={t('frontier.runnerKind')} value={runnerKind} onChange={event => setRunnerKind(event.target.value)} disabled={locked} options={(catalog?.custom_runner_kinds || ['slurm', 'kubernetes', 'ssh', 'torchrun', 'command']).map(item => ({ value: item, label: item }))} />
          <TextControl label={t('frontier.runnerCommand')} hint={t('frontier.runnerCommandHint')} value={runnerCommand} onChange={event => setRunnerCommand(event.target.value)} disabled={locked} />
          <TextControl label={t('frontier.runnerSecrets')} hint={t('frontier.runnerSecretsHint')} placeholder="CLUSTER_TOKEN, SSH_KEY_FILE" value={runnerSecrets} onChange={event => setRunnerSecrets(event.target.value)} disabled={locked} />
          <TextControl label={t('frontier.runnerNotes')} value={runnerNotes} onChange={event => setRunnerNotes(event.target.value)} disabled={locked} />
        </div>
        <div className="frontier-actions"><Button type="button" onClick={() => void addRunner()} disabled={locked || !runnerName.trim() || !runnerCommand.trim()}><Plus size={14} aria-hidden="true" />{busy === 'runner' ? t('frontier.working') : t('frontier.saveRunner')}</Button></div>
      </Disclosure>
    </Card>
  </div>;
}
