import { Select, TextControl, Disclosure } from '../ui';
import { Identifier } from '../shared/Identifier';
import { ModelHardwareFit } from '../models/ModelHardwareFit';
import { PreparedDatasetPreview } from './TrainingDatasetPreview';
import { ResourcePicker } from '../shared/ResourcePicker';
import { resourceHash } from '../../api/resource-routes';
import { workerHardware } from '../../api/model-hardware';
import type { useDraft } from '../shared/Draft';
import type { useHardwareInventory } from './useHardwareInventory';
import type { TrainingConfiguration } from '../../api/training-workspace';
import type { BudgetPolicy, DatasetRevision, ModelVersion, Runner, Tokenizer, WorkerPool } from '../../api/training';
import { ContinuedCorpusBuilder } from '../datasets/ContinuedCorpusBuilder';
import { useState } from 'react';
import { TrainingPresetPicker } from './TrainingPresetPicker';
import { DistillationPanel } from './DistillationPanel';
import { t } from '../../i18n';

/** Methods each execution mode can run: scratch pretraining is synthetic-only. */
const WORKER_RECIPES = ['full_sft', 'lora_adapter', 'qlora_adapter', 'continued_pretraining'];
const SYNTHETIC_RECIPES = ['full_sft', 'lora_adapter', 'continued_pretraining', 'scratch_pretraining'];

/** Every input of a run, editing the same draft as the wizard. */
export function AdvancedTrainingForm({ draft, tokenizers, models, datasetRevisions, pools, policies, runners, loading, busy, hardware, referenceRuntime, token, refreshKey }: {
  draft: ReturnType<typeof useDraft<TrainingConfiguration>>; tokenizers: Tokenizer[]; models: ModelVersion[]; datasetRevisions: DatasetRevision[]; pools: WorkerPool[];
  policies: BudgetPolicy[]; runners: Runner[]; loading: boolean; busy: boolean; hardware: ReturnType<typeof useHardwareInventory>; referenceRuntime: boolean; token: string; refreshKey: number;
}) {
  const [mode, setMode] = draft.field('mode'), [recipe, setRecipe] = draft.field('recipe');
  const [tokenizer, setTokenizer] = draft.field('tokenizer'), [base, setBase] = draft.field('base');
  const [selectedDataset, setSelectedDataset] = draft.field('selectedDataset'), [selectedPool, setSelectedPool] = draft.field('selectedPool');
  const [selectedPolicy, setSelectedPolicy] = draft.field('selectedPolicy'), [runner, setRunner] = draft.field('runner');
  const [seed, setSeed] = draft.field('seed'), [learningRate, setLearningRate] = draft.field('learningRate'), [validationInterval, setValidationInterval] = draft.field('validationInterval');
  const [archLayers, setArchLayers] = draft.field('archLayers'), [archHeads, setArchHeads] = draft.field('archHeads'), [archEmbd, setArchEmbd] = draft.field('archEmbd');
  const [, setModelName] = draft.field('modelName');
  const [, setPreset] = draft.field('preset'), [, setSteps] = draft.field('steps');
  const [corpusOpen, setCorpusOpen] = useState(false);
  // Explains a method that had to change because the new execution mode cannot run it.
  const [recipeNote, setRecipeNote] = useState('');
  const selectedModel = models.find(model => String(model.id) === base);
  const capability = selectedModel?.capabilities?.train;
  const registeredRevision = datasetRevisions.find(revision => String(revision.id) === selectedDataset);
  const worker = mode === 'worker';
  function changeMode(next: string) {
    setMode(next);
    // Keep the method when the new mode supports it; pool, budget and runner stay too, since they are only sent in worker mode.
    if ((next === 'worker' ? WORKER_RECIPES : SYNTHETIC_RECIPES).includes(recipe)) { setRecipeNote(''); return; }
    setRecipe('full_sft');
    setRecipeNote(next === 'worker'
      ? 'Training from scratch only runs as a synthetic run, so the method is back to full fine-tuning.'
      : 'That training method is not available in this execution mode, so the method is back to full fine-tuning.');
  }
  return <div className="training-advanced">
    <TrainingPresetPicker token={token} draft={draft} refreshKey={refreshKey} />

    <h2 className="training-full">Model</h2>
    <Select label={t('train.form.execution')} value={mode} onChange={e => changeMode(e.target.value)}
      options={[{ value: 'worker', label: t('train.form.localWorker') }, { value: 'simulation', label: t('train.syntheticRun') }]} />
    <Select label={t('train.form.method')} value={recipe} onChange={e => { setRecipe(e.target.value); setRecipeNote(''); }}>
      <option value="full_sft">{t('train.method.full')}</option>
      {worker && <option value="lora_adapter">{t('train.method.loraGpu')}</option>}
      {worker && <option value="qlora_adapter">{t('train.method.qloraApple')}</option>}
      {worker && <option value="continued_pretraining">{t('train.method.continuedGpu')}</option>}
      {!worker && <><option value="lora_adapter">{t('train.method.lora')}</option><option value="continued_pretraining">{t('train.method.continued')}</option><option value="scratch_pretraining">{t('train.method.scratch')}</option></>}
    </Select>
    {recipeNote && <p className="training-full muted" role="status">{recipeNote}</p>}
    {recipe === 'scratch_pretraining' && <div className="training-full"
      style={{ display: 'grid', gridTemplateColumns: 'repeat(3, minmax(0, 1fr))', gap: 'var(--space-12) var(--space-16)' }}>
      <TextControl label="Layers" required type="number" min="1" max="64" step="1" value={archLayers} onChange={event => setArchLayers(event.target.value)} />
      <TextControl label="Attention heads" required type="number" min="1" max="64" step="1" value={archHeads} onChange={event => setArchHeads(event.target.value)} />
      <TextControl label="Embedding width" required type="number" min="8" max="4096" step="1" value={archEmbd} onChange={event => setArchEmbd(event.target.value)} hint="The tokenizer sets the vocabulary. Hammerhead presets: nano 6/8/256, 1B 20/16/2048, 5B 40/24/3072." />
    </div>}
    <Select label={t('train.form.tokenizer')} required value={tokenizer} onChange={e => setTokenizer(e.target.value)} hint={<a href="#models">{t('train.form.tokenizerHint')}</a>}>
      <option value="">{t('train.form.selectTokenizer')}</option>
      {tokenizers.map(tok => <option key={tok.tokenizer_id} value={tok.id}>{tok.name} · r{tok.revision_no}{tok.vocabulary_size ? ` (${t('train.form.vocab', { size: tok.vocabulary_size })})` : ''}</option>)}
    </Select>
    {recipe !== 'scratch_pretraining' && <ResourcePicker label={t('train.form.baseModel')} loading={loading} disabled={busy} required value={base} onChange={value => { setBase(value); setModelName(''); }}
      options={models.map(m => ({ value: String(m.id), id: m.model_version_id, name: m.model_name, revision: m.revision_no, state: m.state,
        href: resourceHash('model-version', m.model_version_id), description: m.capabilities?.train.reason,
        unavailable: worker && (!m.capabilities?.train.eligible || !m.capabilities.train.recipes.includes(recipe)) ? m.capabilities?.train.reason || t('train.form.unsupportedMethod') : undefined }))} />}
    {base && worker && <div className="training-full"><ModelHardwareFit memory={selectedModel?.capabilities?.memory_requirements}
      targets={hardware.workers.filter(w => !selectedPool || String(w.pool) === selectedPool).map(w => workerHardware(w, hardware.reportedAt))}
      compatible={!capability || capability.eligible && capability.recipes.includes(recipe)}
      reason={capability?.eligible && !capability.recipes.includes(recipe) ? t('train.form.unsupportedMethod') : capability?.reason} headingLevel={3} />
      {hardware.error && <p className="muted" role="status">{t('train.form.hardwareUnavailable', { error: hardware.error })}</p>}</div>}
    {worker && !referenceRuntime && selectedModel && models.some(model => model.capabilities?.distillation) && <DistillationPanel draft={draft} models={models} disabled={busy} />}

    <h2 className="training-full">Data</h2>
    <ResourcePicker label={t('train.form.datasetVersion')} action={registeredRevision && <Identifier value={registeredRevision.manifest_digest} label={t('train.form.manifestDigest')} />} loading={loading} disabled={busy} required={worker} value={selectedDataset} onChange={setSelectedDataset}
      options={datasetRevisions.map(d => ({ value: String(d.id), id: d.revision_id, name: d.dataset_name || t('train.form.dataset'), revision: d.revision_no, state: d.state, description: d.row_count == null ? t('train.form.unknownExamples') : t('train.form.examples', { count: d.row_count }), href: resourceHash('dataset-revision', d.revision_id) }))} />
    {worker && recipe === 'continued_pretraining' && <Disclosure summary={t('train.form.buildCorpus')} variant="quiet" open={corpusOpen} onToggle={event => setCorpusOpen(event.currentTarget.open)}>{corpusOpen && <ContinuedCorpusBuilder key={refreshKey} token={token} revisions={datasetRevisions.map(d => ({ id: d.id, revision_id: d.revision_id, dataset_name: d.dataset_name, revision_no: d.revision_no, metadata: d.metadata as { preparation_kind?: string } | undefined }))} onPublished={id => { setSelectedDataset(String(id)); setPreset('custom'); setSteps('3'); }} />}</Disclosure>}
    {worker && registeredRevision && <div className="training-full"><PreparedDatasetPreview key={`${registeredRevision.revision_id}-${refreshKey}`} revisionId={registeredRevision.revision_id} token={token} /></div>}

    <h2 className="training-full">Compute</h2>
    <Select label={t('train.form.pool')} disabled={!worker} required={worker} value={selectedPool} onChange={e => setSelectedPool(e.target.value)}>
      <option value="">{t('train.form.selectPool')}</option>
      {pools.map(p => <option key={p.id} value={p.id}>{p.name} ({p.queue_name || t('train.form.defaultQueue')})</option>)}
    </Select>
    <Select label={t('train.form.budget')} disabled={!worker} required={worker} value={selectedPolicy} onChange={e => setSelectedPolicy(e.target.value)}>
      <option value="">{t('train.form.selectBudget')}</option>
      {policies.map(p => <option key={p.policy_id} value={p.policy_id} disabled={p.allowance !== undefined && Number(p.allowance.remaining_amount) <= 0}>{p.name} · {t('train.form.budgetRemaining', { remaining: p.allowance?.remaining_amount ?? t('train.form.remainingUnknown'), limit: p.limit_amount, unit: p.unit })}</option>)}
    </Select>
    {worker && <Select label={t('train.form.runner')} required value={runner} onChange={e => setRunner(e.target.value)}>
      <option value="">{t('train.form.selectRunner')}</option>
      {runners.map(r => <option key={r.manifest_id} value={r.id}>{r.name}</option>)}
    </Select>}
    <TextControl label={t('train.form.seed')} disabled={worker} required type="number" min="0" max="2147483647" step="1" value={seed} onChange={e => setSeed(e.target.value)}
      hint={worker ? "The worker's runtime sets the seed, so runs on shared hardware stay reproducible and comparable." : undefined} />
    {worker && referenceRuntime && <>
      <TextControl label={t('train.form.learningRate')} type="number" min="0.000001" max="0.2" step="any" value={learningRate} placeholder={t('train.form.runtimeDefault')} onChange={e => setLearningRate(e.target.value)} />
      <TextControl label={t('train.form.validationInterval')} hint={t('train.form.validationIntervalHint')} required type="number" min="0" max="1000" value={validationInterval} onChange={e => setValidationInterval(e.target.value)} />
    </>}
  </div>;
}
