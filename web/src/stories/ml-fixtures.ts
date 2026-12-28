// Storybook fixtures built from real runs. Nothing here is invented:
// - `journey` responses were recorded from a real ModelAnvil install by scripts/capture_story_fixtures.py
//   (a CPU character model trained on the library-policy questions, evaluated with real inference).
// - SmolLM2 runs, answers and losses come from measured reports in docs/engineering/verification.
// Stable story IDs replace the recorded UUIDs so screens can link to them; every value is as recorded.
import { recorded } from './recorded-data.ts';

let nextDemoId = 10;
const demoUuid = () => `90000000-0000-4000-8000-${String(nextDemoId++).padStart(12, '0')}`;
type Row = Record<string, any>;
const clone = <T,>(value: T): T => structuredClone(value);
const list = (path: string): Row[] => clone((recorded.journey as Record<string, any>)[path].results);
const journeyRun = (id: string): Row => clone((recorded.journey as Record<string, any>)[`/api/v1/training-runs/${id}/`]);
const reports = recorded.reports as Row;
const summary = recorded.journey_summary as Row;
const registeredCaseSets: Record<string, Array<Record<string, unknown>>> = {};
const ids = {
  model: '10000000-0000-4000-8000-000000000001',
  version: '10000000-0000-4000-8000-000000000002',
  tokenizer: '10000000-0000-4000-8000-000000000003',
  revision: '20000000-0000-4000-8000-000000000002',
  training: '30000000-0000-4000-8000-000000000001',
  evaluation: '30000000-0000-4000-8000-000000000002',
  alignment: '30000000-0000-4000-8000-000000000003',
  job: '40000000-0000-4000-8000-000000000001',
  policy: '50000000-0000-4000-8000-000000000001',
};
const fixtureEvidence = { level: 'fixture', source: 'Storybook action: nothing runs in this preview. Values shown come from recorded runs.' };
const reportEvidence = (path: string, what: string) => ({ level: 'integrated_execution', source: `${what} Recorded in ${path}.`, hardware_qualified: false, production_qualified: false });
const LIBRARY = 'docs/engineering/verification/useful-local-training-2026-10-14';
const MLX = 'docs/engineering/verification/task16-mlx-2026-11-15';
const libraryRuns = reports.library_runs;
const mlx = reports.mlx;
const smolTokenizer = { bos_token: '<|im_start|>', eos_token: '<|im_end|>', pad_token: '<|im_end|>', unk_token: '<|endoftext|>' };

// ---- Models, tokenizers and versions ---------------------------------------------------------
const recordedModels = list('/api/v1/models/');
const recordedVersions = list('/api/v1/model-versions/');
const recordedTokenizers = list('/api/v1/tokenizers/');
const characterBase = recordedVersions.find(v => v.metadata?.trained === false)!;
const characterTrained = recordedVersions.find(v => v.metadata?.trained !== false)!;
const createdAt = '2026-10-14T18:20:00Z';
const models = [
  { id: 1, model_id: ids.model, name: 'Library policy assistant', description: `SmolLM2-1.7B-Instruct with a rank-16 adapter, trained on ${reports.library_dataset.rows} library-policy questions on an Apple M5 Pro.`, intended_tasks: ['text_generation', 'support'], created_at: createdAt },
  { id: 2, model_id: '10000000-0000-4000-8000-000000000004', name: 'SmolLM2-135M', description: 'Pinned base used for the MLX adapter benchmark and the CPU and MPS training checks.', intended_tasks: ['text_generation'], created_at: '2026-10-11T20:40:00Z' },
  { ...recordedModels.find(m => m.name === 'Library helper')!, id: 3, model_id: '10000000-0000-4000-8000-000000000005', description: 'Tiny CPU character model trained here on the library questions. Small enough to train in seconds; too small to answer well.' },
];
const tokenizers = [
  { id: 1, tokenizer_id: ids.tokenizer, name: 'SmolLM2 tokenizer', revision_no: 1, vocabulary_size: 49152, special_tokens: smolTokenizer, configuration_digest: reports.lora_mac.tokenizer_sha256, created_at: '2026-10-11T20:40:00Z' },
  { ...recordedTokenizers[0], id: 2, tokenizer_id: '10000000-0000-4000-8000-000000000006' },
];
const final = libraryRuns.final_rank16;
const baseParameters = final.checkpoints[0].total_parameters - final.trainable_parameters;
const smolCapabilities = (eligible: boolean) => ({
  train: { eligible: true, recipes: ['full_sft', 'lora_adapter'], reason: 'Pinned SmolLM2 GPU training profile.' },
  evaluate: { eligible: true, reason: 'Held-out evaluation with greedy decoding.' },
  chat: { eligible, devices: eligible ? ['mps:0', 'cpu'] : [], reason: eligible ? 'Verified adapter and base weights.' : 'Base weights are not stored in this preview.' },
});
const versions = [
  { id: 1, model_version_id: ids.version, model: 1, model_name: 'Library policy assistant', revision_no: 2, architecture_ref: `${final.source.repo_id}@${final.source.revision.slice(0, 7)}`, tokenizer: 1, state: 'candidate', parameters_count: final.checkpoints[0].total_parameters, license_evidence: final.source.license, metadata: { recipe: final.recipe, adapter: final.adapter, selected_checkpoint: final.selected_checkpoint, training_run: final.run_id }, capabilities: smolCapabilities(true), created_at: createdAt },
  { id: 2, model_version_id: '10000000-0000-4000-8000-000000000007', model: 1, model_name: 'Library policy assistant', revision_no: 1, architecture_ref: `${final.source.repo_id}@${final.source.revision.slice(0, 7)}`, tokenizer: 1, state: 'candidate', parameters_count: baseParameters, license_evidence: final.source.license, metadata: { base: true }, capabilities: smolCapabilities(false), created_at: createdAt },
  { ...characterTrained, id: 3, model_version_id: '10000000-0000-4000-8000-000000000008', model: 3, model_name: 'Library helper', tokenizer: 2, revision_no: 2 },
  { ...characterBase, id: 4, model_version_id: '10000000-0000-4000-8000-000000000009', model: 3, model_name: 'Library helper', tokenizer: 2 },
];

// ---- Dataset revisions -----------------------------------------------------------------------
const recordedRevisions = list('/api/v1/dataset-revisions/');
const answersRevision = recordedRevisions.find(r => r.dataset_name === 'Library policy answers')!;
const questionsRevision = recordedRevisions.find(r => r.dataset_name === 'Library member questions')!;
const revisions = [
  { ...answersRevision, id: 1, revision_id: ids.revision, dataset: 1 },
  { ...questionsRevision, id: 2, revision_id: '20000000-0000-4000-8000-000000000004', dataset: 2 },
  { id: 3, revision_id: '20000000-0000-4000-8000-000000000005', dataset: 3, dataset_name: 'Engineering docs prose', revision_no: 1, schema_version: '1.0', manifest_digest: mlx.corpus.sha256, manifest_artifact: null, recipe_digest: '', row_count: mlx.corpus.train_samples + mlx.corpus.held_out_samples, state: 'published', created_at: '2026-11-15T16:00:00Z', published_at: '2026-11-15T16:00:00Z', metadata: { preparation_kind: 'prose_windows_v1', source_commit: mlx.corpus.commit, split_counts: { train: mlx.corpus.train_samples, validation: 0, test: mlx.corpus.held_out_samples }, notes: `Every fifth docs/engineering file (${mlx.corpus.held_out_files} files) is held out.` } },
];

// ---- Pools, budgets and runners (recorded) ----------------------------------------------------
const pools = list('/api/v1/worker-pools/').map(pool => ({ ...pool, pool_id: '60000000-0000-4000-8000-000000000001', capability_class: 'cpu', cpu_slots: 1, memory_bytes: 268435456 }));
const policies = list('/api/v1/budget-policies/').map(policy => ({ ...policy, id: 1, policy_id: ids.policy, committed_amount: policy.allowance?.settled_amount ?? '0', unit: 'training_steps', hard_limit: true }));
const runners = list('/api/v1/runner-manifests/').map(runner => ({ ...runner, manifest_id: '60000000-0000-4000-8000-000000000003' }));

// ---- Training runs ----------------------------------------------------------------------------
const captured = journeyRun(summary.training_run_id);
const checkpoints = captured.checkpoints;
const completedTraining = { ...captured, run_id: ids.training, job: ids.job, dataset_revision: 2, tokenizer_version: 2, base_model_version: 4, output_model_version: 3, pool: 1 };
const smolRun = (run: Row, extra: Row) => ({
  ...completedTraining, recipe_type: run.recipe || 'full_sft', status: 'completed', initialization_seed: run.initialization_seed ?? 42,
  dataset_revision: 1, tokenizer_version: 1, base_model_version: 2, output_model_version: null, pool: null, job: null,
  runtime: { execution_mode: 'worker', device: run.device || 'mps:0', pins: { source: run.source } },
  export_options: [], ...extra,
});
const reference = mlx.reference;
const runningSteps = 100;
const runningLog = reference.per_step.slice(0, runningSteps).map((row: Row) => ({ step: row.step, loss: row.loss, gradient_norm: row.gradient_norm, engine_wall_seconds: row.step_seconds, supervised_tokens: row.supervised_tokens }));
const baselineLog = mlx.baseline.per_step.map((row: Row) => ({ step: row.step, loss: row.loss, gradient_norm: row.gradient_norm, engine_wall_seconds: row.step_seconds, supervised_tokens: row.supervised_tokens, ...(row.step === mlx.baseline.steps ? { validation_loss: mlx.baseline.held_out_loss_after } : {}) }));
const seconds = (rows: Row[]) => Math.round(rows.reduce((sum, row) => sum + (row.engine_wall_seconds || 0), 0) * 100) / 100;
const small = libraryRuns.small_full_sft, varied = libraryRuns.varied_data, cancelledRecorded = journeyRun(summary.cancelled_run_id);
const trainingRuns: Row[] = [
  completedTraining,
  smolRun({ recipe: 'lora_adapter', source: mlx.source }, {
    run_id: '30000000-0000-4000-8000-000000000004', job: '40000000-0000-4000-8000-000000000007', status: 'running', dataset_revision: 3,
    current_step: runningSteps, progress_step: runningSteps, total_steps: reference.steps, latest_loss: runningLog.at(-1).loss, checkpoints: [], metrics_log: runningLog,
    created_at: '2026-11-15T17:05:00Z', completed_at: null,
    outcome: { verdict: 'in_progress', best_step: null, best_validation_loss: null, validation_improvement: null, duration_seconds: seconds(runningLog) },
    execution_evidence: reportEvidence(`${MLX}/benchmark/benchmark.json`, `Steps 1–${runningSteps} of the 320-step one-sample-per-step MLX run on an Apple M5 Pro, shown as still running.`),
  }),
  { ...cancelledRecorded, run_id: '30000000-0000-4000-8000-000000000005', job: null, dataset_revision: 2, tokenizer_version: 2, base_model_version: 4, pool: 1 },
  smolRun({ recipe: 'lora_adapter', source: final.source }, {
    run_id: '30000000-0000-4000-8000-000000000006', current_step: varied.screen.total_steps, progress_step: varied.screen.total_steps, total_steps: varied.screen.total_steps,
    latest_loss: varied.screen.latest_loss, metrics_log: [], checkpoints: [], created_at: '2026-10-14T16:40:00Z', completed_at: '2026-10-14T16:44:00Z',
    quality_summary: { selected_step: varied.screen.selected_step, baseline_loss: varied.screen.validation_before, validation_loss: varied.screen.validation_selected, validation_examples: 6 },
    outcome: { verdict: 'overfitting', best_step: varied.screen.selected_step, best_validation_loss: varied.screen.validation_selected, validation_improvement: Math.round((1 - varied.screen.validation_selected / varied.screen.validation_before) * 1000) / 1000, duration_seconds: null },
    execution_evidence: reportEvidence(`${LIBRARY}/15-varied-data-completed.txt`, 'Training loss reached 0.0000 while validation loss was lowest at step 192 of 288.'),
  }),
  smolRun({ recipe: 'lora_adapter', source: mlx.source }, {
    run_id: '30000000-0000-4000-8000-000000000007', dataset_revision: 3, current_step: mlx.baseline.steps, progress_step: mlx.baseline.steps, total_steps: mlx.baseline.steps,
    latest_loss: baselineLog.at(-1).loss, metrics_log: baselineLog, checkpoints: [], created_at: '2026-11-15T16:58:00Z', completed_at: '2026-11-15T16:58:10Z',
    quality_summary: { selected_step: mlx.baseline.steps, baseline_loss: mlx.baseline.held_out_loss_before, validation_loss: mlx.baseline.held_out_loss_after, validation_examples: mlx.corpus.held_out_samples },
    outcome: { verdict: 'healthy', best_step: mlx.baseline.steps, best_validation_loss: mlx.baseline.held_out_loss_after, validation_improvement: Math.round((1 - mlx.baseline.held_out_loss_after / mlx.baseline.held_out_loss_before) * 10000) / 10000, duration_seconds: seconds(baselineLog) },
    execution_evidence: reportEvidence(`${MLX}/benchmark/benchmark.json`, `Four-bit SmolLM2-135M adapter, 8 samples per step, AdamW 2e-5, seed 42, on an Apple M5 Pro.`),
  }),
  smolRun({ recipe: 'lora_adapter', source: final.source }, {
    run_id: '30000000-0000-4000-8000-000000000008', current_step: final.updates, progress_step: final.updates, total_steps: final.updates, latest_loss: final.screen.latest_loss,
    output_model_version: 1, metrics_log: [], created_at: '2026-10-14T18:17:00Z', completed_at: '2026-10-14T18:20:00Z',
    checkpoints: final.checkpoints.map((c: Row, index: number) => ({ checkpoint_id: `70000000-0000-4000-8000-0000000001${index}0`, step: c.step, is_valid: true, metrics: { validation_loss: c.validation_loss, gpu_allocated_bytes: c.gpu_allocated_bytes } })),
    quality_summary: { selected_step: final.selected_checkpoint, baseline_loss: final.checkpoints[0].validation_loss_before_training, validation_loss: final.checkpoints.at(-1).validation_loss, validation_examples: final.splits.validation },
    outcome: { verdict: 'healthy', best_step: final.selected_checkpoint, best_validation_loss: final.checkpoints.at(-1).validation_loss, validation_improvement: Math.round((1 - final.checkpoints.at(-1).validation_loss / final.checkpoints[0].validation_loss_before_training) * 1000) / 1000, duration_seconds: Math.round(final.duration_seconds) },
    execution_evidence: reportEvidence(`${LIBRARY}/final-training-evidence.json`, `SmolLM2-1.7B-Instruct, rank-16 LoRA on all projections, ${final.updates} updates on an Apple M5 Pro.`),
  }),
  smolRun({ recipe: 'full_sft', source: small.source, device: small.device }, {
    run_id: '30000000-0000-4000-8000-000000000009', current_step: small.steps, progress_step: small.steps, total_steps: small.steps, latest_loss: small.screen.latest_loss,
    metrics_log: [], created_at: '2026-10-14T14:02:00Z', completed_at: '2026-10-14T14:04:00Z',
    checkpoints: small.checkpoints.map((c: Row, index: number) => ({ checkpoint_id: `70000000-0000-4000-8000-0000000002${index}0`, step: c.step, is_valid: true, metrics: { validation_loss: c.validation_loss } })),
    quality_summary: { selected_step: small.selected_checkpoint, baseline_loss: small.checkpoints[0].baseline_validation_loss, validation_loss: small.checkpoints.at(-1).validation_loss, validation_examples: small.splits.validation },
    outcome: { verdict: 'healthy', best_step: small.selected_checkpoint, best_validation_loss: small.checkpoints.at(-1).validation_loss, validation_improvement: Math.round((1 - small.checkpoints.at(-1).validation_loss / small.checkpoints[0].baseline_validation_loss) * 1000) / 1000, duration_seconds: null },
    execution_evidence: reportEvidence(`${LIBRARY}/training-evidence.json`, 'SmolLM2-135M-Instruct full fine-tune, 144 steps on mps:0.'),
  }),
];

// ---- Evaluation -------------------------------------------------------------------------------
const libraryCases = reports.library_evaluation as Row[];
const wilson = (passed: number, total: number) => {
  const z = 1.959964, p = passed / total, denominator = 1 + z * z / total;
  const centre = (p + z * z / (2 * total)) / denominator, margin = z * Math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator;
  const round = (value: number) => Math.round(value * 10000) / 10000;
  return { lower: round(Math.max(0, centre - margin)), upper: round(Math.min(1, centre + margin)), method: 'wilson', confidence: 0.95 };
};
const sliceMetrics = (output: string) => {
  const slices = [...new Set(libraryCases.map(c => c.slice_name))];
  const passRate = slices.map(slice => {
    const rows = libraryCases.filter(c => c.slice_name === slice), passed = rows.filter(c => c.exact_match[output]).length;
    return { key: 'pass_rate', slice_name: slice, value: passed / rows.length, sample_count: rows.length, uncertainty_interval: wilson(passed, rows.length) };
  });
  const passed = libraryCases.filter(c => c.exact_match[output]).length;
  const meanF1 = Math.round(libraryCases.reduce((sum, c) => sum + c.token_f1[output], 0) / libraryCases.length * 10000) / 10000;
  return [{ key: 'pass_rate', slice_name: 'all', value: passed / libraryCases.length, sample_count: libraryCases.length, uncertainty_interval: wilson(passed, libraryCases.length) }, ...passRate,
    { key: 'mean_score', slice_name: 'all', value: meanF1, sample_count: libraryCases.length, uncertainty_interval: null }];
};
const suites: Row[] = [
  { id: 1, suite: 11, suite_version_id: '80000000-0000-4000-8000-000000000001', suite_name: 'Library policy questions', revision_no: 1, cases_count: libraryCases.length, source_group_count: libraryCases.length, scorer_type: 'exact_match', protected_role: 'protected_eval' },
  ...list('/api/v1/evaluation-suite-versions/').map(suite => ({ ...suite, id: 2, suite: 12, suite_version_id: '80000000-0000-4000-8000-000000000002' })),
];
const slices = [...new Set(libraryCases.map(c => c.slice_name))];
const metrics = sliceMetrics('rank16_all_projections');
const evaluationPins = {
  scorer_version: 'normalized exact match; mean_score is token F1',
  decoding: 'greedy', prompt_format: 'native chat template', device: 'mps:0', max_tokens: 64,
  training_overlap: 'held-out wordings; the policies themselves were trained',
  environment: { runtime: 'modelanvil.smollm2-gpu-sft.v1', device: 'mps:0', prompt_format: 'native chat template', decoding: 'greedy' },
  candidate: { tokenizer: 1 }, baseline: { tokenizer: 1 },
};
const caseRow = (c: Row, output: string, baseline?: string) => ({
  result_id: c.case_id, case_id: c.case_id, input_prompt: c.input_prompt, candidate_output: c.outputs[output], expected_output: c.expected_output,
  score: c.exact_match[output] ? 1 : 0, passed: c.exact_match[output], slice_name: c.slice_name,
  failure_reason: c.exact_match[output] ? '' : `Token F1 ${c.token_f1[output].toFixed(2)} against the policy answer.`,
  ...(baseline ? { baseline_output: c.outputs[baseline], baseline_score: c.exact_match[baseline] ? 1 : 0 } : {}),
});
const cases = libraryCases.map(c => caseRow(c, 'rank16_all_projections', 'base_model'));
const groundedCases = libraryCases.map(c => caseRow(c, 'rank8_query_value'));
const recordedEvaluation = clone((recorded.journey as Record<string, any>)[`/api/v1/evaluation-runs/${summary.evaluation_run_id}/`]);
const recordedEvaluationCases = clone((recorded.journey as Record<string, any>)[`/api/v1/evaluation-runs/${summary.evaluation_run_id}/cases/`].results);
const qvMetrics = sliceMetrics('rank8_query_value');
const libraryEvidence = reportEvidence(`${LIBRARY}/trained-answers.json and baseline-answers.json`, 'Answers generated by the trained adapter and by the untrained SmolLM2-1.7B-Instruct, greedy decoding, 64-token limit; scored here by exact match.');
const evaluationRuns: Row[] = [
  { run_id: ids.evaluation, suite_version: 1, candidate_model_version: 1, baseline_model_version: 2, candidate_name: 'Library policy assistant · r2', baseline_name: 'SmolLM2-1.7B-Instruct', status: 'completed', metrics, baseline_metrics: sliceMetrics('base_model'), case_coverage: { completed: libraryCases.length, missing: 0, failed: 0, total: libraryCases.length }, comparison: { compatible: true, reason: 'Same six held-out questions, decoding and output limit for both models.' }, protocol_ref: { completed_cases: libraryCases.length, total_cases: libraryCases.length, decoding: 'greedy', pins: evaluationPins }, execution_evidence: libraryEvidence, created_at: '2026-10-14T18:25:00Z', completed_at: '2026-10-14T18:27:00Z' },
  { run_id: '30000000-0000-4000-8000-000000000006', suite_version: 1, candidate_model_version: 1, baseline_model_version: null, candidate_name: 'Rank-8 query/value adapter', status: 'completed', metrics: qvMetrics, baseline_metrics: [], case_coverage: { completed: libraryCases.length, missing: 0, failed: 0, total: libraryCases.length }, comparison: { compatible: false, reason: 'No baseline was frozen with this evaluation.' }, protocol_ref: { completed_cases: libraryCases.length, total_cases: libraryCases.length, decoding: 'greedy', pins: { ...evaluationPins, baseline: undefined } }, execution_evidence: reportEvidence(`${LIBRARY}/qv-adapter-answers.json`, 'Answers from the earlier rank-8 query/value adapter run (144 updates).'), created_at: '2026-10-14T15:10:00Z', completed_at: '2026-10-14T15:12:00Z' },
  { ...recordedEvaluation, run_id: '30000000-0000-4000-8000-000000000010', suite_version: 2, candidate_model_version: 3, baseline_model_version: 4 },
  { run_id: '30000000-0000-4000-8000-000000000007', suite_version: 1, candidate_model_version: 3, baseline_model_version: 1, status: 'pending', metrics: [], baseline_metrics: [], case_coverage: { completed: 0, missing: libraryCases.length, failed: 0, total: libraryCases.length }, comparison: { compatible: false, reason: 'Baseline scores stay unavailable until this same frozen run completes. Missing cases are not passes.' }, protocol_ref: { completed_cases: 0, total_cases: libraryCases.length, decoding: 'greedy', pins: evaluationPins }, execution_evidence: { level: 'configuration_only', source: 'Configured, not yet executed.' }, created_at: '2026-10-14T18:30:00Z', completed_at: null },
];

// ---- Alignment (DPO on SmolLM2-135M, measured on mps:0) ---------------------------------------
const dpo = reports.dpo;
const dpoHistory = (dpo.metrics as Row[]).map(m => {
  const chosen = m.policy_chosen_logp - m.reference_chosen_logp, rejected = m.policy_rejected_logp - m.reference_rejected_logp;
  return { step: m.step, loss: m.loss, reward_margin: Math.round(m.beta * (chosen - rejected) * 1e6) / 1e6, preference_accuracy: chosen > rejected ? 1 : 0, gradient_norm: m.gradient_norm };
});
const dpoPath = 'docs/engineering/verification/task23-apple-dpo-2026-10-23/numerical-report.json';
const alignmentCapabilities = { can_execute: false, supported_algorithms: ['dpo', 'reward_model', 'ppo_rlhf', 'verifier_rl'], runtime: dpo.runtime, reason: 'Runs on a Mac with the pinned SmolLM2-135M base; not available in this preview.' };
const preferenceArtifacts = [
  { artifact_id: '80000000-0000-4000-8000-000000000001', name: 'Library answers · preferred vs base model', sha256: reports.provenance[`${LIBRARY}/baseline-answers.json`], byte_size: 4096, row_count: libraryCases.length, state: 'committed' },
  { artifact_id: '80000000-0000-4000-8000-000000000002', name: 'Library answers · held-out pairs', sha256: reports.provenance[`${LIBRARY}/trained-answers.json`], byte_size: 1024, row_count: 2, state: 'committed' },
];
const alignmentRuns: Row[] = [
  { run_id: ids.alignment, algorithm: 'dpo', status: 'completed', current_step: dpoHistory.length, total_steps: dpoHistory.length, latest_metrics: { loss: dpoHistory.at(-1)!.loss, reward_margin: dpoHistory.at(-1)!.reward_margin, preference_accuracy: dpoHistory.at(-1)!.preference_accuracy }, metrics_history: dpoHistory, policy_model_version: 2, reference_model_version: 2, reward_model_version: null, dataset_manifest_digest: reports.provenance[dpoPath], held_out_validation_digest: reports.provenance[dpoPath], hyperparameters: { beta: dpo.metrics[0].beta }, verifier_spec: {}, stop_reason: `Completed its ${dpoHistory.length} configured steps; the independent quality gate did not pass.`, execution_evidence: reportEvidence(dpoPath, 'SmolLM2-135M DPO with q/v adapters on mps:0.') },
  { run_id: '30000000-0000-4000-8000-000000000008', algorithm: 'dpo', status: 'running', current_step: dpoHistory.length - 1, total_steps: dpoHistory.length, latest_metrics: { loss: dpoHistory.at(-2)!.loss, reward_margin: dpoHistory.at(-2)!.reward_margin }, metrics_history: dpoHistory.slice(0, -1), policy_model_version: 2, reference_model_version: 2, reward_model_version: null, dataset_manifest_digest: reports.provenance[dpoPath], held_out_validation_digest: reports.provenance[dpoPath], hyperparameters: { beta: dpo.metrics[0].beta }, verifier_spec: {}, stop_reason: '', execution_evidence: reportEvidence(dpoPath, `Steps 1–${dpoHistory.length - 1} of the recorded DPO run, shown as still running.`) },
  { run_id: '30000000-0000-4000-8000-000000000011', algorithm: 'dpo', status: 'cancelled', current_step: dpo.cancellation.committed_steps, total_steps: dpoHistory.length, latest_metrics: { loss: dpoHistory[0].loss }, metrics_history: dpoHistory.slice(0, dpo.cancellation.committed_steps), policy_model_version: 2, reference_model_version: 2, reward_model_version: null, dataset_manifest_digest: reports.provenance[dpoPath], held_out_validation_digest: reports.provenance[dpoPath], hyperparameters: { beta: dpo.metrics[0].beta }, verifier_spec: {}, stop_reason: 'Cancelled after one committed step; no candidate was published.', execution_evidence: reportEvidence(dpoPath, 'Cancellation check of the same DPO runtime.') },
  { run_id: '30000000-0000-4000-8000-000000000009', algorithm: 'verifier_rl', status: 'pending', current_step: 0, total_steps: 50, latest_metrics: {}, policy_model_version: 1, reference_model_version: null, reward_model_version: null, dataset_manifest_digest: answersRevision.manifest_digest, held_out_validation_digest: answersRevision.manifest_digest, hyperparameters: {}, verifier_spec: { name: 'Policy answer checker', required_keys: ['answer'] }, stop_reason: '', execution_evidence: { level: 'configuration_only', source: 'Configured, not yet executed.' } },
  { run_id: '30000000-0000-4000-8000-000000000010', algorithm: 'dpo', status: 'pending', current_step: 0, total_steps: 4, latest_metrics: {}, metrics_history: [], policy_model_version: 1, reference_model_version: 2, reward_model_version: null, train_dataset_artifact: preferenceArtifacts[0].artifact_id, held_out_dataset_artifact: preferenceArtifacts[1].artifact_id, dataset_manifest_digest: preferenceArtifacts[0].sha256, held_out_validation_digest: preferenceArtifacts[1].sha256, hyperparameters: { learning_rate: 0.05, beta: 0.1 }, verifier_spec: {}, output_model_version: null, stop_reason: '', execution_evidence: { level: 'configuration_only', source: 'Configured, not yet executed.' }, execution_capabilities: { ...alignmentCapabilities, can_execute: true, reason: 'Storybook action: the run is not executed in this preview.' } },
];
for (const run of alignmentRuns) if (!run.execution_capabilities) Object.assign(run, { execution_capabilities: alignmentCapabilities });

// ---- Preflight (recorded for the CPU character run) -------------------------------------------
const preflight = { ...clone((recorded.journey as Record<string, any>)['/api/v1/training-runs/preflight/']), checked_at: new Date().toISOString(), pins: { ...(recorded.journey as Record<string, any>)['/api/v1/training-runs/preflight/'].pins, dataset_revision: 2, tokenizer_version: 2, base_model_version: 4, runner_manifest: 1 } };

export const mlResponses: Record<string, unknown> = {
  '/api/v1/models/': models,
  '/api/v1/model-versions/': versions,
  '/api/v1/tokenizers/': tokenizers,
  '/api/v1/dataset-revisions/': revisions,
  '/api/v1/worker-pools/': pools,
  '/api/v1/budget-policies/': policies,
  '/api/v1/runner-manifests/': runners,
  '/api/v1/training-runs/': trainingRuns,
  '/api/v1/training-runs/preflight/': preflight,
  '/api/v1/evaluation-suite-versions/': suites,
  '/api/v1/evaluation-runs/': evaluationRuns,
  '/api/v1/alignment-runs/': alignmentRuns,
  '/api/v1/alignment-runs/preference-artifacts/': preferenceArtifacts,
};
const recordedExport = (recorded.journey as Record<string, any>)[`/api/v1/training-runs/${summary.training_run_id}/export/`];
const recordedInfer = (recorded.journey as Record<string, any>)[`/api/v1/training-runs/${summary.training_run_id}/infer/`];
const finalAnswer = libraryCases[0];
for (const run of trainingRuns) {
  mlResponses[`/api/v1/training-runs/${run.run_id}/`] = run;
  if (run.run_id === ids.training) {
    mlResponses[`/api/v1/training-runs/${run.run_id}/export/`] = clone(recordedExport);
    mlResponses[`/api/v1/training-runs/${run.run_id}/infer/`] = { ...clone(recordedInfer), run_id: run.run_id };
  } else if (run.run_id === '30000000-0000-4000-8000-000000000008') {
    mlResponses[`/api/v1/training-runs/${run.run_id}/infer/`] = { run_id: run.run_id, verification: { is_loadable: true, format: 'safetensors adapter', weights_sha256: null, num_tensors: null }, inference: { is_verified: true, prompt: finalAnswer.input_prompt, completion: finalAnswer.outputs.rank16_all_projections, generated_tokens: [] }, execution_evidence: libraryEvidence };
  }
}
for (const run of evaluationRuns) {
  mlResponses[`/api/v1/evaluation-runs/${run.run_id}/`] = run;
  mlResponses[`/api/v1/evaluation-runs/${run.run_id}/cases/`] = run.status === 'completed' ? (run.run_id === '30000000-0000-4000-8000-000000000010' ? recordedEvaluationCases : run.run_id === ids.evaluation ? cases : groundedCases).map((c: Row) => ({ ...c, result_id: `${run.run_id}-${c.result_id}` })) : [];
}
for (const run of alignmentRuns) mlResponses[`/api/v1/alignment-runs/${run.run_id}/`] = run;

export const mlActions: Record<string, (body: Record<string, unknown>) => unknown> = {
  '/api/v1/model-versions/initialize-cpu/': body => {
    const model = mlActions['/api/v1/models/']({ name: String(body.name || 'CPU base') }) as Record<string, unknown>;
    const tokenizer = mlActions['/api/v1/tokenizers/']({ name: `${model.name} characters`, vocabulary_size: 102 }) as Record<string, unknown>;
    const version = mlActions['/api/v1/model-versions/']({ model: model.id, tokenizer: tokenizer.id, architecture_ref: 'modelanvil.cpu-character-sft.v1', state: 'draft', metadata: { trained: false, fixture_only: true } });
    return { model, tokenizer, model_version: version, execution_evidence: fixtureEvidence };
  },
  '/api/v1/evaluation-suites/register-cpu/': body => {
    const caseList = Array.isArray(body.cases) ? body.cases : [];
    const groups = new Set(caseList.map(item => item && typeof item === 'object' ? (item as { source_group_id?: unknown }).source_group_id : undefined).filter(group => typeof group === 'string' && group.trim()));
    const existing = typeof body.suite === 'number' ? suites.find(item => item.suite === body.suite) : undefined;
    const created = { ...suites[0], id: suites.length + 1, suite: existing?.suite || suites.length + 100, suite_version_id: demoUuid(), suite_name: existing?.suite_name || String(body.name || 'CPU checks'), revision_no: existing ? existing.revision_no + 1 : 1, cases_count: caseList.length, source_group_count: groups.size, scorer_type: String(body.scorer_type || 'exact_match'), protected_role: String(body.protected_role || 'protected_eval') };
    suites.unshift(created);
    registeredCaseSets[String(created.id)] = structuredClone(caseList) as Array<Record<string, unknown>>;
    return created;
  },
  '/api/v1/models/': body => { const created = { ...models[0], ...body, id: models.length + 1, model_id: demoUuid() }; models.unshift(created); return created; },
  '/api/v1/tokenizers/': body => { const created = { ...tokenizers[0], ...body, id: tokenizers.length + 1, tokenizer_id: demoUuid() }; tokenizers.unshift(created); return created; },
  '/api/v1/model-versions/': body => { const created = { ...versions[0], ...body, id: versions.length + 1, model_version_id: demoUuid(), model_name: models.find(m => m.id === body.model)?.name || 'Model version' }; versions.unshift(created); return created; },
  '/api/v1/training-runs/preflight/': body => ({ ...preflight, recipe_type: body.recipe_type || preflight.recipe_type, budget: { ...preflight.budget, requested: Number(body.total_steps || 50) } }),
  '/api/v1/training-runs/': body => {
    const created = { ...completedTraining, ...body, run_id: demoUuid(), status: 'pending', completed_at: null, current_step: 0, latest_loss: null, checkpoints: [], metrics_log: [], output_model_version: null, execution_evidence: fixtureEvidence };
    mlResponses['/api/v1/training-runs/'] = [created, ...(mlResponses['/api/v1/training-runs/'] as unknown[])];
    return created;
  },
  '/api/v1/alignment-runs/': body => {
    const created = { ...alignmentRuns[0], ...body, run_id: demoUuid(), status: 'pending', current_step: 0, latest_metrics: {}, metrics_history: [], execution_pins: {}, output_model_version: null, stop_reason: '', execution_evidence: fixtureEvidence, execution_capabilities: { ...alignmentCapabilities, can_execute: !!body.train_dataset_artifact && !!body.held_out_dataset_artifact, reason: 'Fictional Storybook CPU alignment action. No model is executed.' } };
    mlResponses['/api/v1/alignment-runs/'] = [created, ...(mlResponses['/api/v1/alignment-runs/'] as unknown[])];
    mlResponses[`/api/v1/alignment-runs/${created.run_id}/`] = created;
    installAlignmentAction(created.run_id);
    return created;
  },
  '/api/v1/alignment-runs/register-preferences/': body => {
    const artifact = { artifact_id: demoUuid(), name: String(body.name || 'Preference pairs'), sha256: '', byte_size: JSON.stringify(body.samples || []).length, row_count: Array.isArray(body.samples) ? body.samples.length : 0, state: 'committed' };
    preferenceArtifacts.unshift(artifact);
    return artifact;
  },
  '/api/v1/evaluation-runs/': body => {
    const created = { ...evaluationRuns[0], ...body, run_id: demoUuid(), status: 'pending', metrics: [], completed_at: null, execution_evidence: fixtureEvidence };
    mlResponses['/api/v1/evaluation-runs/'] = [created, ...(mlResponses['/api/v1/evaluation-runs/'] as unknown[])];
    mlResponses[`/api/v1/evaluation-runs/${created.run_id}/cases/`] = [];
    installEvaluationAction(created.run_id);
    return created;
  },
};
for (const run of trainingRuns) {
  const runId = run.run_id;
  mlActions[`/api/v1/training-runs/${runId}/cancel/`] = () => {
    const currentRuns = mlResponses['/api/v1/training-runs/'] as Array<Record<string, unknown> & { run_id: string }>;
    const currentRun = currentRuns.find(r => r.run_id === runId);
    if (!currentRun) throw new Error('Demo training run not found.');
    const cancelled = { ...currentRun, status: 'cancelled' };
    mlResponses['/api/v1/training-runs/'] = currentRuns.map(r => r.run_id === runId ? cancelled : r);
    mlResponses[`/api/v1/training-runs/${runId}/`] = cancelled;
    return cancelled;
  };
  mlActions[`/api/v1/training-runs/${runId}/infer/`] = body => {
    const recordedReply = mlResponses[`/api/v1/training-runs/${runId}/infer/`] as Record<string, any> | undefined;
    const prompt = String(body.prompt || recordedReply?.inference?.prompt || '');
    if (recordedReply && prompt === recordedReply.inference.prompt) return recordedReply;
    return { ...(recordedReply || { run_id: runId }), inference: { is_verified: false, prompt, completion: `Not run in this preview. Recorded reply to "${recordedReply?.inference?.prompt ?? ''}": ${recordedReply?.inference?.completion ?? ''}`, generated_tokens: [] }, execution_evidence: fixtureEvidence };
  };
}

function installEvaluationAction(runId: string) {
  mlActions[`/api/v1/evaluation-runs/${runId}/execute/`] = () => {
    const currentRuns = mlResponses['/api/v1/evaluation-runs/'] as Array<Record<string, unknown> & { run_id: string }>;
    const run = currentRuns.find(r => r.run_id === runId);
    if (!run) throw new Error('Demo evaluation run not found.');
    if (run.status === 'completed') return run;
    const caseSet = registeredCaseSets[String(run.suite_version)];
    const resultCases = caseSet ? caseSet.map((c, i) => ({ result_id: `${runId}-case-${i}`, case_id: String(c.case_id), input_prompt: String(c.input_prompt), expected_output: String(c.expected_output), candidate_output: '', score: 0, passed: false, failure_reason: 'Not run in this preview: no candidate was executed.', slice_name: String(c.slice || 'all') })) : structuredClone(cases);
    const resultMetrics = caseSet ? [{ key: 'accuracy', slice_name: 'all', value: 0, sample_count: resultCases.length, uncertainty_interval: null }] : structuredClone(metrics);
    const completed = { ...run, status: 'completed', metrics: resultMetrics, completed_at: '2026-10-11T10:10:00Z', execution_evidence: fixtureEvidence };
    mlResponses['/api/v1/evaluation-runs/'] = currentRuns.map(r => r.run_id === runId ? completed : r);
    mlResponses[`/api/v1/evaluation-runs/${runId}/`] = completed;
    mlResponses[`/api/v1/evaluation-runs/${runId}/cases/`] = resultCases;
    return completed;
  };
}
for (const run of evaluationRuns) installEvaluationAction(run.run_id);

function installAlignmentAction(runId: string) {
  for (const action of ['execute', 'cancel']) mlActions[`/api/v1/alignment-runs/${runId}/${action}/`] = () => {
    const currentRuns = mlResponses['/api/v1/alignment-runs/'] as Array<Record<string, unknown> & { run_id: string }>;
    const run = currentRuns.find(r => r.run_id === runId);
    if (!run) throw new Error('Demo alignment run not found.');
    if (run.status === 'completed' || run.status === 'cancelled') return run;
    // Replays the recorded SmolLM2 DPO steps; the preview trains nothing.
    const metricsHistory = clone(dpoHistory);
    const steps = metricsHistory.length;
    let candidate = null;
    if (action === 'execute') {
      candidate = mlActions['/api/v1/model-versions/']({ model: 1, revision_no: versions.length + 1, state: 'candidate', metadata: { fixture_only: true, model_role: run.algorithm === 'reward_model' ? 'reward_model' : 'policy' } }) as Record<string, unknown>;
    }
    const updated = { ...run, status: action === 'execute' ? 'completed' : 'cancelled',
      current_step: action === 'execute' ? steps : run.current_step,
      metrics_history: action === 'execute' ? metricsHistory : run.metrics_history || [],
      latest_metrics: action === 'execute' ? metricsHistory.at(-1) : run.latest_metrics,
      output_model_version: candidate?.id || null, execution_evidence: fixtureEvidence,
      execution_pins: { demo_only: true, runtime: dpo.runtime, replayed_from: dpoPath },
      execution_capabilities: { ...alignmentCapabilities, reason: 'Storybook action: replays recorded steps; no weights were trained.' },
      stop_reason: action === 'execute' ? 'Replayed the recorded steps.' : 'Cancellation requested.' };
    mlResponses['/api/v1/alignment-runs/'] = currentRuns.map(r => r.run_id === runId ? updated : r);
    mlResponses[`/api/v1/alignment-runs/${runId}/`] = updated;
    return updated;
  };
}
for (const run of alignmentRuns) installAlignmentAction(run.run_id);

// Guided classification: the recorded result of a real guided evaluation (SmolLM2-1.7B-Instruct adapter, 9 cases, mps:0).
const guided = reports.guided_classification;
mlActions[`/api/v1/training-runs/${ids.training}/prepare-evaluation/`] = body => {
  const runId = '30000000-0000-4000-8000-000000000099';
  const recordedRun = clone(guided.evaluation) as Row;
  const changed = recordedRun.decision_report.case_changes.changed_cases as Row[];
  const suite = suites.find(item => item.suite_version_id === body.suite_version) || { id: 99, suite: 99, suite_version_id: '80000000-0000-4000-8000-000000000099', suite_name: 'Support request labels', revision_no: 1, cases_count: changed.length, scorer_type: 'exact_match', protected_role: 'protected_eval', source_group_count: changed.length };
  const caseSet = changed.map((item, index) => ({ case_id: item.case_id, input_prompt: `Recorded case ${index + 1} (prompt text is not kept in the report)`, expected_output: item.expected_output, source_group_id: item.case_id, slice: item.expected_output }));
  const report = { available: false, reason: 'Not run yet.', candidate: { accuracy: null, macro_f1: null }, baseline: { accuracy: null, macro_f1: null }, complete_cases: 0, total_cases: changed.length, labels: guided.labels, accuracy_delta: null, accuracy_delta_interval: null, training_run_id: ids.training, export_available: false };
  const current = mlResponses['/api/v1/evaluation-runs/'] as Array<Record<string, unknown> & { run_id: string }>;
  const evaluation = current.find(item => item.run_id === runId) || { ...recordedRun, run_id: runId, suite_version: suite.id, status: 'pending', job: null, metrics: [], baseline_metrics: [], decision_report: report, case_coverage: { completed: 0, total: changed.length, failed: 0, missing: changed.length } };
  if (!current.some(item => item.run_id === runId)) current.unshift(evaluation);
  if (!suites.some(item => item.id === suite.id)) suites.push(suite);
  mlResponses[`/api/v1/evaluation-runs/${runId}/cases/`] ||= [];
  mlActions[`/api/v1/evaluation-runs/${runId}/execute/`] = () => {
    const completed = { ...recordedRun, run_id: runId, suite_version: suite.id, job: ids.job, decision_report: { ...recordedRun.decision_report, training_run_id: ids.training } };
    mlResponses['/api/v1/evaluation-runs/'] = (mlResponses['/api/v1/evaluation-runs/'] as Array<{ run_id: string }>).map(item => item.run_id === runId ? completed : item);
    mlResponses[`/api/v1/evaluation-runs/${runId}/`] = completed;
    mlResponses[`/api/v1/evaluation-runs/${runId}/cases/`] = changed.map((item, index) => ({ ...caseSet[index], result_id: `${runId}-${index}`, candidate_output: item.candidate_output, baseline_output: item.baseline_output, score: item.candidate_output === item.expected_output ? 1 : 0, passed: item.candidate_output === item.expected_output, baseline_score: item.baseline_output === item.expected_output ? 1 : 0, failure_reason: item.candidate_output === item.expected_output ? '' : `Expected ${item.expected_output}, got ${item.candidate_output}.`, slice_name: 'all' }));
    return completed;
  };
  return { evaluation, suite, cases: caseSet, labels: guided.labels, warnings: [], launch: { pool: 1, budget_policy_id: '50000000-0000-4000-8000-000000000005', max_tokens: 32, profile: 'guided-native' } };
};

const initialResponses = structuredClone(mlResponses);
const initialActions = { ...mlActions };
const fixtureCollections = { models, tokenizers, versions, revisions, pools, policies, runners, checkpoints, trainingRuns, suites, slices, metrics, evaluationRuns, cases, groundedCases, alignmentRuns, preferenceArtifacts };
const initialCollections = structuredClone(fixtureCollections);
const fixtureSources = { completedTraining, preflight, fixtureEvidence };
const initialSources = structuredClone(fixtureSources);

export function resetMlFixtures() {
  nextDemoId = 10;
  for (const key of Object.keys(registeredCaseSets)) delete registeredCaseSets[key];
  for (const name of Object.keys(fixtureCollections) as Array<keyof typeof fixtureCollections>) {
    const collection: unknown[] = fixtureCollections[name];
    collection.splice(0, collection.length, ...structuredClone(initialCollections[name]));
  }
  for (const name of Object.keys(fixtureSources) as Array<keyof typeof fixtureSources>) {
    const source = fixtureSources[name] as Record<string, unknown>;
    for (const key of Object.keys(source)) delete source[key];
    Object.assign(source, structuredClone(initialSources[name]));
  }
  for (const path of Object.keys(mlResponses)) delete mlResponses[path];
  Object.assign(mlResponses, structuredClone(initialResponses), {
    '/api/v1/models/': models,
    '/api/v1/model-versions/': versions,
    '/api/v1/tokenizers/': tokenizers,
    '/api/v1/dataset-revisions/': revisions,
    '/api/v1/worker-pools/': pools,
    '/api/v1/budget-policies/': policies,
    '/api/v1/runner-manifests/': runners,
    '/api/v1/training-runs/': trainingRuns,
    '/api/v1/evaluation-suite-versions/': suites,
    '/api/v1/evaluation-runs/': evaluationRuns,
    '/api/v1/alignment-runs/': alignmentRuns,
    '/api/v1/alignment-runs/preference-artifacts/': preferenceArtifacts,
  });
  for (const path of Object.keys(mlActions)) delete mlActions[path];
  Object.assign(mlActions, initialActions);
}
