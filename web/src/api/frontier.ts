/** From-scratch model creation on the Training page: sizing, plans, capacity and custom runners. */
import { apiRequest } from './client.ts';

export interface FrontierModelSpec {
  name: string; layers: number; hidden: number; heads: number; kv_heads: number; head_dim: number;
  intermediate: number; vocab: number; context: number; experts: number; active_experts: number;
  expert_intermediate: number; shared_intermediate: number; tied: boolean; gated: boolean; attention_bias: boolean;
}

export interface FrontierBreakdown { total: number; active: number; [key: string]: number }

export interface FrontierTier {
  tier: string; label: string; description: string; target_tokens: number; sequence_length: number;
  spec: FrontierModelSpec; breakdown: FrontierBreakdown; flops_per_token: number; kv_cache_bytes_per_token: number;
}

export interface FrontierAccelerator {
  id: string; name: string; vendor: string; memory_gib: number; bf16_tflops: number; fp8_tflops: number | null;
  hbm_bandwidth_gbps: number; interconnect: string; interconnect_gbps: number; power_watts: number;
  reference_usd_per_gpu_hour: number;
}

export interface FrontierRuntime {
  id: string; name: string; provider: string; kind: string; manifest: string; multi_node: boolean;
  max_gpus_per_node: number; default_gpus_per_node: number; gpu_classes: string[]; can_train: boolean;
  pilot_only: boolean; status: string; note: string;
}

export interface FrontierFlavor {
  id: string; label: string; description: string; runtime: string; accelerator: string; nodes: number;
  gpus_per_node: number; tier: string; training: Record<string, unknown>; secret_env: string[];
  secrets_ready: Record<string, boolean>; flavor_file: string;
}

export interface FrontierStage {
  id: string; name: string; state: 'implemented' | 'partial' | 'not_built'; blocks_execution: boolean; note: string;
}

export interface FrontierReadiness {
  schema_version: string; frontier_execution_ready: boolean; blocking_gaps: string[]; stages: FrontierStage[]; note: string;
}

export interface MediaPreset {
  id: string; family: 'image' | 'video' | 'music'; label: string; description: string;
  target_samples: number; unit: string; breakdown: FrontierBreakdown; sequence_tokens: number;
  flops_per_sample: number; inference_flops_per_sample: number; unit_note: string;
}

export interface FrontierCatalog {
  schema_version: string; as_of: string; pricing_note: string; accelerators: FrontierAccelerator[];
  runtimes: FrontierRuntime[]; custom_runner_kinds: string[]; runner_placeholders: string[];
  readiness: FrontierReadiness; tiers: FrontierTier[]; flavors: FrontierFlavor[]; flavors_error: string | null;
  sizing: { min_parameters: number; max_parameters: number; kinds: string[] };
  media?: { families: string[]; presets: MediaPreset[] };
}

export interface FrontierSizedModel {
  schema_version: string; kind: string; target_parameters: number; actual_parameters: number;
  active_parameters: number; relative_error: number; spec: FrontierModelSpec; breakdown: FrontierBreakdown;
  digest: string; recommended_tokens: number; sequence_length: number; patterns: string[]; notes: string[];
}

export interface FrontierPlan {
  schema_version: string;
  execution: { status: string; frontier_execution_ready: boolean; blocking_gaps: string[] };
  model: { name: string; spec: FrontierModelSpec | Record<string, unknown>; breakdown: FrontierBreakdown; digest: string; family?: string };
  media?: { family: string; unit: string; unit_seconds: number | null; samples: number; sequence_tokens: number; objective: string };
  training: Record<string, unknown>;
  cluster: {
    accelerator: FrontierAccelerator; runtime: FrontierRuntime; nodes: number; gpus_per_node: number;
    world_size: number; total_gpus: number; hourly_rate_per_gpu: number;
  };
  parallel: { tensor: number; pipeline: number; expert: number; context: number; data: number; candidates_checked?: number; candidates_fitting?: number } | null;
  memory: {
    total_bytes: number; usable_bytes: number; utilization: number; fits: boolean;
    weights_bytes: number; gradients_bytes: number; optimizer_bytes: number; activations_bytes: number;
  } | null;
  compute: {
    parameters_total: number; parameters_active: number; tokens: number; tokens_processed: number; steps: number;
    total_flops: number; wall_seconds: number; wall_hours: number; wall_days: number; gpu_hours: number;
    cost_usd: number; mfu: number; tokens_per_second: number; hourly_rate_per_gpu: number;
  } | null;
  data: { tokenized_gib: number; raw_text_gb_estimate: number; repeat: number; shards_1gib: number; required_read_gbps: number } | null;
  checkpoints: { every_steps: number; count: number; gib_per_checkpoint: number; storage_gib: number; overhead_fraction: number } | null;
  feasible: boolean; warnings: string[]; advice: string[];
}

export interface FrontierBundle {
  schema_version: string; job_name: string; runtime: string;
  execution: { status: string; executable: boolean; reason: string };
  scratch?: { entrypoint: string | null; reasons: string[] };
  files: Record<string, string>; notes: string[];
}

export interface FrontierPlanPreview { plan: FrontierPlan; bundle?: FrontierBundle }

export interface FrontierPlanSummary {
  plan_id: string; name: string; feasible: boolean; model_name: string; accelerator: string; runtime: string; created_at: string;
}

export interface FrontierSavedPlan extends FrontierPlanSummary {
  plan_digest: string; created_by: string; request: Record<string, unknown>; plan: FrontierPlan;
}

export interface FrontierCapacitySuggestion {
  kind: 'dense' | 'moe'; target_parameters: number; actual_parameters: number; active_parameters: number;
  limited_by: 'memory' | 'wall_time' | 'cost' | 'ceiling' | string;
  model: { name: string; spec: FrontierModelSpec; breakdown: FrontierBreakdown };
  summary: {
    parallel: { tensor: number; pipeline: number; expert: number; context: number; data: number };
    memory: { total_bytes: number; usable_bytes: number; utilization: number; fits: boolean };
    compute: { parameters_total: number; parameters_active: number; tokens: number; steps: number; wall_days: number; wall_hours: number; gpu_hours: number; cost_usd: number; mfu: number; tokens_per_second: number };
    checkpoints: { every_steps: number; count: number; gib_per_checkpoint: number; storage_gib: number; overhead_fraction: number };
  };
}

export interface FrontierCapacityRow {
  index: number; label: string; runtime: string; accelerator: string; nodes: number; gpus_per_node: number;
  world_size: number; hourly_rate_per_gpu: number;
  largest_dense: FrontierCapacitySuggestion | null; largest_moe: FrontierCapacitySuggestion | null;
  memory_only_max_dense: FrontierCapacitySuggestion | null;
  limited_by: { dense: string; moe: string };
}

export interface FrontierCapacity {
  schema_version: string; constraints: Record<string, unknown>; clusters: FrontierCapacityRow[];
  recommendation: (FrontierCapacitySuggestion & { cluster_index: number; cluster_label: string }) | null;
  execution: { status: string; frontier_execution_ready: boolean; blocking_gaps: string[] }; notes: string[];
}

export interface CustomRunner {
  runner_id: string; name: string; kind: string; command_template: string; environment: Record<string, string>;
  secret_env: string[]; notes: string; created_by: string; created_at: string;
}

export interface PlanRequest {
  name?: string; flavor?: string; model: string | Record<string, unknown>;
  training?: Record<string, unknown>; cluster?: Record<string, unknown>;
  runner_id?: string; include_bundle?: boolean; job_name?: string;
}

function listOf<T>(value: T[] | { results: T[] }): T[] {
  return Array.isArray(value) ? value : value.results;
}

export function loadFrontierCatalog(token: string, signal?: AbortSignal) {
  return apiRequest<FrontierCatalog>('/api/v1/training-runs/frontier-catalog/', token, { signal });
}

export function sizeFrontierModel(token: string, input: Record<string, unknown>) {
  return apiRequest<FrontierSizedModel>('/api/v1/training-runs/frontier-size-model/', token, { method: 'POST', body: JSON.stringify(input) });
}

export type PlanPayload = PlanRequest | Record<string, unknown>;

export function previewFrontierPlan(token: string, request: PlanPayload) {
  return apiRequest<FrontierPlanPreview>('/api/v1/training-runs/frontier-plan/', token, { method: 'POST', body: JSON.stringify(request) });
}

export function getFrontierCapacity(token: string, request: Record<string, unknown>) {
  return apiRequest<FrontierCapacity>('/api/v1/training-runs/frontier-capacity/', token, { method: 'POST', body: JSON.stringify(request) });
}

export async function loadFrontierPlans(token: string) {
  const value = await apiRequest<{ results: FrontierPlanSummary[] }>('/api/v1/training-runs/frontier-plans/', token);
  return value.results;
}

export function saveFrontierPlan(token: string, request: PlanPayload) {
  return apiRequest<FrontierSavedPlan>('/api/v1/training-runs/frontier-plans/', token, { method: 'POST', body: JSON.stringify(request) });
}

export function loadFrontierPlan(token: string, planId: string) {
  return apiRequest<FrontierSavedPlan>(`/api/v1/training-runs/frontier-plans/${planId}/`, token);
}

export function deleteFrontierPlan(token: string, planId: string) {
  return apiRequest<void>(`/api/v1/training-runs/frontier-plans/${planId}/`, token, { method: 'DELETE' });
}

export function loadFrontierBundle(token: string, planId: string, jobName: string) {
  return apiRequest<FrontierBundle>(`/api/v1/training-runs/frontier-plans/${planId}/bundle/?job_name=${encodeURIComponent(jobName)}`, token);
}

export async function loadCustomRunners(token: string, signal?: AbortSignal) {
  return listOf(await apiRequest<CustomRunner[] | { results: CustomRunner[] }>('/api/v1/custom-runners/', token, { signal }));
}

export function saveCustomRunner(token: string, input: { name: string; kind: string; command_template: string; environment?: Record<string, string>; secret_env?: string[]; notes?: string }) {
  return apiRequest<CustomRunner>('/api/v1/custom-runners/', token, { method: 'POST', body: JSON.stringify(input) });
}

export function deleteCustomRunner(token: string, runnerId: string) {
  return apiRequest<void>(`/api/v1/custom-runners/${runnerId}/`, token, { method: 'DELETE' });
}

/** "135M", "7B", "1.5T" or a plain number of parameters. */
export function parseParameterTarget(text: string): number | null {
  const clean = text.trim().replace(/[,_\s]/g, '');
  const match = /^(\d+(?:\.\d+)?)([kKmMbBtT])?$/.exec(clean);
  if (!match) return null;
  const scale: Record<string, number> = { k: 1e3, m: 1e6, b: 1e9, t: 1e12 };
  const value = Number(match[1]) * (match[2] ? scale[match[2].toLowerCase()] : 1);
  return Number.isFinite(value) ? Math.round(value) : null;
}

/** Show the runnable recipe first when this exact layout supports it. */
export function bundleFileOrder(files: Record<string, string>): string[] {
  const preferred = ['pretrain.sh', 'README.md', 'frontier-plan.json', 'slurm.sbatch', 'k8s-jobset.yaml', 'custom-runner.sh', 'runpod-pod.json', 'colab.ipynb', 'torchrun.sh', 'model-config.json', 'render-blueprint.yaml'];
  const keys = Object.keys(files);
  return [...preferred.filter(key => keys.includes(key)), ...keys.filter(key => !preferred.includes(key)).sort()];
}

export function downloadText(filename: string, text: string): void {
  const url = URL.createObjectURL(new Blob([text], { type: 'text/plain;charset=utf-8' }));
  const link = document.createElement('a');
  link.href = url; link.download = filename; document.body.appendChild(link); link.click(); link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
