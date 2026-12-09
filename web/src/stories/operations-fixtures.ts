// Operations records captured from a real install by scripts/capture_story_fixtures.py: jobs, attempts,
// workers, budgets, usage, audit, a draft release and its SBOM. Actions here only change Storybook state.
import { recorded } from './recorded-data.ts';
const journey = recorded.journey as Record<string, any>;
const summary = recorded.journey_summary as Record<string, any>;
const recordedList = (path: string): Record<string, any>[] => structuredClone(journey[path].results);
const trainingJobId = journey[`/api/v1/training-runs/${summary.training_run_id}/`].job;
const previewEvidence = {
  level: 'simulation',
  source: 'Storybook action; nothing runs in this preview.',
  production_qualified: false,
  hardware_qualified: false,
  documentation: '/docs/engineering/capability-evidence.md',
};
const updated = String(recordedList('/api/v1/jobs/')[0]?.updated_at || new Date().toISOString());

// List values stay as arrays; the Storybook API adapter supplies the pagination envelope.
export const operationsResponses: Record<string, unknown> = {
  '/api/v1/workers/setup/': { can_administer: false, profiles: [] },
  '/api/v1/budget-policies/permissions/': { can_administer: false, scope: 'tenant' },
  '/api/v1/jobs/': [
    {
      job_id: '40000000-0000-4000-8000-000000000007', name: 'SmolLM2-135M adapter · MLX', pool: 1,
      status: 'running', desired_action: 'run', priority: 90, attempt_count: 1, max_attempts: 3,
      requirements: { slots: 1, accelerator: 'mlx:0' },
      payload: { type: 'training', training_run_id: '30000000-0000-4000-8000-000000000004', execution_evidence: { ...previewEvidence, level: 'integrated_execution', source: 'Steps 1–100 of the recorded 320-step MLX run (task16-mlx-2026-11-15), shown as still running.' } },
      depends_on: [], created_at: '2026-11-15T17:05:00Z', updated_at: '2026-11-15T17:05:04Z',
    },
    ...recordedList('/api/v1/jobs/').map(job => job.job_id === trainingJobId ? { ...job, job_id: '40000000-0000-4000-8000-000000000001', name: 'Library helper · CPU fine-tune' } : { ...job, name: 'Library helper · cancelled launch' }),
  ],
  '/api/v1/job-attempts/': [
    {
      attempt_id: '41000000-0000-4000-8000-000000000007', job_id: '40000000-0000-4000-8000-000000000007',
      worker_id: 1, status: 'running', progress: 100 / 320, error: '', started_at: '2026-11-15T17:05:00Z',
      completed_at: null, lease_expires_at: null, result_envelope: null,
    },
    ...recordedList('/api/v1/job-attempts/').map(attempt => attempt.job_id === trainingJobId ? { ...attempt, job_id: '40000000-0000-4000-8000-000000000001' } : attempt),
  ],
  '/api/v1/budget-policies/': recordedList('/api/v1/budget-policies/').map(policy => ({ ...policy, policy_id: '50000000-0000-4000-8000-000000000001' })),
  '/api/v1/worker-pools/': recordedList('/api/v1/worker-pools/'),
  '/api/v1/worker-inventory/queue-diagnosis/': { rows: [] },
  '/api/v1/worker-inventory/': recordedList('/api/v1/worker-inventory/'),
  '/api/v1/runner-manifests/': recordedList('/api/v1/runner-manifests/'),
  '/api/v1/usage-events/': recordedList('/api/v1/usage-events/'),
  '/api/v1/budget-reservations/': recordedList('/api/v1/budget-reservations/'),
  '/api/v1/usage-events/summary/': structuredClone(journey['/api/v1/usage-events/summary/']),
  '/api/v1/audit/': recordedList('/api/v1/audit/'),
  '/api/v1/release-versions/': recordedList('/api/v1/release-versions/').map(version => ({ ...version, release_version_id: '60000000-0000-4000-8000-000000000001' })),
  '/api/v1/serving-endpoints/': recordedList('/api/v1/serving-endpoints/').map(endpoint => ({ ...endpoint, endpoint_id: '61000000-0000-4000-8000-000000000001', project: 1 })),
};

// The SBOM the release API generated for the draft release of the trained CPU model.
{
  const versionId = '60000000-0000-4000-8000-000000000001';
  const sbomPath = Object.keys(journey).find(path => /^\/api\/v1\/release-versions\/[^/]+\/sbom\/$/.test(path))!;
  const version = (operationsResponses['/api/v1/release-versions/'] as Record<string, any>[])[0];
  operationsResponses[`/api/v1/release-versions/${versionId}/sbom/`] = structuredClone(journey[sbomPath]);
  operationsResponses[`/api/v1/release-versions/${versionId}/export-bundle/`] = {
    release_version_id: versionId, revision_no: version.revision_no, status: version.status, execution_evidence: version.execution_evidence,
    model_card: version.model_card, independent_loading_evidence: { load_tested: false, runtime_format: null, verified_at: null, reason: 'The draft release has not been load-tested by an independent runtime.' },
  };
}

export const operationsActions: Record<string, (body: Record<string, unknown>) => unknown> = {
  '/api/v1/jobs/': body => {
    const jobs = operationsResponses['/api/v1/jobs/'] as Record<string, unknown>[];
    const job = {
      job_id: crypto.randomUUID(), name: String(body.name || 'New job'), pool: Number(body.pool || 1),
      status: 'queued', desired_action: 'run', priority: Number(body.priority ?? 50), attempt_count: 0, max_attempts: 2,
      requirements: body.requirements || { slots: 1 }, payload: body.payload || {}, depends_on: [], created_at: updated, updated_at: updated,
    };
    jobs.unshift(job);
    refreshJobProjection(job);
    operationsActions[`/api/v1/jobs/${job.job_id}/cancel/`] = () => cancelJobFixture(job.job_id);
    return job;
  },
  '/api/v1/serving-endpoints/': body => {
    const endpoints = operationsResponses['/api/v1/serving-endpoints/'] as Record<string, unknown>[];
    const endpoint = { endpoint_id: crypto.randomUUID(), project: 1, endpoint_key: String(body.endpoint_key || 'new-endpoint'), name: String(body.name || body.endpoint_key || 'New endpoint'), active_deployment: null, created_at: updated, updated_at: updated };
    endpoints.push(endpoint);
    return endpoint;
  },
};

for (const revision of [1, 2, 3]) {
  const versionId = `60000000-0000-4000-8000-${String(revision).padStart(12, '0')}`;
  const path = `/api/v1/release-versions/${versionId}/sbom/`;
  operationsActions[path] = () => ({
    ...(operationsResponses[path] as Record<string, unknown>),
    sbom_artifact: { artifact_id: `64000000-0000-4000-8000-${String(revision).padStart(12, '0')}`, sha256: '3'.repeat(64),
      download_endpoint: `/api/v1/artifacts/64000000-0000-4000-8000-${String(revision).padStart(12, '0')}/download/` },
  });
}

function cancelJobFixture(jobId: string) {
  const rows = operationsResponses['/api/v1/jobs/'] as Record<string, unknown>[];
  const current = rows.find(row => row.job_id === jobId);
  if (!current) throw new Error('Job not found in this preview.');
  if (['succeeded', 'failed', 'cancelled'].includes(String(current.status))) return current;
  const response = { ...current, desired_action: 'cancel', status: current.status === 'queued' ? 'cancelled' : current.status, updated_at: updated };
  rows[rows.indexOf(current)] = response;
  refreshJobProjection(response);
  return response;
}

// Match the read-only job projection; attempts carry progress while the job summary keeps it unknown.
function refreshJobProjection(job: Record<string, unknown>) {
  const payload = job.payload as Record<string, unknown>;
  const pools = operationsResponses['/api/v1/worker-pools/'] as Record<string, unknown>[];
  const pool = pools.find(row => row.id === job.pool);
  const workers = operationsResponses['/api/v1/worker-inventory/'] as Record<string, unknown>[];
  const attempts = (operationsResponses['/api/v1/job-attempts/'] as Record<string, unknown>[]).filter(row => row.job_id === job.job_id);
  const activeAttempt = attempts.find(row => row.status === 'running');
  const worker = workers.find(row => row.id === activeAttempt?.worker_id);
  const active = ['queued', 'running'].includes(String(job.status));
  const requested = job.desired_action === 'cancel' && job.status !== 'cancelled';
  const acknowledged = job.status === 'cancelled';
  operationsResponses[`/api/v1/jobs/${job.job_id}/`] = job;
  operationsResponses[`/api/v1/run-details/job/${job.job_id}/`] = {
    kind: 'job', id: job.job_id, name: job.name, project: null, execution_mode: 'worker',
    observed: { state: job.status, job_state: job.status, current_step: null, total_steps: null, progress: null, latest_loss: null, attempts: `${job.attempt_count}/${job.max_attempts || 3}`, created_at: job.created_at, started_at: null, completed_at: null, updated_at: job.updated_at },
    desired: { action: job.desired_action, acknowledged, note: 'Desired action is recorded separately from observed state. Storybook does not execute a worker.' },
    ownership: job.status === 'running' ? {
      state: worker ? 'held' : 'unknown', worker: worker?.name || null, worker_status: worker?.status || null,
      lease_expires_at: activeAttempt?.lease_expires_at || null,
      reason: worker ? 'Claim and lease replayed from a recorded run; no worker is running in Storybook.' : 'Running state without a recorded worker claim.',
    } : { state: 'released', worker: null, worker_status: null, lease_expires_at: null, reason: `The job is '${job.status}' and has no worker claim.` },
    inputs: { payload, requirements: job.requirements, priority: job.priority, pool: pool?.name || null, pool_status: pool?.status || null, depends_on: job.depends_on, training_run: payload.training_run_id || null },
    metrics: { total: 0, truncated: false, rows: [], latest_loss: null }, checkpoints: null,
    usage: { reservations: [], events: [], events_truncated: false },
    links: { job: job.job_id, training_run: payload.training_run_id || null, evaluation_runs: [], dataset_revision: null, model_version: null },
    evidence: previewEvidence,
    actions: {
      cancel: { available: active && !requested, requested, acknowledged, endpoint: `/api/v1/jobs/${job.job_id}/cancel/`, blocked_by: requested ? ['Cancellation is already requested; no worker acknowledgement is inferred.'] : active ? [] : [`The job is '${job.status}' and no longer accepts cancellation.`] },
      resume: { available: false, permission: { role: 'engineer', required: 'engineer', satisfied: true }, blocked_by: ['This read-only projection exposes no re-queue action. Resubmit through the jobs API when appropriate.'], operator_path: 'Job attempts are append-only; re-queuing does not remove failed attempts.', preserves_history: 'Prior job attempts remain immutable.' },
    },
    generated_at: updated,
  };
  operationsResponses[`/api/v1/run-details/job/${job.job_id}/attempts/`] = attempts.map(attempt => {
    const recordedWorker = workers.find(row => row.id === attempt.worker_id);
    return { attempt_id: attempt.attempt_id, job_id: attempt.job_id, worker: recordedWorker?.name || null, worker_status: recordedWorker?.status || null, status: attempt.status, progress: attempt.progress, error: attempt.error, lease_expires_at: attempt.lease_expires_at, started_at: attempt.started_at, completed_at: attempt.completed_at, has_result: !!attempt.result_envelope };
  });
}

for (const job of operationsResponses['/api/v1/jobs/'] as Record<string, unknown>[]) {
  refreshJobProjection(job);
  operationsActions[`/api/v1/jobs/${job.job_id}/cancel/`] = () => cancelJobFixture(String(job.job_id));
}

const initialResponses = structuredClone(operationsResponses);
const initialActionPaths = new Set(Object.keys(operationsActions));

// The story's beforeEach resets mutations made by create/cancel interactions.
export function resetOperationsFixtures() {
  for (const path of Object.keys(operationsResponses)) delete operationsResponses[path];
  Object.assign(operationsResponses, structuredClone(initialResponses));
  for (const path of Object.keys(operationsActions)) {
    if (!initialActionPaths.has(path)) delete operationsActions[path];
  }
}
