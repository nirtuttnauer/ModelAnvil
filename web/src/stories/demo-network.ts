import { delay, http, HttpResponse } from 'msw';
import { dataActions, dataResponses } from './data-fixtures';
import { mlActions, mlResponses } from './ml-fixtures';
import { operationsActions, operationsResponses } from './operations-fixtures';
import { workspaceActions, workspaceResponses } from './workspace-fixtures';
import { platformActions, platformResponses } from './platform-fixtures';
import { observabilityInference, observabilityLogs, observabilityTimeline } from './observability-fixtures';
import { recorded } from './recorded-data';

export const demoRequests: Array<{ path: string; method: string; status: number; body?: Record<string, unknown> }> = [];
export const resetDemoRequests = () => { demoRequests.length = 0; };
export type DemoState = 'populated' | 'empty' | 'loading' | 'error';
const scopePaths = new Set(['/api/v1/build/', '/api/v1/updates/', '/api/v1/health/', '/api/v1/accounts/access/', '/api/v1/accounts/preferences/', '/api/v1/tenants/', '/api/v1/projects/', '/api/v1/teams/', '/api/v1/activation/events/', '/api/v1/deployment-capabilities/']);
export function demoHandlers(state: DemoState = 'populated') {
  return [http.all('/api/v1/*', async ({ request }) => {
    const path = new URL(request.url).pathname;
    const respond = (value: unknown, status = 200, body?: Record<string, unknown>) => {
      demoRequests.push({ path, method: request.method, status, ...(body ? { body } : {}) });
      if (path.startsWith('/api/v1/annotation-tasks/') || /labeling-batches\/[^/]+\/tasks\//.test(path)) {
        if (new URL(request.url).searchParams.get('blind') === '1' || body?.blind_review === true) {
          const redact = (item: unknown): unknown => {
            if (Array.isArray(item)) return item.map(redact);
            if (!item || typeof item !== 'object') return item;
            const row = structuredClone(item) as Record<string, unknown>;
            if (row.content && typeof row.content === 'object') for (const key of ['draft_prediction', 'arena_vote', 'comparison_origin']) delete (row.content as Record<string, unknown>)[key];
            if (row.latest_review) row.latest_review = redact(row.latest_review);
            if (row.results) row.results = redact(row.results);
            if ('human_label' in row) { row.human_label = {}; row.original_prediction = {}; row.preference_choice = ''; }
            return row;
          };
          value = redact(value);
        }
      }
      return HttpResponse.json(value as never, { status });
    };
    const responses = { ...mlResponses, ...dataResponses, ...operationsResponses, ...workspaceResponses };
    const actions = { ...mlActions, ...dataActions, ...operationsActions, ...workspaceActions };
    if (!scopePaths.has(path)) {
      if (state === 'loading') await delay('infinite');
      if (state === 'error') return respond({ detail: 'Demo request failed. Try again.' }, 503);
    }
    if (request.method === 'POST' && path === '/api/v1/training-runs/advice/') {
      // Synthetic advice for the demo: the real endpoint plans the exact worker/model/dataset.
      return respond({
        model: { parameters: 135000000, layers: 30, hidden_size: 576, name: 'SmolLM2-135M', shape_source: 'config' },
        hardware: { backend: 'mps', memory_bytes: 34359738368, name: 'Apple M5 Pro', basis: 'api_host' },
        dataset: { examples: 300, mean_tokens: 69, p95_tokens: 87, max_tokens: 160 },
        goal: 'balanced', task: 'chat',
        plan: { method: 'lora', precision: 'bf16', lora: { r: 16, alpha: 32, dropout: 0.0, target_modules: ['q_proj', 'k_proj', 'v_proj', 'o_proj'] },
          learning_rate: 0.0002, scheduler: 'cosine', warmup_steps: 5, weight_decay: 0.01, epochs: 3, sequence_length: 256, packing: true,
          micro_batch_size: 2, gradient_accumulation_steps: 4, effective_batch_size: 8, gradient_checkpointing: false, optimizer: 'adamw',
          max_grad_norm: 1.0, steps: 120, devices: 1, strategy: 'single', chunked_loss: true },
        memory: { total_bytes: 2500000000, trainable_parameters: 8800000,
          parts: { weights: 540000000, gradients: 35000000, optimizer: 70000000, activations: 1800000000, overhead: 55000000 },
          fit: { usable_bytes: 34359738368, device_bytes: 34359738368, headroom_bytes: 31859738368, status: 'fits' } },
        minutes: [3, 6], reasons: { steps: 'Synthetic demo plan. Choose more steps for a longer run.' }, warnings: [],
        sweep: { learning_rate: [0.0001, 0.0002, 0.0005] },
        apply: { recipe_type: 'lora_adapter', total_steps: 120, learning_rate: 0.0002 },
      });
    }
    if (request.method === 'POST' && platformActions[path] !== undefined) return respond(platformActions[path]);
    if (request.method !== 'GET' && actions[path]) {
      const body = await request.json().catch(() => ({})) as Record<string, unknown>;
      return respond(actions[path](body), 200, body);
    }
    const speechOutput = path.match(/^\/api\/v1\/audio\/jobs\/[^/]+\/audio\/$/);
    if (request.method === 'GET' && speechOutput) {
      demoRequests.push({ path, method: request.method, status: 200 });
      return new HttpResponse(syntheticWav(), { status: 200, headers: { 'Content-Type': 'audio/wav' } });
    }
    const exportRun = path.match(/^\/api\/v1\/training-runs\/([^/]+)\/download\/$/);
    if (request.method === 'GET' && exportRun) {
      const exported = mlResponses[`/api/v1/training-runs/${exportRun[1]}/export/`] as { bundle: unknown } | undefined;
      const format = new URL(request.url).searchParams.get('export_format');
      return exported && format === 'json' ? respond(exported.bundle) : respond({ detail: 'This demo supports JSON fixture exports only.' }, 400);
    }
    const inspectedRevision = path.match(/^\/api\/v1\/dataset-revisions\/([^/]+)\/inspect\/$/);
    if (request.method === 'GET' && inspectedRevision) {
      const revisions = responses['/api/v1/dataset-revisions/'] as { revision_id?: string; row_count?: number }[];
      const revision = revisions?.find(row => row.revision_id === inspectedRevision[1]);
      return revision ? respond({ rows: [], total: revision.row_count || 0, next_cursor: null, recipe: {} }) : respond({ detail: 'Synthetic revision unavailable.' }, 404);
    }
    const decisionGate = path.match(/^\/api\/v1\/evaluation-runs\/([^/]+)\/decision-report\/$/);
    if (request.method === 'GET' && decisionGate) {
      const run = (responses['/api/v1/evaluation-runs/'] as { run_id: string; status: string; baseline_metrics?: unknown[]; case_coverage?: { completed: number } }[])?.find(item => item.run_id === decisionGate[1]);
      // Every recorded comparison here is small, so the honest answer is the one the server gives: too few cases.
      const compared = run?.status === 'completed' && !!run.baseline_metrics?.length, cases = compared ? run.case_coverage?.completed ?? 0 : 0;
      return respond({ eligible: false, decisive: false, outcome: compared && cases < 30 ? 'too_few_cases' : null, recommended_outcome: 'undecided', sample_count: cases, candidate_accuracy: null, baseline_accuracy: null, minimum_decisive_cases: 30, production_qualified: false, slices: [],
        gate: { passed: false, reason: compared ? `${cases} cases cannot be called a win or a loss; at least 30 are needed.` : 'Synthetic demo: no decision gate was evaluated.' } });
    }
    const retrievalEvidence = path.match(/^\/api\/v1\/index-versions\/[^/]+\/(judgment-pool|traces|comparisons|projection)\/$/);
    if (request.method === 'GET' && retrievalEvidence) {
      return respond(retrievalEvidence[1] === 'projection'
        ? { available: false, reason: 'Synthetic preview: no measured embedding projection has been supplied.' }
        : { results: [], total: 0, next_offset: null, limit: 50 });
    }
    if (request.method === 'GET' && path === '/api/v1/observability/logs/') return respond(state === 'empty' ? { ...observabilityLogs(), results: [], latest_seq: 0 } : observabilityLogs());
    if (request.method === 'GET' && path === '/api/v1/observability/inference/') return respond(observabilityInference(new URL(request.url).searchParams.get('window') || '24h'));
    if (request.method === 'GET' && path === '/api/v1/observability/timeline/') return respond(observabilityTimeline(new URL(request.url).searchParams.get('window') || '24h'));
    if (request.method === 'GET' && path === '/api/v1/context-experiments/') return respond({ results: [], next: null, count: 0 });
    if (request.method === 'GET' && path === '/api/v1/chat-comparisons/leaderboard/') return respond(state === 'empty' ? { models: [], votes: 0, method: { rating: 'elo', start: 1000, k: 32, provisional_below: 10 } } : {
      // The one recorded blind vote: SmolLM2-135M on CPU against the same weights on mps:0, judged a tie.
      votes: 1, method: { rating: 'elo', start: 1000, k: 32, provisional_below: 10 },
      models: (recorded.reports.arena as { responses: { device: string }[] }).responses.map((side, index, sides) => ({
        rank: index + 1, model: `smollm2-135m-${side.device.replace(':', '')}`, name: `SmolLM2-135M · ${side.device}`, rating: 1000, battles: 1, wins: 0, losses: 0, ties: 1, neither: 0, win_rate: 0.5, provisional: true,
        head_to_head: sides.filter(other => other !== side).map(other => ({ model: `smollm2-135m-${other.device.replace(':', '')}`, name: `SmolLM2-135M · ${other.device}`, battles: 1, score: 0.5 })),
      })) });
    if (request.method === 'GET' && path === '/api/v1/captured-exchanges/settings/') return respond({ enabled: false, model_ids: [], counts: { new: 0, kept: 0, dismissed: 0 }, limit: 2000 });
    if (request.method === 'GET' && path === '/api/v1/captured-exchanges/') return respond({ results: [], count: 0 });
    // A new project's failure inbox: nothing reported yet.
    if (request.method === 'GET' && path === '/api/v1/failures/summary/') return respond({ counts: { new: 0, trained: 0, tested: 0, dismissed: 0 }, reasons: {}, deployments: [], last_7_days: 0, limit: 2000 });
    if (request.method === 'GET' && path === '/api/v1/failures/') return respond({ results: [] });
    // Notices on the computer itself are offered only by the desktop app.
    if (request.method === 'GET' && path === '/api/v1/build-notices/') return respond({ available: false, enabled: false });
    if (request.method === 'GET' && path === '/api/v1/deployments/') return respond({ results: [] });
    // The web app answers like a server install: desktop workers exist only in the desktop app.
    if (request.method === 'GET' && path === '/api/v1/desktop/workers/') return respond({ detail: 'Not found.' }, 404);
    if (request.method === 'GET' && platformResponses[path] !== undefined) return respond(platformResponses[path]);
    let value = request.method === 'GET' ? responses[path] : undefined;
    if (value === undefined) {
      console.error(`Unmocked demo request: ${request.method} ${path}`);
      return respond({ detail: `No demo fixture for ${path}` }, 501);
    }
    if (state === 'empty' && !scopePaths.has(path)) {
      if (Array.isArray(value)) value = [];
      else if (path === '/api/v1/dataset-bank/sources/') value = { sources: [] };
    }
    return respond(Array.isArray(value) && !['/api/v1/recipes/', '/api/v1/recipes/runs/', '/api/v1/specialists/jobs/', '/api/v1/audio/jobs/', '/api/v1/tools/jobs/', '/api/v1/tools/approval-rules/'].includes(path) ? { results: value, count: value.length, next: null, previous: null } : value as never);
  })];
}

/** A quarter second of silent 16 kHz mono PCM16 WAV so the audio demo can play a verified output without a speech model. */
function syntheticWav(): ArrayBuffer {
  const sampleRate = 16000, samples = 4000, dataBytes = samples * 2;
  const buffer = new ArrayBuffer(44 + dataBytes), view = new DataView(buffer);
  const text = (offset: number, value: string) => { for (let index = 0; index < value.length; index += 1) view.setUint8(offset + index, value.charCodeAt(index)); };
  text(0, 'RIFF'); view.setUint32(4, 36 + dataBytes, true); text(8, 'WAVE');
  text(12, 'fmt '); view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true); view.setUint32(24, sampleRate, true); view.setUint32(28, sampleRate * 2, true); view.setUint16(32, 2, true); view.setUint16(34, 16, true);
  text(36, 'data'); view.setUint32(40, dataBytes, true);
  return buffer;
}
