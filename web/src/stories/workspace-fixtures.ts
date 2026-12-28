// Workspace fixtures recorded from a real install and from measured runs (scripts/capture_story_fixtures.py).
import { recorded } from './recorded-data.ts';
import { recordedPassport } from './passport-fixture.ts';
const catalogs = recorded.catalog as Record<string, any>;
const journey = recorded.journey as Record<string, any>;
const reports = recorded.reports as Record<string, any>;
const summary = recorded.journey_summary as Record<string, any>;
const pins = reports.pins;
const toolTrace = reports.tool_trace;
const trainingId = '30000000-0000-4000-8000-000000000001';
const recipeId = 'a0000000-0000-4000-8000-000000000001';
const speechJobId = 'b0000000-0000-4000-8000-000000000001';
const speechQueuedId = 'b0000000-0000-4000-8000-000000000002';
const toolRunId = 'b1000000-0000-4000-8000-000000000001';
const waitingToolRunId = 'b1000000-0000-4000-8000-000000000002';
const waitingToolRun = { request_id: waitingToolRunId, job_id: '40000000-0000-4000-8000-000000000044', status: 'running', desired_action: 'run', attempt_count: 1, approval: 'ask', can_approve: true,
  awaiting_approval: { id: 'call_0_0', name: 'add', arguments: { a: 17, b: 25 }, kind: 'mcp', target: 'bounded-math' },
  trace: [{ kind: 'model', turn: 0 }, { kind: 'approval_requested', id: 'call_0_0', call: { name: 'add', arguments: { a: 17, b: 25 } } }] };
const researchSessionId = 'b2000000-0000-4000-8000-000000000001';
const fixtureEvidence = (what: string) => ({ level: 'fixture', source: `Storybook preview. ${what}` });
const speechJob = { request_id: speechJobId, job_id: '40000000-0000-4000-8000-000000000041', status: 'succeeded', desired_action: 'run', text: 'Hello world.', seed: 42, max_seconds: 6,
  result: { report: { duration_seconds: 0.25, frames: 4000, sample_rate: 16000 }, model: { id: 'speecht5-tts', name: 'SpeechT5 TTS', revision: pins.speech.revision }, processor: { name: pins.speech.repo_id, revision: pins.speech.revision },
    vocoder: { name: pins.vocoder.repo_id, revision: pins.vocoder.revision }, conditioning: 'fixed_published_demo', evidence: fixtureEvidence('Speech is not generated in this preview; the WAV is a quarter second of silence.') } };
const speechQueued = { request_id: speechQueuedId, job_id: '40000000-0000-4000-8000-000000000042', status: 'queued', desired_action: 'run', text: 'Your dataset is ready.', seed: 7, max_seconds: 4 };
const toolRun = { request_id: toolRunId, job_id: '40000000-0000-4000-8000-000000000043', status: 'succeeded', desired_action: 'run', attempt_count: 1, prompt: toolTrace.prompt,
  answer: toolTrace.answer,
  trace: [
    { kind: 'model_turn', content: toolTrace.turns[0].content, usage: { generated_tokens: toolTrace.turns[0].usage.completion_tokens } },
    { kind: 'tool_call', id: 'call_0_0', name: toolTrace.tool, successful: true, content: JSON.stringify(toolTrace.call.arguments ?? toolTrace.call) },
    { kind: 'tool_result', id: 'call_0_0', name: toolTrace.tool, successful: true, content: typeof toolTrace.result === 'string' ? toolTrace.result : JSON.stringify(toolTrace.result) },
    { kind: 'model_turn', content: toolTrace.turns[1].content, usage: { generated_tokens: toolTrace.turns[1].usage.completion_tokens } },
  ],
  usage: { generated_tokens: toolTrace.turns.reduce((n: number, t: any) => n + t.usage.completion_tokens, 0), context_tokens: toolTrace.turns.at(-1).usage.prompt_tokens, tool_calls: 1, model_turns: toolTrace.turns.length, evidence: { level: 'integrated_execution', source: 'Recorded Qwen3-0.6B CPU tool run, docs/engineering/verification/task32-tools-2026-10-24/browser-tool-trace.json.' } },
  trace_artifact: { artifact_id: 'b1000000-0000-4000-8000-000000000011', bytes: 2048 } };
const guideDoc = (reports.docs_chunks as any[]).find(doc => doc.source_uri.endsWith('guided-fine-tuning.md'));
const researchSession = { session_id: researchSessionId, title: 'Guided fine-tuning notes', revision_no: 3, evidence_available: true,
  memory: { retained_turns: 1, retained_tokens: guideDoc.text.split(/\s+/).length, omitted_prefixes: 0, compaction: 'pinned_verbatim', evidence: fixtureEvidence('Retained tokens are counted as words of the saved passage.') },
  documents: [
    { document_id: 'b2000000-0000-4000-8000-000000000011', title: 'guided-fine-tuning.md', available: true, source_uri: guideDoc.source_uri, metadata: { kind: 'upload', bytes: guideDoc.text.length, extractor: 'utf8-text', sha256: guideDoc.sha256 } },
    { document_id: 'b2000000-0000-4000-8000-000000000012', title: 'Removed release notes', available: false, source_uri: 'docs/engineering/status.md', metadata: {} },
  ],
  turns: [{ question: 'Who sets up tokenizers and workers for guided fine-tuning?', generation: { status: 'answered', answer: `Nobody: "${guideDoc.text.split('. ').slice(-1)[0]}" [1]`,
    citations: [{ label: 1, title: 'guided-fine-tuning.md', source_uri: guideDoc.source_uri, span_start: Number(guideDoc.span.split(':')[0]), span_end: Number(guideDoc.span.split(':')[1]), chunk_id: 'b2000000-0000-4000-8000-000000000021' }],
    receipt: { generation_executed: false, reason: 'extractive_quote', elapsed_ms: 0, usage: { prompt_tokens: 0, completion_tokens: 0 }, evidence: fixtureEvidence('The answer quotes the cited passage; no answer model ran.') } } }],
  research_steps: [] };
export const workspaceResponses: Record<string, unknown> = {
  '/api/v1/deployment-capabilities/': catalogs['/api/v1/deployment-capabilities/'],
  '/api/v1/activation/report/': { week_start: '2026-10-26', weekly_improvement_cycles: 0, weekly_accepted_improvements: 0, weekly_rejected_candidates: 0, reported_active_seconds: 0, time_to_first_decision_seconds: null },
  '/api/v1/artifacts/': [],
  '/api/v1/inference/models/': { data: [{ id: '10000000-0000-4000-8000-000000000008', name: 'Library helper · r2', format: 'cpu-reference', chat_template: '', devices: ['cpu'], max_tokens: 32, context_limit: 64, load_tested: false, training_run_id: '30000000-0000-4000-8000-000000000001' }] },
  '/api/v1/recipes/': [],
  '/api/v1/recipes/runs/': [],
  '/api/v1/specialists/': { ...catalogs['/api/v1/specialists/'], models: Object.entries(catalogs['/api/v1/specialists/'].catalog).map(([kind, item]: [string, any]) => ({ id: kind, name: item.name, kind, load_tested: false })) },
  '/api/v1/specialists/jobs/': [],
  '/api/v1/chat-conversations/': [],
  '/api/v1/chat-comparisons/': [],
  '/api/v1/audio/': { ...catalogs['/api/v1/audio/'], models: [{ id: 'speecht5-tts', name: `SpeechT5 TTS (${pins.speech.repo_id})`, trained: false }] },
  '/api/v1/audio/jobs/': [speechQueued, speechJob],
  [`/api/v1/audio/jobs/${speechJobId}/`]: speechJob,
  [`/api/v1/audio/jobs/${speechQueuedId}/`]: speechQueued,
  '/api/v1/tools/': { ...catalogs['/api/v1/tools/'], models: [{ id: 'qwen3-0.6b', name: `Qwen3-0.6B (${pins.tools.revision.slice(0, 7)})` }], mcp_targets: catalogs['/api/v1/tools/'].installed_mcp_targets.map((t: any) => t.id) },
  '/api/v1/tools/jobs/': [toolRun, waitingToolRun],
  [`/api/v1/tools/jobs/${waitingToolRunId}/`]: waitingToolRun,
  '/api/v1/tools/approval-rules/': [{ id: 1, binding: 'python', tool_name: 'python', created_at: '2026-12-01T10:00:00Z' }],
  [`/api/v1/tools/jobs/${toolRunId}/`]: toolRun,
  '/api/v1/research-sessions/': { sessions: [{ session_id: researchSessionId, title: researchSession.title }], models: [{ id: '10000000-0000-4000-8000-000000000008', name: 'Library helper · r2' }] },
  [`/api/v1/research-sessions/${researchSessionId}/`]: researchSession,
  '/api/v1/fine-tuning/options/': catalogs['/api/v1/fine-tuning/options/'],
  '/api/v1/model-imports/': [],
  '/api/v1/build/': typeof __API_BUILD__ === 'undefined' ? { revision: 'storybook-demo', source_digest: 'synthetic-fixture', protocol: 'demo-only', dataset_formats: ['jsonl', 'csv', 'json', 'docx', 'pdf'] } : __API_BUILD__,
  '/api/v1/updates/': { current: typeof __API_BUILD__ === 'undefined' ? '0.2.0' : (__API_BUILD__.version || '0.2.0'), latest: typeof __API_BUILD__ === 'undefined' ? '0.2.0' : (__API_BUILD__.version || '0.2.0'), update_available: false, checked: true, releases_url: 'https://github.com/nirtuttnauer/ModelAnvil/releases' },
  '/api/v1/health/': { status: 'ok' },
  '/api/v1/system/resources/': catalogs['/api/v1/system/resources/'],
  '/api/v1/accounts/access/': { role: 'engineer' },
  '/api/v1/accounts/preferences/': { saved_in: 'account', advanced_tools: true, used_advanced_tools: null },
  '/api/v1/capability-ledger/': { generated_tokens: 32 },
  '/api/v1/tenants/': catalogs['/api/v1/tenants/'].results,
  '/api/v1/teams/': catalogs['/api/v1/teams/'].results,
  '/api/v1/projects/': catalogs['/api/v1/projects/'].results.map((project: any) => ({ ...project, id: '1' })),
  '/api/v1/context-recipe-versions/': [{ recipe_version_id: recipeId, recipe: 1, revision_no: 4, model_limit_tokens: 8192, output_reserve_tokens: 1024, budget_policy: 'trim_lowest_priority', blocks: [
    { block_key: 'system', content_template: 'You are the demo support assistant. Answer using the supplied evidence.' },
    { block_key: 'retrieved_evidence', content_template: 'Published dataset revisions are immutable. Validate splits before launching training.' },
    { block_key: 'question', content_template: 'How should I prepare this dataset for training?' },
    { block_key: 'optional_examples', content_template: 'Optional examples have a lower priority than the source evidence.' },
  ] }],
  [`/api/v1/run-details/training/${trainingId}/`]: { ...structuredClone(journey[`/api/v1/run-details/training/${summary.training_run_id}/`]), id: trainingId, project: '1' },
  [`/api/v1/run-details/training/${trainingId}/attempts/`]: structuredClone(journey[`/api/v1/run-details/training/${summary.training_run_id}/attempts/`]),
  [`/api/v1/training-runs/${trainingId}/passport/`]: structuredClone(recordedPassport),
};
export const workspaceActions: Record<string, (body: Record<string, unknown>) => unknown> = {
  '/api/v1/activation/events/': () => ({ recorded: true, demo_only: true }),
  '/api/v1/tools/discover/': body => ({ target: body.target, tools: [
    { name: 'add', description: 'Add two bounded integers.', input_schema: { type: 'object', properties: { a: { type: 'integer' }, b: { type: 'integer' } }, required: ['a', 'b'] } },
    { name: 'multiply', description: 'Multiply two bounded integers.', input_schema: { type: 'object', properties: { a: { type: 'integer' }, b: { type: 'integer' } }, required: ['a', 'b'] } },
  ], evidence: { level: 'integrated_execution', source: 'Tool schemas of the built-in arithmetic MCP server, as recorded in task32-tools-2026-10-24.' } }),
  '/api/v1/audio/jobs/': body => {
    const jobs = workspaceResponses['/api/v1/audio/jobs/'] as Array<Record<string, unknown>>;
    const job = { request_id: `b0000000-0000-4000-8000-${String(100 + jobs.length).padStart(12, '0')}`, job_id: `40000000-0000-4000-8000-${String(100 + jobs.length).padStart(12, '0')}`, status: 'queued', desired_action: 'run', text: body.text, seed: body.seed, max_seconds: body.max_seconds };
    jobs.unshift(job); workspaceResponses[`/api/v1/audio/jobs/${job.request_id}/`] = job; return job;
  },
  [`/api/v1/tools/jobs/${waitingToolRunId}/approval/`]: body => {
    const run = workspaceResponses[`/api/v1/tools/jobs/${waitingToolRunId}/`] as Record<string, unknown>;
    run.awaiting_approval = null; return { request_id: waitingToolRunId, call_id: body.call_id, decision: body.decision };
  },
  '/api/v1/api-keys/': body => ({ id: 'a0000000-0000-4000-8000-000000000001', name: body.name, role: body.role, project: body.project, secret: 'mkv_storybook_preview_key_not_valid' }),
  '/api/v1/tools/jobs/': body => {
    const runs = workspaceResponses['/api/v1/tools/jobs/'] as Array<Record<string, unknown>>;
    const run = { request_id: `b1000000-0000-4000-8000-${String(100 + runs.length).padStart(12, '0')}`, job_id: `40000000-0000-4000-8000-${String(200 + runs.length).padStart(12, '0')}`, status: 'queued', desired_action: 'run', attempt_count: 0, prompt: body.prompt, targets: body.targets, code_execution: body.code_execution };
    runs.unshift(run); workspaceResponses[`/api/v1/tools/jobs/${run.request_id}/`] = run; return run;
  },
  '/api/v1/research-sessions/': body => {
    const catalog = workspaceResponses['/api/v1/research-sessions/'] as { sessions: Array<{ session_id: string; title: string }> };
    const session = { ...structuredClone(researchSession), session_id: `b2000000-0000-4000-8000-${String(100 + catalog.sessions.length).padStart(12, '0')}`, title: String(body.title || 'Document research'), revision_no: 1, documents: [], turns: [], memory: { retained_turns: 0, retained_tokens: 0, omitted_prefixes: 0, compaction: 'pinned_verbatim' } };
    catalog.sessions.unshift({ session_id: session.session_id, title: session.title }); workspaceResponses[`/api/v1/research-sessions/${session.session_id}/`] = session; return session;
  },
  [`/api/v1/research-sessions/${researchSessionId}/ask/`]: body => {
    const session = workspaceResponses[`/api/v1/research-sessions/${researchSessionId}/`] as typeof researchSession;
    session.turns.push({ question: String(body.question || ''), generation: { status: 'answered', answer: researchSession.turns[0].generation.answer, citations: researchSession.turns[0].generation.citations, receipt: { ...researchSession.turns[0].generation.receipt } } });
    session.revision_no += 1; return session;
  },
  [`/api/v1/research-sessions/${researchSessionId}/clear-memory/`]: () => {
    const session = workspaceResponses[`/api/v1/research-sessions/${researchSessionId}/`] as typeof researchSession;
    session.turns = []; session.memory = { retained_turns: 0, retained_tokens: 0, omitted_prefixes: 0, compaction: 'pinned_verbatim', evidence: fixtureEvidence('Memory cleared.') }; session.revision_no += 1; return session;
  },
  [`/api/v1/context-recipe-versions/${recipeId}/compile/`]: (body) => ({ serialized_prompt: `You are the demo support assistant.\n\nPublished dataset revisions are immutable. Validate splits before launching training.\n\n${(body.variables as Record<string, unknown> | undefined)?.question || 'How should I prepare this dataset for training?'}`, token_count: 1842, included_blocks: ['system', 'retrieved_evidence', 'question'], dropped_blocks: ['optional_examples'], budget_exhausted: false }),
};

// These authoring actions run only in Storybook and never reach the live API.
workspaceActions['/api/v1/context-recipes/'] = body => {
  const input = body.initial_version as Record<string, unknown>;
  const versions = workspaceResponses['/api/v1/context-recipe-versions/'] as Array<Record<string, unknown>>;
  const version = { ...input, recipe_version_id: 'a0000000-0000-4000-8000-000000000002', recipe: 2, revision_no: 1 };
  versions.push(version);
  workspaceActions[`/api/v1/context-recipe-versions/${version.recipe_version_id}/compile/`] = data => {
    const blocks: Array<Record<string, unknown>> = (input.blocks as Array<Record<string, unknown>>).map(block => ({ ...block, content_template: (data.variables as Record<string, unknown> | undefined)?.[String(block.block_key)] ?? block.content_template }));
    return { serialized_prompt: blocks.map(block => `<|im_start|>${block.role}\n${block.content_template}<|im_end|>`).join('\n'), token_count: 80, included_blocks: blocks.map(block => block.block_key), dropped_blocks: [], budget_exhausted: false, token_count_method: 'synthetic_fixture' };
  };
  return { id: 2, recipe_id: 'a0000000-0000-4000-8000-000000000003', name: body.name, versions: [version] };
};
const initialWorkspaceResponses = structuredClone(workspaceResponses);
const initialWorkspaceActions = new Set(Object.keys(workspaceActions));
export function resetWorkspaceFixtures(): void {
  for (const key of Object.keys(workspaceResponses)) delete workspaceResponses[key];
  Object.assign(workspaceResponses, structuredClone(initialWorkspaceResponses));
  for (const key of Object.keys(workspaceActions)) if (!initialWorkspaceActions.has(key)) delete workspaceActions[key];
}
