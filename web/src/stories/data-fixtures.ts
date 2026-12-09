// Storybook data recorded from real runs (see scripts/capture_story_fixtures.py). Never used by the app's API client.
import { recorded } from './recorded-data.ts';
type Row = Record<string, any>;
const journey = recorded.journey as Record<string, any>;
const reports = recorded.reports as Row;
const stamp = '2026-10-14T18:30:00Z';
const id = (n: number) => `60000000-0000-4000-8000-${String(n).padStart(12, '0')}`;
const datasetId = '20000000-0000-4000-8000-000000000001';
const revisionId = '20000000-0000-4000-8000-000000000002';
const secondDatasetId = '20000000-0000-4000-8000-000000000003';
const secondRevisionId = '20000000-0000-4000-8000-000000000004';
const modelVersionId = '10000000-0000-4000-8000-000000000002';
const policyId = '50000000-0000-4000-8000-000000000001';
const campaignId = id(1), secondCampaignId = id(2), batchId = id(10);
const recordedDatasets: Row[] = structuredClone(journey['/api/v1/datasets/'].results);
const recordedRevisions: Row[] = structuredClone(journey['/api/v1/dataset-revisions/'].results);
const answers = recordedDatasets.find(d => d.name === 'Library policy answers')!;
const questions = recordedDatasets.find(d => d.name === 'Library member questions')!;
const lucide = reports.bank.lucide as Row;
const lucideDatasetId = '20000000-0000-4000-8000-000000000006', lucideRevisionId = '20000000-0000-4000-8000-000000000007';
const rows = [
  { ...answers, dataset_id: datasetId, current_revision: 1, metadata: { source: 'library-policy CSV', purpose: 'instruction_finetuning' } },
  { ...questions, dataset_id: secondDatasetId, current_revision: 2, metadata: { source: 'library-policy CSV', purpose: 'instruction_finetuning' } },
  { dataset_id: lucideDatasetId, name: 'Lucide icons sample', description: 'Evenly spaced icons from the pinned Lucide inventory, fetched by the Dataset Bank.', current_revision: 3, metadata: { source: 'svg-lucide', modality: 'svg' }, created_at: '2026-10-12T01:37:20Z', updated_at: lucide.updated_at },
];
const revisions = [
  { ...recordedRevisions.find(r => r.dataset_name === answers.name)!, id: 1, revision_id: revisionId, dataset: 1, source_snapshots: [] },
  { ...recordedRevisions.find(r => r.dataset_name === questions.name)!, id: 2, revision_id: secondRevisionId, dataset: 2, source_snapshots: [] },
  { id: 3, dataset_name: 'Lucide icons sample', revision_id: lucideRevisionId, dataset: 3, revision_no: lucide.revision_no, schema_version: '1.0', manifest_digest: lucide.manifest_digest, manifest_artifact: Number(lucide.manifest_artifact_id), recipe_digest: lucide.recipe_digest, source_snapshots: [id(41)], row_count: lucide.row_count, state: 'published', published_at: lucide.updated_at, metadata: { preparation_kind: 'dataset_bank_sample', source_revision: lucide.source_revision, drop_report: lucide.rejection_report } },
];
const catalog = structuredClone((recorded.catalog as Record<string, any>)['/api/v1/dataset-bank/sources/']);
const sources: Row[] = catalog.sources;
const squad = reports.bank.connectors.find((c: Row) => c.source === 'text-squad') as Row;
const squadSource = sources.find(s => s.id === 'text-squad')!;
/** Lucide is the recorded Dataset Bank transfer (interrupted after one verified record, then resumed). SQuAD is a recorded 3-record connector check. */
function transfer(sourceId: string, state = 'ready') {
  if (sourceId === 'svg-lucide') {
    const partial = state !== 'ready';
    return { ...structuredClone(lucide), snapshot_id: id(41), state, verified_records: partial ? reports.bank.verified_before_fault : lucide.verified_records, remaining_records: partial ? lucide.planned_records - reports.bank.verified_before_fault : 0,
      progress: partial ? reports.bank.verified_before_fault / lucide.planned_records : 1, transferred_bytes: partial ? null : lucide.transferred_bytes, manifest_digest: partial ? '' : lucide.manifest_digest,
      job: { ...lucide.job, status: state === 'ready' ? 'succeeded' : state === 'cancelled' ? 'cancelled' : 'running', desired_action: state === 'cancelled' ? 'cancel' : 'run' },
      budget_reservation: { ...lucide.budget_reservation, state: partial ? 'reserved' : 'settled', settled_amount: partial ? null : lucide.budget_reservation.settled_amount },
      dataset_id: lucideDatasetId, revision_id: partial ? null : lucideRevisionId, revision_no: partial ? null : lucide.revision_no, manifest_artifact_id: partial ? null : lucide.manifest_artifact_id, row_count: partial ? null : lucide.row_count, recipe_digest: partial ? null : lucide.recipe_digest };
  }
  const ready = state === 'ready';
  return { snapshot_id: id(40), source_id: sourceId, source_revision: squadSource.pinned_revision, state, connector: 'parquet_row_sample', record_selection: 'bounded_records', planned_records: squad.verified_records, verified_records: ready ? squad.verified_records : 0, remaining_records: ready ? 0 : squad.verified_records, planned_bytes: squad.transferred_bytes, transferred_bytes: ready ? squad.transferred_bytes : 0, progress: ready ? 1 : 0, manifest_digest: '', failures: [], job: { job_id: '40000000-0000-4000-8000-000000000001', status: ready ? 'succeeded' : state === 'cancelled' ? 'cancelled' : 'running', desired_action: state === 'cancelled' ? 'cancel' : 'run', attempt_count: 1, pool: 'dataset-acquisition' }, budget_reservation: { reservation_id: id(72), state: ready ? 'settled' : 'reserved', unit: 'bank_acquisition_records', estimated_amount: String(squad.verified_records), settled_amount: ready ? String(squad.verified_records) : null }, dataset_id: null, revision_id: null, revision_no: null, manifest_artifact_id: null, row_count: ready ? squad.verified_records : null, recipe_digest: null, rejection_report: null, updated_at: '2026-10-12T01:40:00Z' };
}
// Annotation: review the real answers of the rank-8 query/value adapter against each library policy.
// Draft labels and the two completed reviews come from an automatic exact-match check, and say so.
const libraryCases = reports.library_evaluation as Row[];
const checked = (c: Row) => c.exact_match.rank8_query_value ? 'Helpful' : 'Needs correction';
const approvedFirstCycle = libraryCases.filter(c => c.exact_match.rank8_query_value).length;
const snapshots = [
  { snapshot_id: id(20), cycle_no: 1, item_count: approvedFirstCycle, manifest_digest: reports.provenance['docs/engineering/verification/useful-local-training-2026-10-14/qv-adapter-answers.json'], created_at: '2026-10-14T15:20:00Z' },
];
const batches = [
  { batch_id: id(11), cycle_no: 1, status: 'closed', sample_count: libraryCases.length, reviewed_count: libraryCases.length, approved_count: approvedFirstCycle, snapshot_manifest_digest: snapshots[0].manifest_digest, drafting_model_id: modelVersionId, created_at: '2026-10-14T15:12:00Z' },
  { batch_id: id(12), cycle_no: 2, status: 'closed', sample_count: 0, reviewed_count: 0, approved_count: 0, snapshot_manifest_digest: '', drafting_model_id: modelVersionId, created_at: '2026-10-14T15:30:00Z' },
  { batch_id: batchId, cycle_no: 3, status: 'reviewing', sample_count: 3, reviewed_count: 2, approved_count: 1, snapshot_manifest_digest: '', drafting_model_id: modelVersionId, created_at: stamp },
];
const campaign = { campaign_id: campaignId, name: 'Library answer review', status: 'active', seed_mode: 'existing_model', current_cycle: 2, max_cycles: 6, budget_limit_dollars: 0, accumulated_cost_dollars: 0, held_out_audit_digest: reports.library_dataset.sha256, active_model_id: modelVersionId, label_schema: { schema_id: id(30), name: 'Answer matches policy', kind: 'classification', classes: ['Helpful', 'Needs correction', 'Off topic'], specification: {} }, rubric: { rubric_id: id(31), name: 'Library policy rubric', revision_no: 1, guidelines_text: 'Helpful: gives the library policy answer, nothing missing.\nNeeds correction: wrong place, wrong step, or a missing detail.\nOff topic: does not answer the member’s question.\nCompare with the policy answer shown under Source.', criteria: {} }, configuration: { audit_sample_refs: [libraryCases[0].case_id] }, batches, snapshots, created_at: '2026-10-14T15:12:00Z' };
const campaigns = [campaign, { ...campaign, campaign_id: secondCampaignId, name: 'Lucide icon validity', status: 'paused', seed_mode: 'manual', active_model_id: null, current_cycle: 0, label_schema: { ...campaign.label_schema, schema_id: id(32), name: 'SVG validity', classes: ['Valid', 'Invalid'] }, batches: [], snapshots: [], rubric: { ...campaign.rubric, rubric_id: id(33), guidelines_text: 'Check that the file is valid SVG and matches the icon name.' } }];
const previousReview = (n: number, c: Row) => ({ record_id: id(n), revision_no: 1, reviewer_id: 'exact-match-check', original_prediction: { predicted_label: checked(c), model_version_id: modelVersionId }, human_label: { label: checked(c) }, decision: c.exact_match.rank8_query_value ? 'accepted_without_edit' : 'corrected', preference_choice: '', created_at: stamp });
const taskCases = [libraryCases[2], libraryCases[4], libraryCases[0]];
const tasks = taskCases.map((c, index) => ({
  task_id: id(101 + index), sample_ref: c.case_id, status: index === 0 ? 'pending' : 'reviewed',
  content: { user: c.input_prompt, assistant: c.outputs.rank8_query_value, source: `Library policy: ${c.expected_output}`, draft_prediction: { predicted_label: 'Helpful', model_version_id: modelVersionId } },
  latest_review: (index === 0 ? null : previousReview(111 + index, c)) as ReturnType<typeof previousReview> | null,
})).map(task => ({ ...task, assigned_reviewer: '', needs_adjudication: false }));
// Retrieval: real paragraphs from docs/engineering, scored at query time by word overlap.
const docs = reports.docs_chunks as Row[];
const knowledgeBases = [
  { knowledge_base_id: id(51), kb_id: id(51), name: 'ModelAnvil engineering docs', description: 'Worker operations, data recipes and guided fine-tuning guides from docs/engineering.', created_at: stamp, updated_at: stamp },
  { knowledge_base_id: id(52), kb_id: id(52), name: 'Library policies', description: `The ${reports.library_dataset.policies} library policy answers.`, created_at: stamp, updated_at: stamp },
];
const indexes = [
  { index_id: id(61), knowledge_base: 1, embedding_space: 1, revision_no: 1, status: 'ready', chunk_count: docs.length, created_at: stamp },
  { index_id: id(62), knowledge_base: 2, embedding_space: 1, revision_no: 1, status: 'ready', chunk_count: reports.library_dataset.policies, created_at: stamp },
];
const chunks = docs.map((doc, index) => ({ chunk_id: id(201 + index), text: doc.text, score: 0, metadata: { document_title: doc.title, span: doc.span, source_uri: doc.source_uri, category: 'docs', revision: 1, sha256: doc.sha256 } }));
const words = (text: string) => new Set(text.toLowerCase().match(/[a-z0-9]+/g) || []);
const overlap = (query: string, text: string) => { const q = words(query), t = words(text); if (!q.size) return 0; let hit = 0; for (const word of q) if (t.has(word)) hit += 1; return Math.round(hit / q.size * 1000) / 1000; };

export const dataResponses: Record<string, unknown> = {
  '/api/v1/dataset-bank/sources/': catalog,
  '/api/v1/dataset-bank/acquisitions/': [transfer('text-squad'), transfer('svg-lucide')],
  '/api/v1/datasets/': rows,
  '/api/v1/dataset-revisions/': revisions,
  [`/api/v1/datasets/${datasetId}/`]: rows[0],
  [`/api/v1/datasets/${secondDatasetId}/`]: rows[1],
  [`/api/v1/dataset-revisions/${revisionId}/`]: revisions[0],
  [`/api/v1/dataset-revisions/${secondRevisionId}/`]: revisions[1],
  [`/api/v1/dataset-bank/acquisitions/${id(40)}/`]: transfer('text-squad'),
  [`/api/v1/dataset-bank/acquisitions/${id(41)}/`]: transfer('svg-lucide'),
  '/api/v1/labeling-campaigns/': campaigns,
  [`/api/v1/labeling-campaigns/${campaignId}/`]: campaign,
  [`/api/v1/labeling-batches/${batchId}/tasks/`]: tasks,
  [`/api/v1/labeling-batches/${id(11)}/tasks/`]: [],
  [`/api/v1/labeling-batches/${id(12)}/tasks/`]: tasks.filter(task => task.latest_review),
  '/api/v1/knowledge-bases/': knowledgeBases,
  '/api/v1/index-versions/': indexes,
};

export const dataActions: Record<string, (body: Record<string, unknown>) => unknown> = {};
for (const source of sources) {
  dataResponses[`/api/v1/dataset-bank/sources/${source.id}/`] = source;
  if (!source.acquisition_available) continue;
  dataActions[`/api/v1/dataset-bank/sources/${source.id}/preflight/`] = () => ({ status: 'approved', source_id: source.id, source_name: source.name, tenant_id: 'local', license: source.license, source_revision: source.pinned_revision, scope: { record_limit: source.id === 'svg-lucide' ? lucide.planned_records : (source.acquisition_record_limit ?? 20) } });
  dataActions[`/api/v1/dataset-bank/sources/${source.id}/acquisitions/`] = body => ({ ...transfer(source.id, 'ingesting'), budget_reservation: { reservation_id: id(72), state: 'reserved', unit: 'bank_acquisition_records', policy_id: body.budget_policy_id || policyId, estimated_amount: String(body.estimated_amount || '1200'), settled_amount: null } });
  const snapshot = source.id === 'svg-lucide' ? id(41) : id(40);
  dataActions[`/api/v1/dataset-bank/acquisitions/${snapshot}/cancel/`] = () => {
    const value = transfer(source.id, 'cancelled'); dataResponses[`/api/v1/dataset-bank/acquisitions/${snapshot}/`] = value; return value;
  };
  dataActions[`/api/v1/dataset-bank/acquisitions/${snapshot}/resume/`] = body => {
    dataResponses[`/api/v1/dataset-bank/acquisitions/${snapshot}/`] = transfer(source.id);
    return { ...transfer(source.id, 'ingesting'), budget_reservation: { reservation_id: id(72), state: 'reserved', unit: 'bank_acquisition_records', policy_id: body.budget_policy_id || policyId, estimated_amount: String(body.estimated_amount || '1200'), settled_amount: null } };
  };
}
for (const task of tasks) {
  dataResponses[`/api/v1/annotation-tasks/${task.task_id}/`] = task;
  dataResponses[`/api/v1/annotation-tasks/${task.task_id}/assignment/`] = { reviewers: [{ principal_id: 'exact-match-check', name: 'Exact-match check' }, { principal_id: 'admin', name: 'admin@modelanvil.local' }] };
  dataActions[`/api/v1/annotation-tasks/${task.task_id}/assignment/`] = body => { task.assigned_reviewer = String(body.reviewer || ''); return { ...task }; };
  dataActions[`/api/v1/annotation-tasks/${task.task_id}/escalate/`] = () => { task.needs_adjudication = true; return { ...task }; };
  const historyPath = `/api/v1/annotation-tasks/${task.task_id}/history/`;
  dataResponses[historyPath] = task.latest_review ? [task.latest_review] : [];
  dataActions[`/api/v1/annotation-tasks/${task.task_id}/review/`] = body => {
    const review = { record_id: id(300 + tasks.indexOf(task) * 100 + Number(String(body.expected_revision || 1))), revision_no: Number(body.expected_revision || 1), reviewer_id: 'admin', original_prediction: task.content.draft_prediction, human_label: (body.human_label || {}) as { label: string }, decision: String(body.decision || 'corrected'), preference_choice: '', created_at: stamp };
    const firstReview = !task.latest_review; task.latest_review = review; task.status = 'reviewed';
    if (firstReview) batches[2].reviewed_count += 1;
    dataResponses[historyPath] = [review, ...(dataResponses[historyPath] as unknown[])];
    return { ...task };
  };
}
for (const item of campaigns) dataActions[`/api/v1/labeling-campaigns/${item.campaign_id}/lifecycle/`] = body => {
  item.status = body.transition === 'pause' ? 'paused' : 'active'; return { ...item };
};
dataActions[`/api/v1/labeling-batches/${batchId}/close/`] = () => {
  const approved = tasks.filter(task => task.latest_review && ['corrected', 'accepted_without_edit'].includes(task.latest_review.decision)).length;
  const snapshot = { snapshot_id: id(22), cycle_no: 3, item_count: approvedFirstCycle + approved, manifest_digest: '', created_at: stamp };
  batches[2].status = 'closed'; batches[2].approved_count = approved; campaign.current_cycle = 3;
  if (!snapshots.some(item => item.snapshot_id === snapshot.snapshot_id)) snapshots.push(snapshot);
  dataResponses[`/api/v1/annotation-snapshots/${snapshot.snapshot_id}/export/`] = { ...snapshot, items: tasks.filter(task => task.latest_review).map(task => ({ sample_ref: task.sample_ref, human_label: task.latest_review?.human_label })) };
  return snapshot;
};
for (const snapshot of snapshots) dataResponses[`/api/v1/annotation-snapshots/${snapshot.snapshot_id}/export/`] = { ...snapshot, items: tasks.filter(task => task.latest_review?.decision === 'accepted_without_edit').map(task => ({ sample_ref: task.sample_ref, human_label: task.latest_review?.human_label })) };
for (const index of indexes) dataActions[`/api/v1/index-versions/${index.index_id}/query/`] = body => {
  const query = String(body.query || '').trim().toLowerCase();
  if (!query || query.includes('no matches') || query.includes('zzzz')) return { results: [] };
  const scored = chunks.map(chunk => ({ ...chunk, score: overlap(query, chunk.text) })).sort((x, y) => y.score - x.score);
  return { mode: 'lexical', results: scored.slice(0, Math.max(1, Math.min(20, Number(body.top_k) || 5))) };
};
dataActions['/api/v1/knowledge-bases/'] = body => {
  const value = { knowledge_base_id: id(53), kb_id: id(53), name: String(body.name || 'New knowledge base'), description: String(body.description || ''), created_at: stamp, updated_at: stamp };
  if (!knowledgeBases.some(item => item.knowledge_base_id === value.knowledge_base_id)) knowledgeBases.push(value);
  dataActions[`/api/v1/knowledge-bases/${value.knowledge_base_id}/index/`] = dataActions[`/api/v1/knowledge-bases/${id(51)}/index/`];
  return value;
};

for (const base of knowledgeBases) dataActions[`/api/v1/knowledge-bases/${base.knowledge_base_id}/index/`] = body => {
  const documents = body.documents as Array<{ title: string; content: string }>;
  const created = { index_id: id(63), knowledge_base: base.knowledge_base_id === id(51) ? 1 : 2, embedding_space: 1, revision_no: 7, status: 'ready', chunk_count: documents.length, adapter_type: 'lexical', manifest_digest: '', created_at: stamp };
  indexes.push(created);
  dataActions[`/api/v1/index-versions/${created.index_id}/query/`] = () => ({ mode: 'lexical', results: documents.map((document, index) => ({ chunk_id: id(210 + index), text: document.content, score: 1, metadata: { document_title: document.title, span: `0:${document.content.length}`, fixture: true } })) });
  return created;
};

const initialData = structuredClone(dataResponses);
const initialDataActions = new Set(Object.keys(dataActions));
function restoreFixture(current: unknown, initial: unknown): unknown {
  if (Array.isArray(initial)) {
    const target = Array.isArray(current) ? current : [];
    target.length = initial.length;
    initial.forEach((value, index) => { target[index] = restoreFixture(target[index], value); });
    return target;
  }
  if (initial && typeof initial === 'object') {
    const target = current && typeof current === 'object' && !Array.isArray(current) ? current as Record<string, unknown> : {};
    const original = initial as Record<string, unknown>;
    for (const key of Object.keys(target)) if (!(key in original)) delete target[key];
    for (const [key, value] of Object.entries(original)) target[key] = restoreFixture(target[key], value);
    return target;
  }
  return initial;
}

// Preserve the array/object identities captured by story action handlers.
export function resetDataFixtures(): void {
  restoreFixture(dataResponses, initialData);
  for (const key of Object.keys(dataActions)) if (!initialDataActions.has(key)) delete dataActions[key];
}
