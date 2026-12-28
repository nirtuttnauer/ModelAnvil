/** A build from the person's own examples: what the server found in them, and changing them as new dataset versions. */
import { apiRequest } from './client.ts';
import { prepareUploadedDataset, DatasetClientError, type Dataset, type PaginatedResult } from './datasets.ts';
import type { ExampleSource, RowSplit } from './model-builds.ts';
import type { LabelDifference, SpecTask } from './model-spec.ts';
import type { TrainingColumnMapping } from './training-dataset.ts';

export type ExampleRow = { row: number; input: string; answer: string; copy_of?: number };
export type ExampleAction = { kind: 'exclude'; rows: number[] } | { kind: 'merge'; labels: string[]; into: string } | { kind: 'add_rows' } | { kind: 'replace' };
export type ExampleCheck = {
  code: string; severity: 'blocking' | 'warning' | 'note'; count: number; rows: number[]; message: string; action: ExampleAction;
  /** Rows to show. Contradictions come in groups, to read side by side. */
  examples: (ExampleRow | ExampleRow[])[];
};
export type LabelMerge = { into: string; labels: string[]; rows: number };
export type ExamplesReport = {
  source: ExampleSource; job: { task: SpecTask | null; labels: string[]; reason: string };
  labels: { label: string; count: number; rare: boolean }[]; label_count: number; merges: LabelMerge[]; unanswered: number;
  split: RowSplit; difference: LabelDifference | null; checks: ExampleCheck[]; private_details: { count: number; kinds: Record<string, number> };
};
export type ExamplesChange = { exclude: number[] } | { merge: { labels: string[]; into: string } };

/** Publish a new version of the examples without some rows or with labels joined. The version it starts from stays. */
export function editExamples(token: string, revision: string, change: ExamplesChange) {
  return apiRequest<{ source: ExampleSource; previous: string; changed: number }>('/api/v1/model-builds/examples/edit/', token,
    { method: 'POST', body: JSON.stringify({ dataset_revision: revision, ...change }) });
}

/** Save a file as a dataset for a build. Every row is kept, and the build itself makes the blind test, so nothing is split or removed here. */
export async function saveExamples(token: string, file: File, mapping: TrainingColumnMapping, now = new Date()): Promise<string> {
  const base = file.name.replace(/\.[^.]+$/, '').slice(0, 170) || 'examples';
  let resume: Parameters<typeof prepareUploadedDataset>[0]['resume'];
  const save = (name: string) => prepareUploadedDataset({ file, name, token, sourceFormat: 'training', sourceMapping: mapping, validationPercent: 0, testPercent: 0,
    resume: resume && { ...resume, name }, onProgress: value => { resume = value; } });
  try { const made = await save(base); return made.revision.revision_id; }
  catch (e) {
    // The only thing left to refuse at this step is a name that is already taken, so say when this copy was added.
    if (!(e instanceof DatasetClientError) || !e.message.startsWith('Dataset creation') || !resume || resume.datasetId) throw e;
    const made = await save(`${base} ${now.toISOString().slice(0, 19).replace('T', ' ')}`);
    return made.revision.revision_id;
  }
}

/** Saved datasets a build can start from, each at its current version. */
export async function savedExamples(token: string, signal?: AbortSignal): Promise<{ id: number; name: string }[]> {
  const found: { id: number; name: string }[] = [];
  let path: string | null = '/api/v1/datasets/';
  for (let page = 0; path && page < 10; page += 1) {
    const result: PaginatedResult<Dataset> = await apiRequest<PaginatedResult<Dataset>>(path, token, { signal });
    for (const item of result.results) if (item.current_revision !== null) found.push({ id: item.current_revision, name: item.name });
    path = result.next ? `/api/v1/datasets/${new URL(result.next, 'http://localhost').search}` : null;
  }
  return found;
}

export const blockingCheck = (report: ExamplesReport | null | undefined) => report?.checks.find(item => item.severity === 'blocking') ?? null;

/** The labels to build with after some were joined: the joined ones become one, in the place of the first of them. */
export function mergedLabels(labels: string[], merge: { labels: string[]; into: string }): string[] {
  return [...new Set(labels.map(label => merge.labels.includes(label) ? merge.into : label))];
}
