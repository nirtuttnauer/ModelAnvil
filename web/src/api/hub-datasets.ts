/** Hugging Face datasets in Data Lab: inspect a pinned commit, pick one file, and hand it to the normal import. */
import { ApiRequestError, apiPath, authHeaders, getActiveProjectId } from './client.ts';
import { parseHubReference } from './hub-account.ts';

export interface HubDatasetFile {
  filename: string; byte_size: number | null; format: 'jsonl' | 'json' | 'csv' | 'parquet';
  split: 'train' | 'validation' | 'test' | null; importable: boolean; converted: boolean; reason: string | null;
}
export interface HubDataset {
  repo_id: string; revision: string; license: string | null; pretty_name: string | null; gated: boolean; private: boolean;
  downloads: number | null; likes: number | null; tags: string[]; last_modified: string | null;
  files: HubDatasetFile[]; file_count: number; max_bytes: number; max_rows: number;
}

/** A dataset link (huggingface.co/datasets/owner/name) or plain owner/name. Model and Space links are not datasets. */
export function datasetReference(input: string): string | null {
  const text = input.trim();
  const reference = parseHubReference(text);
  if (!reference) return null;
  if (reference.kind === 'dataset') return reference.repoId;
  // A bare owner/name is ambiguous; in Data Lab it means a dataset. Full model or Space URLs are not.
  return reference.kind === 'model' && !/^(https?:\/\/|hf:\/\/|(www\.)?(huggingface|hf)\.co\/)/i.test(text) ? reference.repoId : null;
}

export const inspectPath = (repoId: string) => `/api/v1/hub-datasets/inspect/?repo_id=${encodeURIComponent(repoId)}`;
export function filePath(dataset: Pick<HubDataset, 'repo_id' | 'revision'>, filename: string) {
  return `/api/v1/hub-datasets/file/?${new URLSearchParams({ repo_id: dataset.repo_id, revision: dataset.revision, filename })}`;
}

/** The file chosen by default: the first importable one, which the server lists train split first. */
export function defaultFile(dataset: HubDataset | null): HubDatasetFile | null {
  return dataset?.files.find(file => file.importable) ?? null;
}

export function fileDescription(file: HubDatasetFile): string {
  const parts = [file.split ? `${file.split} split` : null, file.format === 'parquet' ? 'Parquet, converted to JSONL' : file.format.toUpperCase()];
  return parts.filter(Boolean).join(' · ');
}

/** A Data Lab name for the import: the card's pretty name, else the repo name, with the file's split. */
export function importName(dataset: HubDataset, file: HubDatasetFile): string {
  const base = dataset.pretty_name || dataset.repo_id.split('/')[1];
  return `${base}${file.split && file.split !== 'train' ? ` (${file.split})` : ''}`.slice(0, 120);
}

export async function fetchDatasetFile(token: string, dataset: HubDataset, file: HubDatasetFile, fetchImpl: typeof fetch = fetch): Promise<File> {
  const headers = authHeaders(token);
  const project = getActiveProjectId();
  if (project) headers.set('X-Project-ID', project);
  const response = await fetchImpl(apiPath(filePath(dataset, file.filename)), { headers, redirect: 'error', credentials: 'same-origin' });
  if (!response.ok) {
    let message = `Fetching the file failed (HTTP ${response.status}).`;
    try {
      const body = await response.json();
      const detail = body?.error?.message ?? body?.detail ?? (Array.isArray(body) ? body[0] : body?.non_field_errors?.[0]);
      if (typeof detail === 'string') message = detail;
    } catch { /* keep the generic message */ }
    throw new ApiRequestError(message, response.status);
  }
  const format = response.headers.get('X-Source-Format') || file.format;
  const name = (/filename="([^"]+)"/.exec(response.headers.get('Content-Disposition') || '')?.[1]) || file.filename.split('/').pop() || `dataset.${format}`;
  const blob = await response.blob();
  return new File([blob], name, { type: format === 'csv' ? 'text/csv' : format === 'json' ? 'application/json' : 'application/x-ndjson' });
}
