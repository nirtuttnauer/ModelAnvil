import { apiRequest } from './client';

/** How far a deletion that was started is. */
export type DeletionProgress = { state: 'stopping' | 'files' | 'done' | 'refused'; files_left: number; error: boolean; summary: { files?: number; names?: string[] } };
/** Something that uses what a person wants to delete. The server sends kinds and names; the words are the app's. */
export type User = { kind: string; name: string; project?: string };
/** Every list carries the digest of what the person was shown, so nothing else is deleted. */
export type Listed = { state: null; digest: string };

export type DatasetList = Listed & { name: string; versions: number; rows: number; files: number; bytes: number;
  /** Finished work that keeps working without the data. */ learned: User[]; /** What must end first. */ needed: User[] };
export type ProjectList = Listed & { name: string; kinds: { kind: string; count: number }[]; live: string[]; keys: number; files: number; bytes: number; working: number;
  needed: User[]; only_one: boolean };

export type Scope = 'project' | 'organization';
export const datasetDeletion = (id: string) => `/api/v1/datasets/${encodeURIComponent(id)}/deletion/`;
export const projectDeletion = (id: string) => `/api/v1/projects/${encodeURIComponent(id)}/deletion/`;

export function readList<L extends Listed>(path: string, token: string, scope: Scope, signal?: AbortSignal) {
  return apiRequest<L | DeletionProgress>(path, token, { signal }, scope);
}
/** Delete for good what the list with this digest showed. The server answers 409 when the list has changed since. */
export function startDeletion(path: string, token: string, scope: Scope, body: { digest: string } & Record<string, unknown>) {
  return apiRequest<DeletionProgress>(path, token, { method: 'POST', body: JSON.stringify(body) }, scope);
}
