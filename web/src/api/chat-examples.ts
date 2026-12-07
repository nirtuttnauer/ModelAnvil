import { apiPath, authHeaders, getActiveProjectId } from './client.ts';

/** Download the project's saved chat examples as a fine-tuning JSONL file. */
export async function chatExamplesFile(token: string, fetchImpl: typeof fetch = fetch): Promise<File> {
  const headers = authHeaders(token);
  const project = getActiveProjectId();
  if (project) headers.set('X-Project-ID', project);
  const response = await fetchImpl(apiPath('/api/v1/chat-examples/export/'), { headers, redirect: 'error' });
  if (!response.ok) throw new Error(`Could not download saved examples (${response.status}).`);
  const text = await response.text();
  if (!text.trim()) throw new Error('No examples have been saved from chat yet.');
  return new File([text], 'chat-examples.jsonl', { type: 'application/x-ndjson' });
}
