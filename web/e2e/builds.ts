import { BUILDS_KEY, expect, type Page } from './fixtures';

/** Real model builds in the e2e server's "Builds workspace", as its owner. */

export type Case = { id: string; input: string; expected: string; original?: { expected: string }; checked?: unknown };
export type Build = { build_id: string; status: string; step: string; error: string; test_cases: Case[]; removed_cases: Case[]; examples: { input: string; split?: string }[]; steps: { id: string; state: string }[] };

export async function api<T>(page: Page, method: string, path: string, body?: unknown): Promise<T> {
  const headers = { Authorization: `Bearer ${BUILDS_KEY}`, 'X-Project-ID': await projectId(page), 'Content-Type': 'application/json' };
  const response = await page.request.fetch(path, { method, headers, data: body === undefined ? undefined : JSON.stringify(body) });
  expect(response.ok(), `${method} ${path}: ${response.status()} ${await response.text()}`).toBe(true);
  return await response.json() as T;
}
export async function projectId(page: Page): Promise<string> {
  const response = await page.request.get('/api/v1/projects/', { headers: { Authorization: `Bearer ${BUILDS_KEY}` } });
  const body = await response.json();
  return (Array.isArray(body) ? body : body.results)[0].id;
}
export const read = (page: Page, id: string) => api<Build>(page, 'GET', `/api/v1/model-builds/${id}/`);

/** Start a sorting build and wait until its blind test needs a person. One runner moves every build of the suite in turn, so this can take a while. */
export async function waitingBuild(page: Page, testCases: 30 | 60 | 100 = 30): Promise<Build> {
  const { spec, teachers } = await api<{ spec: Record<string, unknown>; teachers: { id: string }[] }>(page, 'POST', '/api/v1/model-specs/draft/', { description: 'Sort support tickets into billing, access and technical' });
  const { build_id } = await api<Build>(page, 'POST', '/api/v1/model-builds/', { spec: { ...spec, examples: 12, test_cases: testCases }, deploy: 'never', teacher_model: teachers.find(item => item.id !== 'this_computer')!.id });
  await expect.poll(async () => { const build = await read(page, build_id); return build.error || build.status; }, { timeout: 120_000 }).toBe('waiting');
  return read(page, build_id);
}
