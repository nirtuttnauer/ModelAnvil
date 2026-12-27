import { BUILDS_KEY, expect, test, type Page } from './fixtures';

/** Model builds up to the approval of their blind test, written by the e2e server's stand-in teacher. Training needs a GPU. */

type Case = { id: string; input: string; expected: string; original?: { expected: string }; checked?: unknown };
type Build = { build_id: string; status: string; step: string; error: string; test_cases: Case[]; removed_cases: Case[]; examples: { input: string; split?: string }[] };

async function api<T>(page: Page, method: string, path: string, body?: unknown): Promise<T> {
  const headers = { Authorization: `Bearer ${BUILDS_KEY}`, 'X-Project-ID': await projectId(page), 'Content-Type': 'application/json' };
  const response = await page.request.fetch(path, { method, headers, data: body === undefined ? undefined : JSON.stringify(body) });
  expect(response.ok(), `${method} ${path}: ${response.status()} ${await response.text()}`).toBe(true);
  return await response.json() as T;
}
async function projectId(page: Page): Promise<string> {
  const response = await page.request.get('/api/v1/projects/', { headers: { Authorization: `Bearer ${BUILDS_KEY}` } });
  const body = await response.json();
  return (Array.isArray(body) ? body : body.results)[0].id;
}
const read = (page: Page, id: string) => api<Build>(page, 'GET', `/api/v1/model-builds/${id}/`);

/** Start a sorting build and wait until its blind test needs a person. */
async function waitingBuild(page: Page, testCases: 30 | 60 | 100 = 30): Promise<Build> {
  const { spec } = await api<{ spec: Record<string, unknown> }>(page, 'POST', '/api/v1/model-specs/draft/', { description: 'Sort support tickets into billing, access and technical' });
  const { build_id } = await api<Build>(page, 'POST', '/api/v1/model-builds/', { spec: { ...spec, examples: 12, test_cases: testCases }, deploy: 'never' });
  await expect.poll(async () => { const build = await read(page, build_id); return build.error || build.status; }, { timeout: 60_000 }).toBe('waiting');
  return read(page, build_id);
}

async function openBuild(page: Page, id: string) {
  await page.addInitScript(key => localStorage.setItem('modelanvil_token', key), BUILDS_KEY);
  await page.goto(`/#training?tab=configure&build=${id}`);
  await expect(page.getByRole('heading', { name: 'Check the blind test' })).toBeVisible();
}

test.describe.configure({ mode: 'serial' }); // a project runs three builds at most

test('a person repairs the blind test and the changes survive a reload', async ({ page }) => {
  const build = await waitingBuild(page);
  await openBuild(page, build.build_id);
  const list = page.getByRole('list', { name: 'Blind test cases' });
  await expect(list.getByRole('listitem')).toHaveCount(30);
  await expect(page.getByText('0 of 30 cases checked').first()).toBeVisible();

  // Correct an answer.
  const [first, second] = build.test_cases, other = first.expected === 'billing' ? 'access' : 'billing';
  await page.getByRole('button', { name: `Correct case 1`, exact: true }).click();
  await page.getByLabel('Right answer').selectOption(other);
  await expect(page.getByText('Not saved yet')).toBeVisible();
  await expect(page.getByRole('button', { name: 'Approve and train' })).toBeDisabled();
  await page.getByRole('button', { name: 'Save', exact: true }).click();
  await expect(page.getByText('Changed by Builds owner')).toBeVisible();

  // A copy of a training example is refused, and the edit stays open with the reason.
  const trained = build.examples.find(example => example.split === 'train')!;
  await page.getByRole('button', { name: 'Correct case 2', exact: true }).click();
  await page.getByLabel('Message').fill(trained.input);
  await page.getByRole('button', { name: 'Save', exact: true }).click();
  await expect(page.getByRole('alert').filter({ hasText: 'copies a training example' })).toBeVisible();
  await expect(page.getByLabel('Message')).toHaveValue(trained.input);
  await page.getByRole('button', { name: 'Cancel', exact: true }).click();

  // Fewer than 30 cases is said on the screen.
  await page.getByRole('button', { name: 'Remove case 2', exact: true }).click();
  await expect(page.getByText(/The test has 29 cases\. With fewer than 30/)).toBeVisible();
  await page.getByRole('button', { name: 'Add a case' }).click();
  await page.getByLabel('Message').fill('Where do I change the address on my bills?');
  await page.getByLabel('Right answer').selectOption('billing');
  await page.getByRole('button', { name: 'Save', exact: true }).click();
  await expect(page.getByText(/With fewer than 30/)).toHaveCount(0);

  await page.reload();
  await expect(list.getByRole('listitem')).toHaveCount(30);
  await expect(page.getByText('Changed by Builds owner')).toBeVisible();
  await expect(page.getByText('Where do I change the address on my bills?')).toBeVisible();
  await expect(page.getByText('Removed cases (1)')).toBeVisible();
  const kept = await read(page, build.build_id);
  expect(kept.test_cases[0]).toMatchObject({ id: 'c1', expected: other, original: { expected: first.expected } });
  expect(kept.removed_cases.map(item => item.input)).toEqual([second.input]);
  await api(page, 'POST', `/api/v1/model-builds/${build.build_id}/cancel/`, {});
});

test('100 cases can be reviewed with the keyboard alone', async ({ page }) => {
  test.setTimeout(120_000);
  const build = await waitingBuild(page, 100);
  await openBuild(page, build.build_id);
  const rows = page.getByRole('list', { name: 'Blind test cases' }).getByRole('listitem');
  await expect(rows).toHaveCount(100);
  // Tab from the page into the list: the whole list is one stop, not three hundred.
  await page.getByRole('button', { name: 'Add a case' }).focus();
  await page.keyboard.press('Tab');
  await expect(rows.first()).toBeFocused();
  // Correct the first case without a mouse, then keep the other 99.
  const answer = build.test_cases[0].expected === 'technical' ? 'billing' : 'technical';
  await page.keyboard.press('e');
  await expect(page.getByLabel('Message')).toBeFocused();
  await page.keyboard.press('Tab');
  await page.keyboard.type(answer);
  await page.keyboard.press('Tab');
  await page.keyboard.press('Enter');
  await expect(rows.first()).toBeFocused();
  await page.keyboard.press('ArrowDown');
  for (let i = 1; i < 100; i += 1) await page.keyboard.press('k');
  await expect(page.getByText('100 of 100 cases checked').first()).toBeVisible({ timeout: 30_000 });
  const kept = await read(page, build.build_id);
  expect(kept.test_cases[0].expected).toBe(answer);
  expect(kept.test_cases.filter(item => item.checked)).toHaveLength(100);
  await api(page, 'POST', `/api/v1/model-builds/${build.build_id}/cancel/`, {});
});

test('a change that cannot be saved stays on the screen', async ({ page }) => {
  const build = await waitingBuild(page);
  await openBuild(page, build.build_id);
  await page.route('**/test-cases/c1/', route => route.abort());
  await page.getByRole('button', { name: 'Correct case 1', exact: true }).click();
  await page.getByLabel('Message').fill('My own words for this case');
  await page.getByRole('button', { name: 'Save', exact: true }).click();
  await expect(page.getByRole('alert').filter({ hasText: 'Not saved.' })).toBeVisible();
  await expect(page.getByLabel('Message')).toHaveValue('My own words for this case');
  await expect(page.getByText('Save or cancel your open change first.')).toBeVisible();
  await page.unroute('**/test-cases/c1/');
  await page.getByRole('button', { name: 'Save', exact: true }).click();
  await expect(page.getByText('My own words for this case')).toBeVisible();
  await expect(page.getByLabel('Message')).toHaveCount(0);
  await api(page, 'POST', `/api/v1/model-builds/${build.build_id}/cancel/`, {});
});
