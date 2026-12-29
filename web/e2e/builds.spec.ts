import { api, read, waitingBuild, type Build } from './builds';
import { BUILDS_KEY, expect, test, type Page } from './fixtures';

/** Model builds up to the approval of their blind test, written by the e2e server's stand-in teacher. Training needs a GPU. */

/** The build once its training examples are written, which happens while the test still waits for a person. */
async function written(page: Page, id: string): Promise<Build> {
  await expect.poll(async () => { const build = await read(page, id); return build.error || build.steps.find(step => step.id === 'write')?.state; }, { timeout: 120_000 }).toBe('done');
  return read(page, id);
}

async function openBuild(page: Page, id: string) {
  await page.addInitScript(key => localStorage.setItem('modelanvil_token', key), BUILDS_KEY);
  await page.goto(`/#model?build=${id}`);
  await expect(page.getByRole('heading', { name: 'Check the blind test' })).toBeVisible();
}

test.describe.configure({ mode: 'serial', timeout: 240_000 }); // a project runs three builds at most, and one runner moves every build of the suite in turn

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
  const trained = (await written(page, build.build_id)).examples.find(example => example.split === 'train')!;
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

test('the test comes first, and the start says how long to stay', async ({ page }) => {
  await page.addInitScript(key => localStorage.setItem('modelanvil_token', key), BUILDS_KEY);
  await page.goto('/#training?tab=configure&describe=Sort%20support%20tickets%20into%20billing%2C%20access%20and%20technical');
  const stay = page.getByText(/^Stay for about \d+ (minutes|hours), then you can leave\.$/);
  await expect(stay).toBeVisible({ timeout: 30_000 });
  await page.getByLabel('Let me approve the test cases first').uncheck();
  await expect(stay).toHaveCount(0);
  await page.getByLabel('Let me approve the test cases first').check();
  await expect(stay).toBeVisible();

  const build = await waitingBuild(page);
  expect(build.steps.map(step => step.id).slice(0, 4)).toEqual(['test', 'approve', 'write', 'train']);
  const ready = await written(page, build.build_id);
  expect(ready.status).toBe('waiting'); // training examples are done, and it still has not trained
  expect(ready.steps.find(step => step.id === 'train')?.state).toBe('pending');
  await openBuild(page, build.build_id);
  await page.getByRole('button', { name: 'Approve and train' }).click();
  await expect(page.getByText(/^Test approved by Builds owner, /)).toBeVisible();
  const after = await read(page, build.build_id);
  expect(after.examples.length).toBe(ready.examples.length);
  if (['queued', 'running'].includes(after.status)) await api(page, 'POST', `/api/v1/model-builds/${build.build_id}/cancel/`, {});
});

test('a second model is scored on the same fixed test', async ({ page }) => {
  const first = await waitingBuild(page);
  await openBuild(page, first.build_id);
  await page.getByRole('button', { name: 'Approve and train' }).click();
  await expect(page.getByText(/^Test approved by Builds owner, /)).toBeVisible();
  const { test_version: version } = await api<{ test_version: { id: string; name: string; version: number } }>(page, 'GET', `/api/v1/model-builds/${first.build_id}/`);
  await api(page, 'POST', `/api/v1/model-builds/${first.build_id}/cancel/`, {});

  await page.goto('/#training?tab=configure&describe=Sort%20support%20tickets%20into%20billing%2C%20access%20and%20technical');
  await page.getByLabel('Blind test', { exact: true }).selectOption(version.id);
  await expect(page.getByText('Use an approved blind test')).toBeVisible();
  await expect(page.getByText(/^Stay for about/)).toHaveCount(0);
  await page.getByRole('radio', { name: 'A model outside this computer: E2E teacher' }).check();
  const started = page.waitForResponse(response => response.url().endsWith('/api/v1/model-builds/') && response.request().method() === 'POST');
  await page.getByRole('button', { name: 'Build it overnight' }).click();
  const second = await (await started).json() as { build_id: string };
  await expect.poll(async () => (await read(page, second.build_id)).status, { timeout: 120_000 }).toBe('waiting');
  const reused = await read(page, second.build_id);
  expect(reused.test_cases.map(item => item.input)).toEqual(first.test_cases.map(item => item.input));
  await api(page, 'POST', `/api/v1/model-builds/${second.build_id}/cancel/`, {});
});

test('a build is deleted with what it made, by keyboard, after its list was shown', async ({ page }) => {
  const build = await waitingBuild(page);
  await written(page, build.build_id);
  await openBuild(page, build.build_id);
  await page.getByRole('button', { name: 'Delete this build' }).focus();
  await page.keyboard.press('Enter');
  const dialog = page.getByRole('dialog');
  await expect(dialog.getByText('This cannot be undone.')).toBeVisible();
  await expect(dialog.getByText('The build, its description, its answers and its access key')).toBeVisible();
  await page.keyboard.press('Escape');
  await expect(dialog).toBeHidden();
  expect((await read(page, build.build_id)).status).toBe('waiting');

  await page.keyboard.press('Enter'); // focus went back to the button
  await dialog.getByRole('button', { name: 'Delete for good' }).focus();
  await page.keyboard.press('Enter');
  await expect(dialog.getByRole('heading', { name: 'Deleted', exact: true })).toBeVisible({ timeout: 30_000 });
  await dialog.getByRole('button', { name: 'Close' }).last().click();
  const { results } = await api<{ results: Build[] }>(page, 'GET', '/api/v1/model-builds/');
  expect(results.map(item => item.build_id)).not.toContain(build.build_id);
});
