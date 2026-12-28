import { expect, MODELS_KEY, test, type Page } from './fixtures';

/** The page of a model that builds made. The models come from scripts/e2e_models.py, because training needs a GPU. */

type Listed = { model_id: string; name: string; latest: { build_id: string } };
async function builtModel(page: Page, name: string): Promise<Listed> {
  const headers: Record<string, string> = { Authorization: `Bearer ${MODELS_KEY}` };
  headers['X-Project-ID'] = (await (await page.request.get('/api/v1/projects/', { headers })).json()).results[0].id;
  const { results } = await (await page.request.get('/api/v1/built-models/', { headers })).json() as { results: Listed[] };
  return results.find(model => model.name === name)!;
}
const badge = (page: Page) => page.locator('.model-head');
const current = (page: Page) => page.getByRole('region', { name: 'Current model' });
const versions = (page: Page) => page.getByRole('region', { name: 'Versions' });

test.beforeEach(async ({ page }) => { await page.addInitScript(key => localStorage.setItem('modelanvil_token', key), MODELS_KEY); });

test('models you built and other models stand apart, and one search looks through both', async ({ page }) => {
  await page.goto('/#models');
  const built = page.getByRole('region', { name: 'Models you built' }), others = page.getByRole('region', { name: 'Downloaded and other models' });
  await expect(built.getByRole('link', { name: 'message-tone' })).toBeVisible();
  await expect(others.getByRole('heading', { name: 'SmolLM2 135M Instruct' })).toBeVisible();
  await expect(others.getByText(/gpu-sft/)).toHaveCount(0); // what a build trained is on its model's page only
  const search = page.getByRole('textbox', { name: 'Search models' });
  await search.fill('tone');
  await expect(built.getByRole('listitem')).toHaveCount(1);
  await expect(others.getByRole('heading', { name: 'SmolLM2 135M Instruct' })).toHaveCount(0);
  await search.fill('smollm');
  await expect(others.getByRole('heading', { name: 'SmolLM2 135M Instruct' })).toBeVisible();
  await expect(built.getByRole('listitem')).toHaveCount(0);
});

test('a newer version that stopped does not hide the live one', async ({ page }) => {
  await page.goto('/#models');
  await page.getByRole('link', { name: 'support-sorter' }).click();
  await expect(badge(page).getByText('Live', { exact: true })).toBeVisible();
  await expect(current(page)).toContainText('Version 1 is live');
  await expect(current(page)).toContainText('version 1 is still live');
  await expect(page.getByText('Better than the base model').first()).toBeVisible();
  await versions(page).getByRole('link', { name: 'Version 2' }).click();
  await expect(page.getByText(/ran out of memory/)).toBeVisible();
  await expect(page.getByRole('button', { name: 'Carry on from here' })).toBeVisible();
  await expect(current(page)).toContainText('Version 1 is live');
});

test('a reload and Back keep the model and the version', async ({ page }) => {
  const { model_id: id } = await builtModel(page, 'message-tone');
  await page.goto(`/#model/${id}`);
  await expect(page.getByRole('heading', { name: 'Check the blind test' })).toBeVisible(); // version 3 waits for a person
  await versions(page).getByRole('link', { name: 'Version 1' }).click();
  const opened = page.getByRole('region', { name: 'Test results' }).getByRole('heading', { name: 'Version 1' });
  await expect(opened).toBeVisible();
  await page.reload();
  await expect(opened).toBeVisible();
  expect(page.url()).toContain(`#model/${id}?version=1`);
  await versions(page).getByRole('link', { name: 'Version 2' }).click();
  await expect(page.getByRole('region', { name: 'Test results' }).getByRole('heading', { name: 'Version 2' })).toBeVisible();
  await page.goBack();
  await expect(opened).toBeVisible();
});

for (const place of ['training', 'overview']) test(`an old build link to ${place} opens the page of its model`, async ({ page }) => {
  const { model_id: id, latest } = await builtModel(page, 'support-sorter');
  await page.goto(`/#${place}?build=${latest.build_id}`);
  await expect(page.getByRole('heading', { name: 'support-sorter' })).toBeVisible();
  await expect(page).toHaveURL(new RegExp(`#model/${id}\\?version=2$`));
  await expect(page.getByText(/ran out of memory/)).toBeVisible();
});

test('everything that proves a version is one click away', async ({ page }) => {
  const { model_id: id } = await builtModel(page, 'support-sorter');
  await page.goto(`/#model/${id}?version=1`);
  await page.getByText('Technical details of version 1').click();
  const link = page.getByRole('link', { name: /training run/i }).first();
  await expect(link).toBeVisible();
  await expect(page.getByRole('link', { name: 'Support messages, version 1' })).toBeVisible();
});

test('a stopped build carries on from the page of its model', async ({ page }) => {
  const { model_id: id } = await builtModel(page, 'first-try');
  await page.goto(`/#model/${id}`);
  const resumed = page.waitForResponse(response => response.url().includes('/resume/') && response.request().method() === 'POST');
  await page.getByRole('button', { name: 'Carry on from here' }).click();
  expect((await resumed).ok()).toBe(true);
  await expect(page.getByRole('heading', { name: 'first-try' })).toBeVisible();
});
