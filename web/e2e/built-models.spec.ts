// @ts-ignore Node is supplied by the Playwright runtime.
import { execFileSync } from 'node:child_process';
// @ts-ignore Node is supplied by the Playwright runtime.
import { existsSync } from 'node:fs';
import { expect, MODELS_KEY, test, type Page } from './fixtures';

/** The page of a model that builds made. The models come from scripts/e2e_models.py, because training needs a GPU. */

declare const process: { env: Record<string, string | undefined> };
const python = process.env.E2E_PYTHON || (existsSync('../.venv/bin/python') ? '../.venv/bin/python' : 'python3');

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

test('a small model built here is not taken for one that can write examples', async ({ page }) => {
  await page.goto('/#get-started');
  const step = page.locator('#first-run-model');
  await expect(step).toContainText('None yet.');
  await expect(step).toHaveAttribute('data-state', 'waiting');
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
  const link = page.getByRole('link', { name: 'Open the training', exact: true });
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

test('trying a model shows one label and says which version answered', async ({ page }) => {
  const { model_id: id } = await builtModel(page, 'refund-check');
  await page.goto(`/#model/${id}`);
  await page.getByLabel('Try version 1 with a message').fill('My invoice is wrong');
  const asked = page.waitForRequest(request => request.url().endsWith('/inference/chat/completions'));
  await page.getByRole('button', { name: 'Get the answer' }).click();
  // The same request as in the blind test: the bare message, no variation, room for the longest answer.
  expect((await asked).postDataJSON()).toMatchObject({ messages: [{ role: 'user', content: 'My invoice is wrong' }], temperature: 0, max_tokens: 64 });
  await expect(current(page).getByText('billing', { exact: true })).toBeVisible();
  await expect(current(page).getByText('Version 1 answered.')).toBeVisible();
});

for (const language of ['Python', 'curl'] as const) test(`a copied ${language} request works after three clicks`, async ({ page, context }) => {
  await context.grantPermissions(['clipboard-read', 'clipboard-write']);
  await page.goto('/#models');
  await page.getByRole('link', { name: 'message-tone' }).click(); // 1
  const use = page.getByRole('region', { name: 'Use it in an app' });
  await use.getByRole('button', { name: 'Create a key for this project' }).click(); // 2
  // The line before the key exists also says "shown once", so wait for the one that comes with the key.
  await expect(use.getByText('Shown once, here and in the code.', { exact: false })).toBeVisible();
  if (language === 'curl') await use.getByRole('button', { name: 'curl' }).click(); // 3
  await use.getByRole('button', { name: 'Copy code' }).click(); // the copy
  await expect(use.getByText('Code copied.')).toBeVisible();
  const code = await page.evaluate(() => navigator.clipboard.readText());
  // Exactly what a person pastes into a terminal or a file.
  const answer = language === 'curl' ? JSON.parse(execFileSync('sh', ['-c', code], { encoding: 'utf8' })).choices[0].message.content
    : execFileSync(python, ['-c', code], { encoding: 'utf8' }).trim();
  expect(['billing', 'access', 'technical']).toContain(answer);
  // The secret lives on the page only.
  const secret = /mkv_[\w-]+/.exec(code)![0];
  expect(await page.evaluate(() => JSON.stringify([{ ...localStorage }, { ...sessionStorage }]))).not.toContain(secret);
  await page.reload();
  await expect(use.getByRole('button', { name: 'Create a key for this project' })).toBeVisible();
  await expect(page.getByText(secret)).toHaveCount(0);
});

test('going back changes the live version, and the answer says so', async ({ page }) => {
  const { model_id: id } = await builtModel(page, 'message-tone');
  await page.goto(`/#model/${id}?version=1`);
  const live = page.getByRole('region', { name: 'Change the live version' });
  await expect(live.getByText('Version 2 answers your apps now.')).toBeVisible();
  await live.getByRole('button', { name: 'Go back to Version 1' }).click();
  await expect(live.getByText(/get Version 1 from their next request on/)).toBeVisible();
  await expect(current(page)).toContainText('Version 2 is live'); // nothing changes before the confirmation
  await live.getByRole('button', { name: 'Yes, go back' }).click();
  await expect(current(page)).toContainText('Version 1 is live');
  await expect(live.getByText('Went back to Version 1')).toBeVisible();
  await page.getByLabel('Try version 1 with a message').fill('I am locked out');
  await page.getByRole('button', { name: 'Get the answer' }).click();
  await expect(current(page).getByText('Version 1 answered.')).toBeVisible();
  await expect(page.getByLabel('Example request').locator('code')).toContainText('I am locked out'); // the code asks what was tried
});

test('without an earlier version, going back is off and says why', async ({ page }) => {
  const { model_id: id } = await builtModel(page, 'support-sorter');
  await page.goto(`/#model/${id}`);
  const back = page.getByRole('region', { name: 'Change the live version' }).getByRole('button', { name: 'Go back' });
  await expect(back).toBeDisabled();
  await expect(back).toHaveAccessibleDescription('No earlier version was live under this name.');
});

test('one name everywhere, and a rename changes the words but not what apps call', async ({ page }) => {
  const { model_id: id } = await builtModel(page, 'desk-helper');
  const shown = async (name: string) => {
    await page.goto('/#chat');
    await expect(page.getByRole('option', { name, exact: true }).first()).toBeAttached();
    await expect(page.getByRole('option', { name: /gpu-sft|SmolLM2 fine-tune/ })).toHaveCount(0);
    await page.goto('/#evaluation');
    await expect(page.getByText(name).first()).toBeAttached();
    await expect(page.getByText(/gpu-sft|SmolLM2 fine-tune/)).toHaveCount(0);
    await page.goto('/#inbox');
    await expect(page.getByText(`desk-helper · ${name}`).first()).toBeVisible();
    await expect(page.getByText(/gpu-sft|SmolLM2 fine-tune/)).toHaveCount(0);
  };
  await shown('desk-helper, version 1');

  await page.goto(`/#model/${id}`);
  await badge(page).getByRole('button', { name: 'Rename' }).click();
  const field = page.getByLabel('Name of the model');
  await expect(field).toBeFocused();
  await expect(page.getByText('Apps keep calling "desk-helper"', { exact: false })).toBeVisible();
  await field.fill('Help desk sorter');
  await page.getByRole('button', { name: 'Save name' }).click();
  await expect(page.getByRole('heading', { name: 'Help desk sorter', exact: true })).toBeVisible();
  await expect(badge(page).getByText('desk-helper', { exact: true })).toBeVisible();
  await shown('Help desk sorter, version 1');

  // An app that was connected before the rename asks the same way and still gets its answer.
  const headers: Record<string, string> = { Authorization: `Bearer ${MODELS_KEY}` };
  headers['X-Project-ID'] = (await (await page.request.get('/api/v1/projects/', { headers })).json()).results[0].id;
  const answer = await page.request.post('/api/v1/inference/chat/completions', { headers, data: { model: 'desk-helper', messages: [{ role: 'user', content: 'I was charged twice' }] } });
  expect(answer.status()).toBe(200);
  expect((await answer.json()).choices[0].message.content).toBe('billing');
});

test('Home says which version of a model each build is', async ({ page }) => {
  await page.goto('/#overview');
  await expect(page.getByRole('link', { name: 'Open build message-tone, version 3' })).toBeVisible();
  await expect(page.getByRole('link', { name: 'Open build message-tone, version 2' })).toBeVisible();
  // Two models share this name, so each says when it was made.
  await expect(page.getByRole('link', { name: /Open build refund-check, version 1, made / })).toHaveCount(2);
});

test('the history says what each version learned, who changed the live one and why, and breaks where the test changed', async ({ page }) => {
  await page.goto('/#models');
  await page.getByRole('link', { name: 'reply-checker' }).click();
  const history = page.getByRole('region', { name: 'What changed' }), entries = history.getByRole('listitem');
  await expect(entries.first()).toContainText('Went back to Version 2');
  await expect(entries.first()).toContainText('By Noa. Before that, apps got: Version 3.');
  await expect(entries.first()).toContainText('to undo the change before it');
  const third = entries.filter({ hasText: 'Version 3 was finished' }), second = entries.filter({ hasText: 'Version 2 was finished' });
  await expect(third).toContainText('version 2: 19 of 24 right.');
  await expect(third).not.toContainText('On the same questions');
  await expect(history.getByText('The test changed here.')).toHaveCount(1);
  await expect(second).toContainText('Learned from 120 examples. 24 more than the version before. 5 corrections were used.');
  await expect(second).toContainText('28 of 30 right. On the same questions, version 1 got 24 right.');
  await third.getByRole('link', { name: 'See version 3 and its test' }).click();
  await expect(page).toHaveURL(/\?version=3$/);
  const opened = page.locator('.model-version-shown');
  await expect(opened).toBeFocused();
  await expect(opened).toContainText('Version 3');
  await third.getByRole('link').click(); // it is open already, and the link still leads there
  await expect(opened).toBeFocused();
  await expect(entries.filter({ hasText: 'This model was started' })).toBeHidden();
  await history.getByText('Show 2 earlier changes').click();
  await expect(entries.filter({ hasText: 'This model was started' })).toBeVisible();
});

test('a model without a finished version has one clear entry in its history', async ({ page }) => {
  await page.goto('/#models');
  await page.getByRole('link', { name: 'first-try' }).click();
  const entries = page.getByRole('region', { name: 'What changed' }).getByRole('listitem');
  await expect(entries).toHaveCount(1);
  await expect(entries).toContainText('This model was started');
});
