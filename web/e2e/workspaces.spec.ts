import { expect, MODELS_KEY, test, type Page } from './fixtures';

const FIRST = 'Default Organization';

const chosen = (page: Page) => page.getByLabel('Organization', { exact: true });
async function connect(page: Page, key: string) {
  await page.locator('header summary[title="Settings"]').click();
  await chosen(page).selectOption('connect-organization');
  await page.getByLabel('API key', { exact: true }).fill(key);
  await page.getByRole('dialog').getByRole('button', { name: 'Connect', exact: true }).click();
  await expect(page.getByRole('dialog')).toBeHidden();
}
async function current(page: Page) {
  await expect(chosen(page)).toBeEnabled();
  return chosen(page).evaluate((list: HTMLSelectElement) => list.selectedOptions[0].text);
}
const offered = (page: Page) => chosen(page).evaluate((list: HTMLSelectElement) => [...list.options].map(option => option.text));

test('connected workspaces stay in the menu and each tab stays on its own', async ({ devPage: page, context }) => {
  const answers: { path: string; status: number }[] = [];
  const note = (tab: Page) => tab.on('response', response => { answers.push({ path: new URL(response.url()).pathname, status: response.status() }); });
  const loaded = () => expect.poll(() => answers.some(({ path, status }) => path.endsWith('/plugins/contributions/') && status === 200)).toBe(true);
  note(page);
  await page.goto('/#overview');
  await expect(page.getByRole('heading', { name: 'Home', level: 1 })).toBeVisible();
  expect(await current(page)).toBe(FIRST);

  const other = await context.newPage();
  await other.addInitScript(() => sessionStorage.setItem('e2e-signed-in', '1'));
  note(other);
  await other.goto('/#overview');
  await loaded();
  answers.length = 0;
  await connect(other, MODELS_KEY);
  await expect.poll(() => current(other)).not.toBe(FIRST);
  const second = await current(other);
  await loaded();
  expect(answers.filter(({ status }) => status === 404), 'nothing is asked before the new workspace has a project').toEqual([]);

  await page.reload();
  await expect.poll(() => current(page)).toBe(FIRST);
  await expect.poll(() => offered(page)).toEqual(expect.arrayContaining([FIRST, second]));
  await other.reload();
  await expect.poll(() => current(other)).toBe(second);
  await expect.poll(() => offered(other)).toEqual(expect.arrayContaining([FIRST, second]));

  // Back to the first workspace without its key.
  answers.length = 0;
  await other.locator('header summary[title="Settings"]').click();
  await chosen(other).selectOption({ label: FIRST });
  await expect.poll(() => current(other)).toBe(FIRST);
  await loaded();
  expect(answers.filter(({ status }) => status === 404)).toEqual([]);
});

test('a tab whose workspace was disconnected elsewhere moves to a connected one and says so', async ({ devPage: page, context }) => {
  await page.goto('/#overview');
  await expect.poll(() => current(page)).toBe(FIRST);
  await expect(page.locator('.overview-page')).toBeVisible();

  const other = await context.newPage();
  await other.addInitScript(() => sessionStorage.setItem('e2e-signed-in', '1'));
  await other.goto('/#overview');
  await other.locator('header summary[title="Settings"]').click();
  await other.getByRole('button', { name: 'Disconnect this browser' }).click();
  await other.getByText('Connect an existing workspace with an API key').click();
  await other.getByLabel('Organization API key').fill(MODELS_KEY);
  await other.getByRole('button', { name: 'Connect workspace' }).click();
  await expect.poll(() => current(other)).not.toBe(FIRST);
  const second = await current(other);

  // Without a reload, so the tab still has the project of the workspace it lost. The list of projects answers last, so it can't clear that.
  await page.route('**/api/v1/projects/**', async route => { await new Promise(done => setTimeout(done, 500)); await route.continue().catch(() => undefined); });
  const refused: string[] = [];
  page.on('response', response => { if (response.status() === 401 && response.url().endsWith('/api/v1/tenants/')) refused.push(response.request().headers()['x-workspace']); });
  await page.locator('header summary[title="Settings"]').click();
  await page.getByRole('button', { name: 'Refresh workspace' }).click();
  await expect(page.getByText(`no longer connected in this browser. You now see ${second}.`)).toBeVisible();
  await expect.poll(() => current(page)).toBe(second);
  await expect(page.locator('.overview-page')).toBeVisible();
  expect(refused, 'only the lost workspace refuses').toHaveLength(1);
  await page.getByRole('button', { name: 'OK', exact: true }).click();
  await expect(page.getByText('no longer connected in this browser')).toBeHidden();
});
