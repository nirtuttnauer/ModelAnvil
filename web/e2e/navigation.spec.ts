import type { Page } from '@playwright/test';
import { api } from './builds';
import { expect, join, MODELS_KEY, openPage, openSettingsMenu, signUp, test, uniqueEmail } from './fixtures';

/** Every page address the app had before the short menu, with its title. Old links keep opening all of them. */
const PAGES: Record<string, string | RegExp> = {
  overview: 'Home', 'get-started': /./, 'dataset-bank': 'Dataset Bank', datasets: 'Data', annotation: 'Annotation', label: 'Label', models: 'Models', chat: 'Playground',
  specialists: 'Specialists', audio: 'Audio', recipes: 'Recipes', training: 'Fine-tune', alignment: 'Alignment', evaluation: 'Evaluate', inbox: 'Inbox',
  workflows: 'Workflows', rag: 'Retrieval workbench', 'context-lab': 'Context Lab', releases: 'Release gate', infrastructure: 'Infrastructure', budgets: 'Budgets',
  plugins: 'Plugins', audit: 'Audit log', observability: 'Logs & metrics',
};
const BUILDER = { main: ['Home', 'Models', 'Data', 'Label', 'Playground', 'Inbox'],
  advanced: ['Fine-tune', 'Evaluate', 'Release gate', 'Alignment', 'Audio', 'Specialists', 'Annotation', 'Dataset Bank', 'Recipes', 'RAG', 'Context Lab', 'Workflows', 'Logs & metrics', 'Infrastructure', 'Budgets', 'Audit log', 'Plugins'] };
const MENUS: Record<string, { main: string[]; advanced: string[] }> = {
  viewer: { main: ['Home', 'Models', 'Label'], advanced: ['Evaluate', 'Release gate', 'Annotation'] },
  reviewer: { main: ['Home', 'Models', 'Label', 'Annotation'], advanced: ['Evaluate', 'Release gate'] },
  engineer: BUILDER, manager: BUILDER, admin: BUILDER, owner: BUILDER,
};

const menu = (page: Page) => page.getByRole('navigation', { name: 'Main navigation' });
const items = (page: Page) => menu(page).getByRole('button', { includeHidden: true });
const names = (page: Page) => items(page).evaluateAll(buttons => buttons.map(button => button.getAttribute('aria-label')));
const loaded = (page: Page) => expect(page.locator('#workspace-content').getByText(/^Loading/).filter({ visible: true })).toHaveCount(0, { timeout: 20_000 });

async function setAdvanced(page: Page, value: 'Shown' | 'Hidden') {
  await openSettingsMenu(page);
  await page.getByRole('group', { name: 'Show Advanced tools in the menu' }).getByRole('button', { name: value }).click();
  await page.keyboard.press('Escape');
}

test('every role gets a menu of pages it can use, and every old address still opens', async ({ page, browser }) => {
  test.setTimeout(240_000);
  await signUp(page, { name: 'Menu Owner', email: uniqueEmail(), password: 'menu-owner-password-1' });
  const people: [string, Page][] = [['owner', page]];
  for (const role of ['viewer', 'reviewer', 'engineer', 'manager', 'admin']) {
    const email = uniqueEmail();
    const invitation = await api<{ invite_code: string }>(page, 'POST', '/api/v1/accounts/invitations/', { email, role });
    people.push([role, await join(browser, email, invitation.invite_code, role)]);
  }
  await Promise.all(people.map(async ([role, who]) => {
    const { main, advanced } = MENUS[role];
    const refused: string[] = [], broken: string[] = [];
    who.on('response', response => { if (response.status() === 403) refused.push(`${new URL(who.url()).hash} ${new URL(response.url()).pathname}`); });
    who.on('pageerror', error => broken.push(`${new URL(who.url()).hash} ${error.message}`));
    await openPage(who, 'overview', 'Home');
    await expect.poll(() => names(who), { message: `${role}, Advanced hidden` }).toEqual(main);
    for (const [slug, title] of Object.entries(PAGES)) await openPage(who, slug, title);
    refused.length = 0;
    await setAdvanced(who, 'Shown');
    await expect.poll(() => names(who), { message: `${role}, Advanced shown` }).toEqual([...main, ...advanced]);
    // Each page in the menu opens from it, marks its place and asks the server for nothing the role may not see.
    for (const name of [...main, ...advanced]) {
      const item = menu(who).getByRole('button', { name, exact: true, includeHidden: true });
      if (!await item.isVisible()) await menu(who).getByText('Advanced', { exact: true }).click();
      await item.click();
      await expect(item).toHaveAttribute('aria-current', 'page');
      await loaded(who);
    }
    expect([...new Set(refused)], `${role}: requests refused on pages in the menu`).toEqual([]);
    expect(broken, `${role}: pages that failed`).toEqual([]);
  }));
});

test('Advanced tools appear when someone asks for them, and the choice follows the person', async ({ page, browser }) => {
  const account = { name: 'Curious', email: uniqueEmail(), password: 'show-me-more-tools-1' };
  await signUp(page, account);
  await openPage(page, 'overview', 'Home');
  await expect(menu(page).getByText('Advanced', { exact: true })).toHaveCount(0);

  // A direct link opens the page, says where it belongs and changes nothing by itself.
  await openPage(page, 'budgets', 'Budgets');
  await expect(page.getByText('Budgets is an Advanced tool, so it isn’t in your menu.')).toBeVisible();
  await page.getByRole('button', { name: 'Back to Home' }).click();
  await expect(page.locator('#workspace-content').getByRole('heading', { level: 1, name: 'Home' })).toBeVisible();
  await expect(page.locator('.advanced-notice')).toHaveCount(0);
  expect(await names(page)).toEqual(BUILDER.main);

  // Search finds a hidden tool and offers to show it, without losing the search or reloading.
  await page.evaluate(() => { (window as unknown as { kept: boolean }).kept = true; });
  await page.getByRole('button', { name: /Go to/ }).click();
  await page.getByRole('combobox', { name: 'Search pages and actions' }).fill('evaluate');
  const offer = page.getByRole('option', { name: /Turn on Advanced tools/ });
  await expect(offer).toContainText('Your search matches Evaluate');
  await offer.click();
  await expect(page.getByRole('combobox', { name: 'Search pages and actions' })).toHaveValue('evaluate');
  await expect(offer).toHaveCount(0);
  await page.getByRole('option', { name: /^Evaluate/ }).first().click();
  await expect(page.locator('#workspace-content').getByRole('heading', { level: 1, name: 'Evaluate' })).toBeVisible();
  await expect(menu(page).getByRole('button', { name: 'Evaluate' })).toHaveAttribute('aria-current', 'page');
  expect(await page.evaluate(() => (window as unknown as { kept?: boolean }).kept)).toBe(true);

  // The same person in another browser sees the same menu; hiding the tools there takes effect at once.
  const other = await (await browser.newContext()).newPage();
  await other.goto('/');
  await other.getByRole('button', { name: 'Already have an account? Sign in' }).click();
  await other.getByLabel('Email').fill(account.email);
  await other.getByLabel('Password').fill(account.password);
  await other.getByRole('button', { name: 'Sign in', exact: true }).click();
  await expect(other.locator('#workspace-content').getByRole('heading', { level: 1, name: 'Home' })).toBeVisible();
  await expect.poll(() => names(other)).toEqual([...BUILDER.main, ...BUILDER.advanced]);
  await setAdvanced(other, 'Hidden');
  await expect.poll(() => names(other)).toEqual(BUILDER.main);
  await page.reload();
  await expect.poll(() => names(page)).toEqual(BUILDER.main);
});

test('everyday tasks start within two choices from Home', async ({ page }) => {
  await signUp(page, { name: 'Busy', email: uniqueEmail(), password: 'two-choices-only-1' });
  const quick = page.getByRole('navigation', { name: 'Quick actions' });
  const content = page.locator('#workspace-content');
  const from = async (choices: () => Promise<void>) => { await openPage(page, 'overview', 'Home'); await choices(); };

  await from(() => quick.getByRole('button', { name: 'Build a model' }).click());
  await expect(content.getByRole('radio', { name: 'A description' })).toBeVisible();
  await from(() => quick.getByRole('button', { name: 'Add examples' }).click());
  await expect(content.getByRole('heading', { level: 1, name: 'Data' })).toBeVisible();
  await from(() => quick.getByRole('button', { name: 'Try a model' }).click());
  await expect(content.getByRole('heading', { level: 1, name: 'Playground' })).toBeVisible();
  await from(() => quick.getByRole('button', { name: 'Fix mistakes' }).click());
  await expect(content.getByRole('heading', { level: 1, name: 'Inbox' })).toBeVisible();
  await from(() => menu(page).getByRole('button', { name: 'Models' }).click());
  await expect(content.getByRole('link', { name: 'Build a model' }).or(content.getByRole('tab', { name: 'Discover' })).first()).toBeVisible();
});

test('connecting an app and going back to an earlier version start within two choices from Home', async ({ page }) => {
  await page.addInitScript(key => localStorage.setItem('modelanvil_token', key), MODELS_KEY);
  await openPage(page, 'overview', 'Home');
  await menu(page).getByRole('button', { name: 'Models' }).click(); // 1
  await page.getByRole('link', { name: 'message-tone' }).click(); // 2
  await expect(page.getByRole('region', { name: 'Use it in an app' })).toBeVisible();
  await expect(page.getByRole('region', { name: 'Change the live version' }).getByRole('button', { name: /^Go back/ })).toBeVisible();
});

test('the Playground says when the model it was asked for cannot answer, and selects none', async ({ page }) => {
  await page.addInitScript(key => localStorage.setItem('modelanvil_token', key), MODELS_KEY);
  await openPage(page, 'overview', 'Home');
  const get = async (path: string, project = '') => (await page.request.get(path, { headers: { Authorization: `Bearer ${MODELS_KEY}`, ...(project && { 'X-Project-ID': project }) } })).json();
  const project = (await get('/api/v1/projects/')).results[0].id;
  const versions: { results: { model_version_id: string }[] } = await get('/api/v1/model-versions/', project);
  const listed: { data: { id: string }[] } = await get('/api/v1/inference/models/', project);
  const missing = versions.results.find(version => !listed.data.some(model => model.id === version.model_version_id))!;
  await page.goto(`/#chat?model_version=${missing.model_version_id}`);
  await expect(page.getByText('This model cannot answer here right now', { exact: false })).toBeVisible();
  await expect(page.getByText('selected and ready', { exact: false })).toHaveCount(0);
});
