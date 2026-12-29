import { api } from './builds';
import { BUILDS_KEY, expect, openPage, signUp, stubManagedTraining, test, uniqueEmail } from './fixtures';
import { tickets } from './tickets';

// The one guide to a first model. The computer's accelerator is a stand-in, and so are the models and the
// trainer behind a build (scripts/e2e_builds.py). Accounts, files, plans and the build's records are real.
const START = 'Build it overnight';

test('a new person with a file goes from sign-up to a running build, and every browser agrees where they are', async ({ page, browser }) => {
  test.setTimeout(180_000);
  const account = { name: 'New Person', email: uniqueEmail(), password: 'first-model-tonight-1' };
  await stubManagedTraining(page);
  await signUp(page, account);

  // A new account starts in the guide. The computer is ready, so it opens at the first missing thing.
  const content = page.locator('#workspace-content');
  await expect(content.getByRole('heading', { level: 1, name: 'Build your first model' })).toBeVisible();
  const steps = content.getByRole('list', { name: 'Steps to a model' });
  await expect(steps.locator('[aria-current="step"]')).toContainText('Get a model that writes examples');
  await expect(steps.getByText('AcceleratorNVIDIA GPU')).toBeVisible();

  // Home shows the same step as its one main action, and nothing else to start with.
  await openPage(page, 'overview', 'Home');
  const card = content.getByRole('region', { name: /get a model that writes examples/ });
  await expect(content.locator('[data-variant="primary"]')).toHaveCount(1);
  await card.getByRole('link', { name: 'Get a model' }).click();

  // Someone with a file needs no other model and no sample.
  await steps.getByRole('link', { name: 'Go on without it' }).click();
  await content.getByRole('radio', { name: 'A file of mine' }).check();
  await content.getByLabel('A file from this computer').setInputFiles({ name: 'tickets.csv', mimeType: 'text/csv', buffer: Buffer.from(tickets()) });
  await content.getByLabel('Training data structure').selectOption('prompt_response');
  await content.getByLabel('Prompt column').selectOption({ label: 'ticket' });
  await content.getByLabel('Response column').selectOption({ label: 'team' });
  await expect(content.getByText('204 rows can be read', { exact: false })).toBeVisible();
  await content.getByLabel('What should your model do?').fill('Sort support tickets for our team');
  await content.getByRole('button', { name: 'Draft my model' }).click();
  await content.getByRole('button', { name: 'Join into "billing"' }).click();
  await expect(content.getByRole('row', { name: 'billing 69' })).toBeVisible({ timeout: 20_000 });
  await expect(content.getByRole('checkbox', { name: 'Let me approve the test cases first' })).toBeChecked();
  await expect(content.getByRole('checkbox', { name: /^Put it live without asking me/ })).not.toBeChecked();
  await content.getByRole('button', { name: START }).click();

  // The guide ends here: the build is the current step and says what is next.
  const current = steps.locator('[aria-current="step"]');
  await expect(current).toContainText('Follow the build', { timeout: 30_000 });
  await expect(content.getByRole('heading', { level: 1, name: /needs your check$/ })).toBeVisible({ timeout: 60_000 });
  await expect(current.getByRole('link', { name: 'Check the test' })).toHaveAttribute('href', /build=/);
  await page.reload();
  await expect(content.getByRole('heading', { level: 1, name: /needs your check$/ })).toBeVisible();

  // Another browser, with a computer that is not ready there, does not start the person again.
  const other = await (await browser.newContext()).newPage();
  await other.goto('/');
  await other.getByRole('button', { name: 'Already have an account? Sign in' }).click();
  await other.getByLabel('Email').fill(account.email);
  await other.getByLabel('Password').fill(account.password);
  await other.getByRole('button', { name: 'Sign in', exact: true }).click();
  await expect(other.locator('#workspace-content').getByRole('heading', { level: 1, name: 'Home' })).toBeVisible();
  await expect(other.getByRole('region', { name: 'Overnight builds' })).toBeVisible();
  await expect(other.locator('.guide-card')).toHaveCount(0);
  await openPage(other, 'get-started', /needs your check$/);
  // Only what is done has a tick: this computer is not ready, and no model that writes examples was set up.
  await expect(other.locator('#first-run-start')).toHaveAttribute('data-state', 'done');
  await expect(other.locator('#first-run-computer')).toHaveAttribute('data-state', 'waiting');
  await expect(other.locator('#first-run-computer')).toContainText('Training waits for this computer.');
  await expect(other.locator('#first-run-model')).toHaveAttribute('data-state', 'waiting');
});

test('a computer without the starter model asks once, says how big it is, and goes on by itself', async ({ page }) => {
  await page.addInitScript(key => localStorage.setItem('modelanvil_token', key), BUILDS_KEY);
  let state = 'needed';
  const starter = () => ({ state, repo_id: 'HuggingFaceTB/SmolLM2-1.7B-Instruct', bytes: 3_422_777_952, can_allow: true });
  await page.route('**/api/v1/fine-tuning/options/', async route => {
    const response = await route.fetch(), body = await response.json();
    body.compute = { ...body.compute, available: state === 'ready', device: state === 'ready' ? 'mps:0' : null, ...(state === 'ready' ? {} : { starter_model: starter() }) };
    await route.fulfill({ response, json: body });
  });
  await page.route('**/api/v1/fine-tuning/starter-model/', route => { state = 'downloading'; return route.fulfill({ status: 202, json: starter() }); });
  await page.route('**/api/v1/model-builds/', route => route.fulfill({ json: { results: [] } }));
  await page.goto('/#get-started');
  const step = page.locator('#first-run-computer');
  await expect(step.getByText('SmolLM2-1.7B-Instruct, about 3.4\u00a0GB, downloaded once from Hugging Face.', { exact: false })).toBeVisible();
  await expect(step.getByText('run_local')).toHaveCount(0);
  await step.getByRole('button', { name: 'Download the starter model' }).click();
  await expect(step.getByRole('status')).toContainText('Downloading SmolLM2-1.7B-Instruct');
  state = 'ready';
  await expect(step.getByText('Apple Silicon GPU')).toBeVisible({ timeout: 10_000 });
});

test('an example, a file and a description reach the same start button', async ({ page }) => {
  await page.addInitScript(key => localStorage.setItem('modelanvil_token', key), BUILDS_KEY);
  await stubManagedTraining(page);
  await page.goto('/#get-started?new=1');
  const content = page.locator('#workspace-content');
  const start = content.getByRole('button', { name: START });
  const back = () => content.getByRole('button', { name: 'Edit description' }).click();

  await content.getByRole('group', { name: 'An example' }).getByRole('button', { name: /^Product reviews/ }).click();
  await expect(start).toBeVisible({ timeout: 30_000 });
  await back();

  await content.getByRole('radio', { name: 'A description' }).check();
  await content.getByLabel('What should your model do?').fill('Sort support tickets into billing, access and technical');
  await content.getByRole('button', { name: 'Draft my model' }).click();
  await expect(start).toBeVisible({ timeout: 30_000 });
  await expect(content.getByText(/^Stay for about \d+ (minutes|hours), then you can leave\.$/)).toBeVisible();
  await back();

  await content.getByRole('radio', { name: 'A file of mine' }).check();
  await content.getByLabel('A file from this computer').setInputFiles({ name: 'rows.csv', mimeType: 'text/csv', buffer: Buffer.from(tickets().split('\n').slice(0, 201).join('\n')) });
  await content.getByLabel('Training data structure').selectOption('prompt_response');
  await content.getByLabel('Prompt column').selectOption({ label: 'ticket' });
  await content.getByLabel('Response column').selectOption({ label: 'team' });
  await expect(content.getByText('200 rows can be read', { exact: false })).toBeVisible();
  await content.getByLabel('What should your model do?').fill('Sort support tickets for our team');
  await content.getByRole('button', { name: 'Draft my model' }).click();
  await expect(content.getByRole('region', { name: 'Your examples' })).toBeVisible({ timeout: 30_000 });
  await expect(start).toBeVisible();
});

test('a started build says when to come back, and another one can start from there', async ({ page }) => {
  await page.addInitScript(key => localStorage.setItem('modelanvil_token', key), BUILDS_KEY);
  await stubManagedTraining(page);
  // Other tests share this workspace, and the guide leads with any build that waits for a person. Here it knows only this one.
  // The stand-ins can write the whole test within a moment, so later news of the build waits until its start was read.
  let read = () => {}, clicked = false;
  const startRead = new Promise<void>(done => { read = done; });
  await page.route(url => url.pathname.endsWith('/api/v1/model-builds/'), async route => {
    if (route.request().method() === 'GET' && !clicked) return route.fulfill({ json: { results: [] } });
    if (route.request().method() === 'GET') await startRead;
    await route.continue();
  });
  await page.goto('/#get-started?new=1');
  const content = page.locator('#workspace-content');
  await content.getByRole('group', { name: 'An example' }).getByRole('button', { name: /^Support tickets/ }).click();
  await content.getByRole('radio', { name: 'A model outside this computer: E2E teacher' }).check({ timeout: 30_000 });
  const started = page.waitForResponse(response => response.url().endsWith('/api/v1/model-builds/') && response.request().method() === 'POST');
  // The page also reads the build itself, which has to answer as it was at the start.
  await page.route(/\/api\/v1\/model-builds\/[0-9a-f-]{36}\/$/, async route => route.fulfill({ response: await started }));
  clicked = true;
  await content.getByRole('button', { name: START }).click();
  const { build_id: id } = await (await started).json() as { build_id: string };
  await expect(content.getByText(/^Come back around .+ to check the test\.$/)).toBeVisible();
  await page.unroute(/\/api\/v1\/model-builds\/[0-9a-f-]{36}\/$/);
  read();
  await expect(page).toHaveURL(/#get-started$/);
  await content.getByRole('link', { name: 'Build another model' }).click();
  await expect(content.getByRole('radio', { name: 'An example' })).toBeVisible();
  await api(page, 'POST', `/api/v1/model-builds/${id}/cancel/`, {});
});

test('Home holds one place until it knows its main card, and never shows a card it then swaps', async ({ page }) => {
  await signUp(page, { name: 'Patient Person', email: uniqueEmail(), password: 'one-steady-card-123' });
  // Each answer arrives at its own time, as on a busy computer.
  const late: [string, number][] = [['training-runs/', 300], ['evaluation-runs/', 1500], ['model-builds/', 900], ['fine-tuning/options/', 600]];
  for (const [path, ms] of late) await page.route(url => url.pathname.endsWith(`/api/v1/${path}`), async route => { await new Promise(done => setTimeout(done, ms)); await route.continue(); });
  await page.addInitScript(() => {
    const seen: string[] = []; Object.assign(window, { seen });
    new MutationObserver(() => {
      const title = document.querySelector('.overview-page :is(.guide-card, .next-step) h2')?.textContent?.trim();
      if (title && seen.at(-1) !== title) seen.push(title);
    }).observe(document, { subtree: true, childList: true, characterData: true });
  });
  await page.goto('/#overview');
  await page.reload();
  await expect(page.getByRole('link', { name: 'Check this computer' })).toBeVisible();
  await page.waitForTimeout(1500); // past the last late answer
  expect(await page.evaluate(() => (window as unknown as { seen: string[] }).seen)).toEqual(['Finding your next step…', 'First, check this computer']);
});
