import { expect, openPage, signUp, test, uniqueEmail, type Page } from './fixtures';

/**
 * Visual regression for the main screens of a new workspace, so redesign work
 * stays consistent. Baselines live in e2e/__screenshots__ and are rendered in the
 * pinned Playwright container used by CI. To refresh them after an intended change,
 * see docs/engineering/e2e-tests.md.
 */
test.describe.configure({ mode: 'serial' });

let page: Page;

const screens: { slug: string; title: string | RegExp; name: string }[] = [
  { slug: 'get-started', title: 'Build your first model', name: 'get-started' },
  { slug: 'overview', title: 'Home', name: 'overview' },
  { slug: 'datasets', title: 'Data', name: 'data-lab' },
  { slug: 'label', title: 'Label', name: 'label' },
  { slug: 'models', title: 'Models', name: 'models' },
  { slug: 'training', title: 'Fine-tune', name: 'fine-tune' },
  { slug: 'evaluation', title: 'Evaluate', name: 'evaluate' },
  { slug: 'chat', title: 'Playground', name: 'playground' },
];

async function settle(target: Page) {
  await target.waitForLoadState('load');
  // Home settles on its first card after several answers from the server, each with a busy card of its own.
  if (target.url().endsWith('#overview')) await expect(target.locator('.guide-card:not([aria-busy="true"])')).toBeVisible();
  await expect(target.locator('[aria-busy="true"]')).toHaveCount(0);
  await expect(target.getByRole('status').filter({ hasText: /^(Loading|Checking)/ })).toHaveCount(0);
  await target.evaluate(() => document.fonts.ready);
  // A font that failed to arrive also counts as ready, and the page is then drawn in another one: say so instead of showing changed pixels.
  expect(await target.evaluate(() => [...document.fonts].some(font => font.family.includes('Inter') && font.status === 'loaded')), 'the app font arrived').toBe(true);
  await target.mouse.move(0, 0);
}

test.beforeAll(async ({ browser }) => {
  page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
});

test.afterAll(async () => { await page.close(); });

test('welcome screen', async () => {
  await page.goto('/');
  await expect(page.getByRole('heading', { name: 'Create your workspace' })).toBeVisible();
  await settle(page);
  await expect(page).toHaveScreenshot('welcome.png');
});

test('signed-in screens', async () => {
  await signUp(page, { name: 'Visual Tester', email: uniqueEmail(), password: 'pixel-perfect-123' });
  for (const screen of screens) {
    await test.step(screen.name, async () => {
      await openPage(page, screen.slug, screen.title);
      await settle(page);
      await expect(page).toHaveScreenshot(`${screen.name}.png`);
    });
  }
});

test('dark theme', async () => {
  await page.evaluate(() => localStorage.setItem('modelanvil_theme', 'dark'));
  for (const screen of screens.filter(s => ['overview', 'data-lab'].includes(s.name))) {
    await test.step(screen.name, async () => {
      await page.goto(`/#${screen.slug}`);
      await page.reload();
      await expect(page.locator('html')).toHaveAttribute('data-theme', 'dark');
      await expect(page.locator('#workspace-content').getByRole('heading', { level: 1, name: screen.title })).toBeVisible();
      await settle(page);
      await expect(page).toHaveScreenshot(`${screen.name}-dark.png`);
    });
  }
});

test('phone layout', async () => {
  await page.evaluate(() => localStorage.setItem('modelanvil_theme', 'light'));
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto('/#overview');
  await page.reload();
  await expect(page.locator('#workspace-content').getByRole('heading', { level: 1, name: 'Home' })).toBeVisible();
  await settle(page);
  await expect(page).toHaveScreenshot('overview-phone.png');
});
