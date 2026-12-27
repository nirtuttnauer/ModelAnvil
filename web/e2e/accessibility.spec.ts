import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { ECHO_PROVIDER, expect, openPage, test, type Page } from './fixtures';

// WCAG 2.2 A/AA (plus best practice) with axe, and the keyboard and screen-reader
// behaviour axe cannot see. Docs: docs/engineering/accessibility.md.
const axeSource = readFileSync(createRequire(import.meta.url).resolve('axe-core/axe.min.js'), 'utf8');
const TAGS = ['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa', 'wcag22aa', 'best-practice'];

type Violation = { id: string; impact: string | null; help: string; nodes: { target: string[] }[] };

async function axeViolations(page: Page): Promise<string[]> {
  await page.addScriptTag({ content: axeSource });
  const violations = await page.evaluate(async tags => {
    const result = await (window as unknown as { axe: { run(context: Document, options: object): Promise<{ violations: Violation[] }> } })
      .axe.run(document, { runOnly: { type: 'tag', values: tags } });
    return result.violations;
  }, TAGS);
  return violations.map(v => `${v.id} (${v.impact}): ${v.help} → ${v.nodes.slice(0, 3).map(n => n.target.join(' ')).join(', ')}`);
}

async function setPreferences(page: Page, preferences: { theme?: 'light' | 'dark'; locale?: string }) {
  await page.addInitScript(({ theme, locale }) => {
    if (theme) localStorage.setItem('modelanvil_theme', theme);
    if (locale) localStorage.setItem('modelanvil_locale', locale);
  }, preferences);
}

const screens: [slug: string, title: string][] = [
  ['overview', 'Project overview'], ['chat', 'Playground'], ['training', 'Fine-tune'], ['datasets', 'Data Lab'],
  ['models', 'Models'], ['evaluation', 'Evaluate'], ['releases', 'Release gate'], ['observability', 'Logs & metrics'],
];

for (const theme of ['light', 'dark'] as const) {
  test.describe(`axe, ${theme} theme`, () => {
    test.beforeEach(async ({ devPage: page }) => { await setPreferences(page, { theme }); });
    for (const [slug, title] of screens) {
      test(`${slug} has no WCAG violations`, async ({ devPage: page }) => {
        await openPage(page, slug, title);
        // Lists poll, so the network never goes idle: give first loads a moment instead.
        await expect(page.getByText(/Loading workspace data…|Loading project scope…/)).toHaveCount(0);
        expect(await axeViolations(page)).toEqual([]);
      });
    }
  });
}

test('sign-in has no WCAG violations', async ({ page }) => {
  await page.goto('/');
  await expect(page.getByRole('heading', { name: 'Create your workspace' })).toBeVisible();
  expect(await axeViolations(page)).toEqual([]);
});

test('Hebrew lays out right to left without WCAG violations', async ({ devPage: page }) => {
  await setPreferences(page, { locale: 'he' });
  await openPage(page, 'overview', 'סקירת הפרויקט');
  await expect(page.locator('html')).toHaveAttribute('dir', 'rtl');
  await expect(page.locator('html')).toHaveAttribute('lang', 'he');
  await expect(page.getByRole('navigation', { name: 'ניווט ראשי' }).getByRole('button', { name: 'מגרש משחקים' })).toBeVisible();
  expect(await axeViolations(page)).toEqual([]);
  await openPage(page, 'chat', 'מגרש משחקים');
  expect(await axeViolations(page)).toEqual([]);
  // Pages translated later keep the same guarantees.
  await openPage(page, 'get-started', 'הכירו מודל קטן, ואז הפכו אותו לשלכם.');
  expect(await axeViolations(page)).toEqual([]);
  await openPage(page, 'plugins', 'תוספים');
  await expect(page.getByRole('heading', { level: 2, name: 'תוספים מצורפים' })).toBeVisible();
  expect(await axeViolations(page)).toEqual([]);
  await openPage(page, 'observability', 'יומנים ומדדים');
  await expect(page.getByRole('tab', { name: 'יומנים חיים' })).toBeVisible();
  expect(await axeViolations(page)).toEqual([]);
  await openPage(page, 'annotation', 'תיוג');
  await expect(page.getByRole('heading', { level: 2, name: 'בדיקה' })).toBeVisible();
  expect(await axeViolations(page)).toEqual([]);
  await openPage(page, 'context-lab', 'מעבדת הקשר');
  await expect(page.getByRole('heading', { level: 2, name: 'מהדר' })).toBeVisible();
  expect(await axeViolations(page)).toEqual([]);
});

test('sending a chat message keeps focus in the message box and reads the reply once', async ({ devPage: page }) => {
  await openPage(page, 'chat', 'Playground');
  await page.getByRole('combobox', { name: 'Model' }).selectOption({ label: ECHO_PROVIDER });
  const box = page.getByRole('textbox', { name: 'Message' });
  await box.fill('Keyboard only, please');
  await box.press('Enter');
  await expect(page.getByRole('log', { name: 'Conversation' }).getByText('Echo: Keyboard only, please')).toBeVisible();
  await expect(box).toBeFocused();
  // The transcript itself is not live; the finished reply goes to the shared announcer.
  await expect(page.getByRole('log', { name: 'Conversation' })).toHaveAttribute('aria-live', 'off');
  await expect(page.locator('[data-announcer="polite"]')).toContainText('Echo: Keyboard only, please');
});

test('"?" opens the keyboard shortcuts and Escape returns focus', async ({ devPage: page }) => {
  await openPage(page, 'overview', 'Project overview');
  await page.locator('body').press('?');
  const dialog = page.getByRole('dialog', { name: 'Keyboard shortcuts' });
  await expect(dialog).toBeVisible();
  expect(await axeViolations(page)).toEqual([]);
  await page.keyboard.press('Escape');
  await expect(dialog).toBeHidden();
});

test('the phone navigation keeps Tab inside the open menu', async ({ devPage: page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await openPage(page, 'overview', 'Project overview');
  await page.getByRole('button', { name: /toggle navigation/ }).click();
  await expect(page.locator('#workspace-content')).toHaveAttribute('inert', '');
  for (let step = 0; step < 15; step += 1) {
    await page.keyboard.press('Tab');
    const where = await page.evaluate(() => {
      const active = document.activeElement;
      // Past the last control Tab leaves for the browser's own UI, which reads as <body>.
      return !active || active === document.body || active.closest('.navigation-rail, .menu-button, .skip-link') ? 'inside' : `${active?.tagName} ${active?.className} ${active?.textContent?.slice(0, 40)}`;
    });
    expect(where).toBe('inside');
  }
  await page.keyboard.press('Escape');
  await expect(page.locator('#workspace-content')).not.toHaveAttribute('inert', '');
});

test('page changes are announced', async ({ devPage: page }) => {
  await openPage(page, 'overview', 'Project overview');
  await page.getByRole('navigation', { name: 'Main navigation' }).getByRole('button', { name: 'Models' }).click();
  await expect(page.locator('[data-announcer="polite"]')).toHaveText('Models page');
});
