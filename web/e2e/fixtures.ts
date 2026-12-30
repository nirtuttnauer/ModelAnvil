import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { test as base, expect, type Browser, type Page, type Route } from '@playwright/test';

/** The `bootstrap_dev` workspace key. The e2e API is a throwaway local server. */
export const DEV_KEY = 'mkv_dev_master_key_for_local_testing_12345';
/** Owner of the workspace where real model builds run up to training (scripts/e2e_server.py). */
export const BUILDS_KEY = 'mkv_e2e_builds_owner_key_1234567890';
/** Owner of the workspace with models that finished builds made (scripts/e2e_models.py). */
export const MODELS_KEY = 'mkv_e2e_models_owner_key_1234567890';
export const ECHO_PROVIDER = 'E2E echo provider';

export function fixture(name: string): string {
  return new URL(`./fixtures/${name}`, import.meta.url).pathname;
}

let counter = 0;
/** Unique per test run so tests can share one database without colliding. */
export function unique(prefix: string): string {
  counter += 1;
  return `${prefix}-${Date.now().toString(36)}-${process.pid}-${counter}`;
}

export function uniqueEmail(): string {
  return `${unique('e2e')}@example.com`;
}

/** Open a workspace page by its URL slug (for example `datasets` or `chat`). */
export async function openPage(page: Page, slug: string, title: string | RegExp) {
  await page.goto(`/#${slug}`);
  await expect(page.locator('#workspace-content').getByRole('heading', { level: 1, name: title })).toBeVisible();
}

export async function signUp(page: Page, account: { name: string; email: string; password: string }) {
  await page.goto('/');
  await expect(page.getByRole('heading', { name: 'Create your workspace' })).toBeVisible();
  await page.getByLabel('Your name').fill(account.name);
  await page.getByLabel('Email').fill(account.email);
  await page.getByLabel('Password').fill(account.password);
  await page.getByRole('button', { name: 'Create account' }).click();
  await expect(page.getByRole('navigation', { name: 'Main navigation' })).toBeVisible();
  // Project-scoped requests need the active project, which loads after the organization.
  await expect(projectSwitcher(page)).toContainText('My first model');
}

/** Accept an invitation in a browser of its own, through the Join screen. */
export async function join(browser: Browser, email: string, code: string, role: string): Promise<Page> {
  const page = await (await browser.newContext()).newPage();
  await page.goto('/');
  // The welcome screen settles once the server status arrives; keep asking for the join form until it shows.
  await expect(async () => {
    await page.getByRole('button', { name: 'Have an invitation code? Join your team' }).click({ timeout: 2_000 });
    await expect(page.getByRole('heading', { name: 'Join your team' })).toBeVisible({ timeout: 1_000 });
  }).toPass();
  await page.getByLabel('Your name').fill(`Test ${role}`);
  await page.getByLabel('Email').fill(email);
  await page.getByLabel('Invitation code').fill(code);
  await page.getByLabel('Password').fill(`${role}-password-123`);
  await page.getByRole('button', { name: 'Join workspace' }).click();
  await expect(page.getByRole('navigation', { name: 'Main navigation' })).toBeVisible();
  return page;
}

/** The top-bar project switcher button; its text names the active project. */
export function projectSwitcher(page: Page) {
  return page.getByRole('button', { name: /Project:/ });
}

export async function openSettingsMenu(page: Page) {
  const summary = page.getByLabel('Settings', { exact: true });
  await summary.click();
  await expect(page.locator('details.settings-menu[open]')).toBeVisible();
}

/**
 * The managed training service needs torch and a GPU, which CI does not have.
 * Pretend this computer has a ready accelerator and return pinned resources for the
 * model step. Dataset inspection, preview and publishing still use the real API.
 */
export async function stubManagedTraining(page: Page) {
  await page.route('**/api/v1/fine-tuning/options/', async (route: Route) => {
    const response = await route.fetch();
    const body = await response.json();
    body.compute = {
      ...body.compute, available: true, busy: false, device: 'cuda:0', memory_bytes: 32 * 1024 ** 3,
      memory_observed_at: new Date().toISOString(),
      message: 'Training runs on this computer. No server commands or cloud account needed.',
    };
    await route.fulfill({ response, json: body });
  });
  await page.route('**/api/v1/fine-tuning/setup/', (route: Route) => route.fulfill({
    status: 200,
    json: { inputs: { project: 'stub', execution_mode: 'worker', recipe_type: 'full_sft', base_model_version: 1,
      tokenizer_version: 1, runner_manifest: 1, pool: 1, budget_policy_id: '00000000-0000-0000-0000-000000000000',
      initialization_seed: 42 } },
  }));
}

type Fixtures = {
  /** A page signed in to the bootstrap workspace with the dev API key. */
  devPage: Page;
};

export const test = base.extend<Fixtures>({
  // Pages keep polling, so a stand-in can still be reading an answer when a test ends. Closing the browser then
  // throws that answer away, which failed a test that had passed. Errors during the test itself still count.
  page: async ({ page }, use) => {
    await use(page);
    await page.unrouteAll({ behavior: 'ignoreErrors' });
  },
  devPage: async ({ page }, use) => {
    await page.addInitScript((key) => {
      if (!sessionStorage.getItem('e2e-signed-in')) {
        localStorage.setItem('modelanvil_token', key);
        sessionStorage.setItem('e2e-signed-in', '1');
      }
    }, DEV_KEY);
    await use(page);
  },
});

export { expect };
export type { Page };

const axeSource = readFileSync(createRequire(import.meta.url).resolve('axe-core/axe.min.js'), 'utf8');
const TAGS = ['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa', 'wcag22aa', 'best-practice'];
type Violation = { id: string; impact: string | null; help: string; nodes: { target: string[] }[] };
/** What axe finds against WCAG 2.2 A/AA and best practice on the page as it stands. */
export async function axeViolations(page: Page): Promise<string[]> {
  await page.evaluate(axeSource); // not a script tag: the page runs no scripts but the app's
  const violations = await page.evaluate(async tags => {
    const result = await (window as unknown as { axe: { run(context: Document, options: object): Promise<{ violations: Violation[] }> } })
      .axe.run(document, { runOnly: { type: 'tag', values: tags } });
    return result.violations;
  }, TAGS);
  return violations.map(v => `${v.id} (${v.impact}): ${v.help} → ${v.nodes.slice(0, 3).map(n => n.target.join(' ')).join(', ')}`);
}
