import { mkdirSync } from 'node:fs';
import type { Browser, Page } from '@playwright/test';
import { expect, fixture, openPage, signUp, test, uniqueEmail } from './fixtures';

/**
 * Two people, two separate browser processes, one project, live.
 *
 * The owner signs up and invites a viewer through Team access; the viewer joins
 * from a second Chromium. Both open Data Lab. Each must see the other in the
 * header, see the other's cursor move and click on their own screen, see which
 * field the other is typing in, and see the owner's new dataset appear without
 * reloading. The viewer stays read-only: the live channel carries no writes and
 * the API still refuses theirs. Screenshots go to test-results/live/.
 */

const SHOTS = 'test-results/live';

async function invite(owner: Page, role: string): Promise<{ email: string; code: string }> {
  await owner.goto('/#overview');
  await owner.reload();
  const summary = owner.locator('summary', { hasText: 'Team access' }).first();
  await expect(summary).toBeVisible();
  if (!await summary.evaluate(el => (el.parentElement as HTMLDetailsElement).open)) await summary.click();
  const email = uniqueEmail();
  await owner.getByLabel('Teammate email').fill(email);
  await owner.getByLabel('Role', { exact: true }).selectOption(role);
  await owner.getByRole('button', { name: 'Create invitation' }).click();
  const codeField = owner.getByLabel('Invitation code');
  await expect(codeField).not.toHaveValue('');
  const code = await codeField.inputValue();
  await owner.getByRole('button', { name: 'Hide invitation code' }).click();
  return { email, code };
}

async function join(browser: Browser, name: string, email: string, code: string): Promise<Page> {
  const page = await (await browser.newContext({ viewport: { width: 1280, height: 860 }, timezoneId: 'UTC', locale: 'en-US' })).newPage();
  await page.goto('/');
  await expect(async () => {
    await page.getByRole('button', { name: 'Have an invitation code? Join your team' }).click({ timeout: 2_000 });
    await expect(page.getByRole('heading', { name: 'Join your team' })).toBeVisible({ timeout: 1_000 });
  }).toPass();
  await page.getByLabel('Your name').fill(name);
  await page.getByLabel('Email').fill(email);
  await page.getByLabel('Invitation code').fill(code);
  await page.getByLabel('Password').fill('viewer-password-123');
  await page.getByRole('button', { name: 'Join workspace' }).click();
  await expect(page.getByRole('navigation', { name: 'Main navigation' })).toBeVisible();
  return page;
}

const presence = (page: Page) => page.locator('summary.live-presence-trigger');

test('teammates see each other live: presence, cursors, clicks, editing and changes', async ({ page: owner, playwright, launchOptions, connectOptions }) => {
  test.setTimeout(180_000);
  mkdirSync(SHOTS, { recursive: true });
  await signUp(owner, { name: 'Olga Owner', email: uniqueEmail(), password: 'live-owner-password-1' });
  const { email, code } = await invite(owner, 'viewer');

  // A second, separate browser process for the viewer.
  const secondBrowser = connectOptions?.wsEndpoint ? await playwright.chromium.connect(connectOptions.wsEndpoint) : await playwright.chromium.launch(launchOptions);
  try {
    const viewer = await join(secondBrowser, 'Vera Viewer', email, code);

    await openPage(owner, 'datasets', 'Data');
    await openPage(viewer, 'datasets', 'Data');

    // Presence: each header shows the other person, on this page, with their role.
    await expect(presence(owner)).toHaveAttribute('aria-label', 'Teammates here now: 1');
    await expect(presence(viewer)).toHaveAttribute('aria-label', 'Teammates here now: 1');
    await presence(viewer).click();
    const panel = viewer.locator('.live-panel');
    await expect(panel.getByText('Olga Owner')).toBeVisible();
    await expect(panel.getByText('On this page')).toBeVisible();
    await expect(panel.getByText('Live with your team')).toBeVisible();
    await viewer.screenshot({ path: `${SHOTS}/viewer-presence.png` });
    await viewer.keyboard.press('Escape');
    await presence(owner).click();
    await expect(owner.locator('.live-panel').getByText('Viewer · Can look, not change')).toBeVisible();
    await owner.keyboard.press('Escape');

    // Cursors: the owner moves across the content; the viewer sees "Olga Owner" follow, at the same relative spot.
    const ownerBox = (await owner.locator('#workspace-content').boundingBox())!;
    const target = { x: ownerBox.x + ownerBox.width * 0.62, y: ownerBox.y + 260 };
    await owner.mouse.move(ownerBox.x + 40, ownerBox.y + 120);
    await owner.mouse.move(target.x, target.y, { steps: 12 });
    const cursor = viewer.locator('.live-cursor', { hasText: 'Olga Owner' });
    await expect(cursor).toBeVisible();
    const viewerBox = (await viewer.locator('#workspace-content').boundingBox())!;
    await expect(async () => {
      const at = (await cursor.boundingBox())!;
      expect(Math.abs(at.x - (viewerBox.x + viewerBox.width * 0.62))).toBeLessThan(6);
      expect(Math.abs(at.y - (viewerBox.y + 260))).toBeLessThan(6);
    }).toPass({ timeout: 5_000 });

    // The viewer is seen too: being read-only does not make you invisible.
    const vBox = (await viewer.locator('#workspace-content').boundingBox())!;
    await viewer.mouse.move(vBox.x + vBox.width * 0.3, vBox.y + 180, { steps: 8 });
    await expect(owner.locator('.live-cursor', { hasText: 'Vera Viewer' })).toBeVisible();

    // Editing: the owner types a dataset name; the viewer sees who is editing which field.
    await owner.getByLabel('Name for these examples').click();
    await expect(viewer.locator('.live-field', { hasText: 'Olga Owner is editing' })).toBeVisible();
    await owner.getByLabel('Name for these examples').fill('Support answers live');
    await viewer.screenshot({ path: `${SHOTS}/viewer-sees-owner-editing.png` });
    await owner.screenshot({ path: `${SHOTS}/owner-sees-viewer-cursor.png` });

    // Clicks ripple on the other screen.
    await owner.mouse.click(target.x, target.y + 40);
    await expect(viewer.locator('.live-click').first()).toBeAttached({ timeout: 800 });

    // Changes: the owner publishes a dataset; the viewer's table updates with no reload.
    await viewer.evaluate(() => { (window as unknown as { stillHere: boolean }).stillHere = true; });
    const datasets = viewer.getByRole('table').filter({ hasText: 'Current version' });
    await expect(datasets.getByRole('row', { name: /Support answers live/ })).toHaveCount(0);
    await owner.getByLabel('Source file').setInputFiles(fixture('support-answers.jsonl'));
    await owner.getByRole('button', { name: 'Preview examples' }).click();
    await expect(owner.getByText('24 source groups · train 20 · validation 2 · test 2')).toBeVisible();
    await owner.getByRole('button', { name: 'Prepare examples' }).click();
    await expect(owner.getByText('Version 1 of your examples is saved')).toBeVisible({ timeout: 30_000 });
    await expect(viewer.locator('.live-toast', { hasText: /Olga Owner (added to|updated)/ }).first()).toBeVisible({ timeout: 10_000 });
    await expect(datasets.getByRole('row', { name: /Support answers live/ })).toBeVisible({ timeout: 15_000 });
    expect(await viewer.evaluate(() => (window as unknown as { stillHere?: boolean }).stillHere)).toBe(true);
    await viewer.screenshot({ path: `${SHOTS}/viewer-sees-new-dataset.png` });

    // Following: the owner moves to Models; the viewer's list says so and one click follows.
    await openPage(owner, 'models', 'Models');
    await presence(viewer).click();
    await expect(viewer.locator('.live-panel').getByText('On Models')).toBeVisible();
    await viewer.locator('.live-panel').getByRole('button', { name: 'Go to their page: Olga Owner' }).click();
    await expect(viewer).toHaveURL(/#models$/);
    await expect(viewer.locator('#workspace-content').getByRole('heading', { level: 1, name: 'Models' })).toBeVisible();

    // Read-only stays read-only: the API refuses the viewer's write, and nobody hears about a change.
    const csrf = (await viewer.context().cookies()).find(c => c.name === 'csrftoken')?.value ?? '';
    const refused = await viewer.request.post('/api/v1/data-sources/', { headers: { 'X-CSRFToken': csrf, 'Content-Type': 'application/json' }, data: { name: 'nope', kind: 'upload', configuration: {} } });
    expect(refused.status()).toBe(403);
    await owner.waitForTimeout(1_000);
    await expect(owner.locator('.live-toast', { hasText: 'Vera Viewer' })).toHaveCount(0);

    // Leaving: when the viewer closes their browser, the owner's header empties.
    await viewer.context().close();
    await expect(presence(owner)).toHaveAttribute('aria-label', 'Teammates here now: 0', { timeout: 10_000 });
  } finally {
    await secondBrowser.close();
  }
});
