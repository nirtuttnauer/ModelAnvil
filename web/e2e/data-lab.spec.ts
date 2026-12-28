import { expect, fixture, openPage, signUp, test, uniqueEmail } from './fixtures';

test.describe('Data Lab', () => {
  test.beforeEach(async ({ page }) => {
    await signUp(page, { name: 'Data Tester', email: uniqueEmail(), password: 'prepare-my-data-1' });
    await openPage(page, 'datasets', 'Data');
  });

  test('upload, preview and publish a chat dataset', async ({ page }) => {
    await page.getByLabel('Name for these examples').fill('Support answers');
    await page.getByLabel('Source file').setInputFiles(fixture('support-answers.jsonl'));
    await page.getByRole('button', { name: 'Preview examples' }).click();
    await expect(page.getByText('24 source groups · train 20 · validation 2 · test 2')).toBeVisible();

    await page.getByRole('button', { name: 'Prepare examples' }).click();
    await expect(page.getByText('Version 1 of your examples is saved')).toBeVisible({ timeout: 30_000 });

    const datasets = page.getByRole('table').filter({ hasText: 'Current version' });
    await expect(datasets.getByRole('row', { name: /Support answers/ })).toBeVisible();
    const versions = page.getByRole('table').filter({ hasText: 'Examples' });
    await expect(versions.getByRole('row', { name: /24.*Published/ })).toBeVisible();

    // The published version opens on its own detail route.
    await page.getByRole('button', { name: 'Open version' }).or(page.getByRole('link', { name: 'Open version' })).first().click();
    await expect(page).toHaveURL(/#resources\//);
  });

  test('a malformed file is refused with a repair message', async ({ page }) => {
    await page.getByLabel('Name for these examples').fill('Broken rows');
    await page.getByLabel('Source file').setInputFiles({ name: 'broken.jsonl', mimeType: 'application/jsonl', buffer: Buffer.from('{"messages": [\nnot json at all\n') });
    await page.getByRole('button', { name: 'Preview examples' }).click();
    await expect(page.getByRole('alert').first()).toBeVisible();
    await expect(page.getByText('Version 1 of your examples is saved')).toHaveCount(0);
  });
});
