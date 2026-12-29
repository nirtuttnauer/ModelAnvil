import { expect, openPage, openSettingsMenu, projectSwitcher, signUp, test, uniqueEmail } from './fixtures';

test.describe('settings', () => {
  test.beforeEach(async ({ page }) => {
    await signUp(page, { name: 'Settings Tester', email: uniqueEmail(), password: 'tune-the-knobs-1' });
    await openPage(page, 'overview', 'Home');
  });

  test('theme and density persist across reloads', async ({ page }) => {
    await openSettingsMenu(page);
    await page.getByRole('group', { name: 'Color theme' }).getByRole('button', { name: 'Dark' }).click();
    await page.getByRole('group', { name: 'Layout density' }).getByRole('button', { name: 'Comfortable' }).click();
    await expect(page.locator('html')).toHaveAttribute('data-theme', 'dark');
    await expect(page.locator('html')).toHaveAttribute('data-density', 'comfortable');

    await page.reload();
    await expect(page.locator('html')).toHaveAttribute('data-theme', 'dark');
    await expect(page.locator('html')).toHaveAttribute('data-density', 'comfortable');
  });

  test('save project privacy settings', async ({ page }) => {
    await openSettingsMenu(page);
    await page.getByRole('button', { name: 'Workspace settings' }).click();
    const dialog = page.getByRole('dialog', { name: 'Workspace settings' });
    await dialog.getByText('Privacy and data').click();
    await expect(dialog.getByLabel('Run this project offline')).toBeVisible();
    await dialog.getByLabel('Run this project offline').check();
    await dialog.getByRole('button', { name: 'Save privacy settings' }).click();
    await expect(dialog.getByText('Privacy settings saved.')).toBeVisible();
    await dialog.getByRole('button', { name: 'Reload', exact: true }).click();
    await expect(dialog.getByLabel('Run this project offline')).toBeChecked();
  });

  test('see what is stored and shorten a limit', async ({ page }) => {
    await openSettingsMenu(page);
    await page.getByRole('button', { name: 'Workspace settings' }).click();
    const dialog = page.getByRole('dialog', { name: 'Workspace settings' });
    await dialog.getByText('Privacy and data').click();
    const table = dialog.getByRole('table', { name: 'What is stored, and for how long' });
    await expect(table.getByRole('row', { name: /^Reported failures/ })).toContainText('30 days');
    await expect(table.getByRole('row', { name: /^Chats and comparisons/ })).toContainText('Until you delete it');
    await expect(dialog.getByText('Backups made earlier keep deleted text')).toBeVisible();

    const save = dialog.getByRole('button', { name: /^Save (time limits|and delete)/ });
    await expect(save).toBeDisabled();
    await dialog.getByLabel('Days for failures').fill('14');
    await expect(dialog.getByText('With 14 days, nothing that is stored now is deleted.')).toBeVisible();
    await dialog.getByLabel('Delete builds nobody uses').check();
    await dialog.getByLabel('Days without use').fill('60');
    await expect(dialog.getByText('Builds unused for that long now: 0.')).toBeVisible();
    await save.click();
    await expect(dialog.getByText('Time limits saved.')).toBeVisible();
    await expect(table.getByRole('row', { name: /^Reported failures/ })).toContainText('14 days');
    await expect(table.getByRole('row', { name: /^Builds with/ })).toContainText('60 days without use');

    // On a phone every row is a card with its own labels, and nothing sticks out.
    await page.setViewportSize({ width: 375, height: 800 });
    await expect(table.getByRole('row', { name: /Reported failures/ }).getByText('Stays', { exact: true })).toBeVisible();
    expect(await dialog.evaluate(node => node.scrollWidth - node.clientWidth)).toBeLessThanOrEqual(1);
  });

  test('create a second project and switch to it', async ({ page }) => {
    const project = projectSwitcher(page);
    await project.click();
    await page.getByRole('option', { name: 'New project' }).click();
    const dialog = page.getByRole('dialog').filter({ hasText: /project/i }).last();
    await dialog.getByRole('textbox').first().fill('Second experiment');
    await dialog.getByRole('button', { name: /create/i }).click();
    await expect(project).toContainText('Second experiment');
    await project.click();
    await page.getByRole('option', { name: 'My first fine-tune' }).click();
    await expect(project).toContainText('My first fine-tune');
  });

  test('a project is deleted after its list was shown and its name typed', async ({ page }) => {
    const settings = async () => {
      await openSettingsMenu(page);
      await page.getByRole('button', { name: 'Workspace settings' }).click();
      await page.getByRole('dialog', { name: 'Workspace settings' }).getByText('Delete this project').click();
      await page.getByRole('button', { name: 'Show what would be deleted' }).click();
    };
    await settings();
    await expect(page.getByText('This is your only project. Create another one first.')).toBeVisible();
    const ask = page.getByRole('dialog', { name: /^Delete "/ });
    await expect(ask.getByRole('button', { name: 'Delete for good' })).toBeDisabled();
    await ask.getByRole('button', { name: 'Cancel' }).click();
    await page.getByRole('dialog', { name: 'Workspace settings' }).getByRole('button', { name: 'Close' }).first().click();

    const project = projectSwitcher(page);
    await project.click();
    await page.getByRole('option', { name: 'New project' }).click();
    const create = page.getByRole('dialog').filter({ hasText: /project/i }).last();
    await create.getByRole('textbox').first().fill('Old experiment');
    await create.getByRole('button', { name: /create/i }).click();
    await expect(project).toContainText('Old experiment');

    await settings();
    const confirm = ask.getByRole('button', { name: 'Delete for good' });
    await expect(ask.getByLabel('Type Old experiment to confirm')).toBeVisible();
    await expect(confirm).toBeDisabled();
    await ask.getByLabel('Type Old experiment to confirm').fill('Old experiment');
    await confirm.click();
    const done = page.getByRole('dialog', { name: 'Deleted' });
    await expect(done).toBeVisible({ timeout: 30_000 });
    await done.getByRole('button', { name: 'Close' }).last().click();
    await expect(project).toContainText('My first fine-tune');
    await project.click();
    await expect(page.getByRole('option', { name: 'Old experiment' })).toHaveCount(0);
  });
});
